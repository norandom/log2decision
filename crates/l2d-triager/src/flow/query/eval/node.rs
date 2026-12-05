//! Evaluating an expression: truth and numbers of values, CIDR matching, what a node
//! uses and takes in scratch memory, and binary operators.

use std::{borrow::Cow, net::IpAddr};

use super::super::field::{self, FieldRef, Row, Value, compare_values};
use super::{Func, NUMBER_TEXT, Node, Op, call};

pub(super) fn truth(value: &Value<'_>) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

pub(super) fn text_value<'a>(text: String) -> Value<'a> {
    Value::Str(Cow::Owned(text))
}

pub(super) fn number(value: Option<f64>) -> Value<'static> {
    value
        .filter(|n| n.is_finite())
        .map_or(Value::Null, Value::Num)
}

pub(super) fn cidr_match(cidr: &str, ip: &str) -> bool {
    let Some((network, bits)) = cidr.split_once('/') else {
        return false;
    };
    let (Ok(network), Ok(bits), Ok(ip)) = (
        network.trim().parse::<IpAddr>(),
        bits.trim().parse::<u32>(),
        ip.trim().parse::<IpAddr>(),
    ) else {
        return false;
    };
    match (network, ip) {
        (IpAddr::V4(n), IpAddr::V4(i)) if bits <= 32 => {
            let mask = u32::MAX.checked_shl(32 - bits).unwrap_or(0);
            u32::from(n) & mask == u32::from(i) & mask
        }
        (IpAddr::V6(n), IpAddr::V6(i)) if bits <= 128 => {
            let mask = u128::MAX.checked_shl(128 - bits).unwrap_or(0);
            u128::from(n) & mask == u128::from(i) & mask
        }
        _ => false,
    }
}

impl Node {
    pub fn uses_occurrence(&self) -> bool {
        match self {
            Self::Lit(_) => false,
            Self::Field(f) => f.occurrence(),
            Self::Neg(n) | Self::Not(n) | Self::Like(n, _) => n.uses_occurrence(),
            Self::Bin(_, a, b) => a.uses_occurrence() || b.uses_occurrence(),
            Self::Call(func, args) => {
                matches!(func, Func::SearchMatch(e) if e.uses_occurrence())
                    || args.iter().any(Self::uses_occurrence)
            }
        }
    }

    /// The most bytes of heap text this node's value can own, for an original
    /// whose text fields are at most `t` bytes. Saturates instead of overflowing.
    fn text_bound(&self, t: u64) -> u64 {
        let max = |args: &[Node]| args.iter().map(|n| n.text_bound(t)).max().unwrap_or(0);
        match self {
            Self::Lit(Value::Str(s)) => s.len() as u64,
            Self::Lit(_) | Self::Neg(_) | Self::Not(_) | Self::Like(..) => NUMBER_TEXT,
            Self::Field(FieldRef::Punct) => field::PUNCT_BYTES,
            Self::Field(_) => t.max(NUMBER_TEXT),
            Self::Bin(Op::Add | Op::Concat, a, b) => {
                a.text_bound(t).saturating_add(b.text_bound(t))
            }
            // A comparison may format both operands.
            Self::Bin(..) => 2 * NUMBER_TEXT,
            Self::Call(func, args) => match func {
                Func::If | Func::Case | Func::Coalesce | Func::Min | Func::Max => max(args),
                // Unicode case mapping grows text at most threefold.
                Func::Lower | Func::Upper => args[0].text_bound(t).saturating_mul(3),
                Func::Substr | Func::Trim | Func::Ltrim | Func::Rtrim => args[0].text_bound(t),
                Func::ToString => args[0].text_bound(t).max(NUMBER_TEXT),
                // Every position, including the end, may match and insert the replacement.
                Func::Replace(_, replacement) => {
                    let input = args[0].text_bound(t);
                    input
                        .saturating_add(1)
                        .saturating_mul(replacement.len() as u64)
                        .saturating_add(input)
                }
                _ => NUMBER_TEXT,
            },
        }
    }

    /// Transient bytes while one row is evaluated: every intermediate value
    /// may be alive at once, plus per-function working space.
    pub fn scratch(&self, t: u64) -> u64 {
        let children: u64 = match self {
            Self::Lit(_) | Self::Field(_) => 0,
            Self::Neg(n) | Self::Not(n) | Self::Like(n, _) => n.scratch(t),
            Self::Bin(_, a, b) => a.scratch(t).saturating_add(b.scratch(t)),
            Self::Call(_, args) => args
                .iter()
                .fold(0u64, |sum, n| sum.saturating_add(n.scratch(t))),
        };
        let working = match self {
            // min() and max() keep every argument's value.
            Self::Call(Func::Min | Func::Max, args) => {
                (args.len() * std::mem::size_of::<Value<'_>>()) as u64
            }
            // trim() keeps its character set.
            Self::Call(Func::Trim | Func::Ltrim | Func::Rtrim, args) if args.len() == 2 => {
                args[1].text_bound(t)
            }
            _ => 0,
        };
        // Growing strings may double their capacity before they settle.
        self.text_bound(t)
            .saturating_mul(2)
            .saturating_add(children)
            .saturating_add(working)
            .saturating_add(64)
    }

    pub fn eval<'a>(&'a self, row: &Row<'_, 'a>) -> Value<'a> {
        match self {
            Self::Lit(Value::Str(s)) => Value::Str(Cow::Borrowed(s.as_ref())),
            Self::Lit(v) => v.clone(),
            Self::Field(f) => f.get(row),
            Self::Neg(n) => number(n.eval(row).number().map(|x| -x)),
            Self::Not(n) => truth(&n.eval(row)).map_or(Value::Null, |b| Value::Bool(!b)),
            Self::Bin(op, a, b) => binary(*op, a.eval(row), b.eval(row)),
            Self::Like(n, pattern) => n.eval(row).as_text().map_or(Value::Null, |t| {
                Value::Bool(field::glob_full(pattern, &t, false))
            }),
            Self::Call(func, args) => call(func, args, row),
        }
    }
}

fn binary<'a>(op: Op, a: Value<'a>, b: Value<'a>) -> Value<'a> {
    let numbers = (a.number(), b.number());
    match op {
        Op::Add => match numbers {
            (Some(x), Some(y)) => number(Some(x + y)),
            _ => match (&a, &b) {
                (Value::Str(x) | Value::Field(x), Value::Str(y) | Value::Field(y)) => {
                    text_value(format!("{x}{y}"))
                }
                _ => Value::Null,
            },
        },
        Op::Sub | Op::Mul | Op::Div | Op::Mod => {
            let (Some(x), Some(y)) = numbers else {
                return Value::Null;
            };
            number(match op {
                Op::Sub => Some(x - y),
                Op::Mul => Some(x * y),
                _ if y == 0.0 => None,
                Op::Div => Some(x / y),
                _ => Some(x % y),
            })
        }
        Op::Concat => match (a.as_text(), b.as_text()) {
            (Some(x), Some(y)) => text_value(format!("{x}{y}")),
            _ => Value::Null,
        },
        Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
            compare_values(&a, &b).map_or(Value::Null, |o| {
                Value::Bool(match op {
                    Op::Eq => o.is_eq(),
                    Op::Ne => o.is_ne(),
                    Op::Lt => o.is_lt(),
                    Op::Le => o.is_le(),
                    Op::Gt => o.is_gt(),
                    _ => o.is_ge(),
                })
            })
        }
        Op::And | Op::Or | Op::Xor => {
            let (x, y) = (truth(&a), truth(&b));
            let result = match op {
                Op::And => match (x, y) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
                Op::Or => match (x, y) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
                _ => x.zip(y).map(|(x, y)| x != y),
            };
            result.map_or(Value::Null, Value::Bool)
        }
        Op::Not | Op::Like => Value::Null,
    }
}
