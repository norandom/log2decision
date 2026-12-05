//! Evaluating a function call of an eval expression.

use std::borrow::Cow;

use super::super::field::{self, Row, Value, compare_values};
use super::{Func, Node, cidr_match, number, text_value, truth};

pub(super) fn call<'a>(func: &'a Func, args: &'a [Node], row: &Row<'_, 'a>) -> Value<'a> {
    let arg = |i: usize| args.get(i).map_or(Value::Null, |n| n.eval(row));
    let num = |i: usize| arg(i).number();
    let unary = |f: fn(f64) -> f64| number(num(0).map(f));
    match func {
        Func::If => {
            if truth(&arg(0)) == Some(true) {
                arg(1)
            } else {
                arg(2)
            }
        }
        Func::Case => args
            .chunks(2)
            .find(|pair| truth(&pair[0].eval(row)) == Some(true))
            .map_or(Value::Null, |pair| pair[1].eval(row)),
        Func::Coalesce => args
            .iter()
            .map(|n| n.eval(row))
            .find(|v| !v.is_null())
            .unwrap_or(Value::Null),
        Func::IsNull => Value::Bool(arg(0).is_null()),
        Func::IsNotNull => Value::Bool(!arg(0).is_null()),
        Func::IsNum => Value::Bool(match arg(0) {
            Value::Num(_) => true,
            Value::Field(s) => field::parse_number(&s).is_some(),
            _ => false,
        }),
        Func::IsStr => Value::Bool(match arg(0) {
            Value::Str(_) => true,
            Value::Field(s) => field::parse_number(&s).is_none(),
            _ => false,
        }),
        Func::IsInt => {
            let v = arg(0);
            Value::Bool(!matches!(v, Value::Str(_)) && v.number().is_some_and(|n| n.fract() == 0.0))
        }
        Func::Null => Value::Null,
        Func::True => Value::Bool(true),
        Func::False => Value::Bool(false),
        Func::Len => number(arg(0).as_text().map(|t| t.chars().count() as f64)),
        Func::Lower => arg(0)
            .as_text()
            .map_or(Value::Null, |t| text_value(t.to_lowercase())),
        Func::Upper => arg(0)
            .as_text()
            .map_or(Value::Null, |t| text_value(t.to_uppercase())),
        Func::Substr => {
            let value = arg(0);
            let (Some(text), Some(start)) = (value.as_text(), num(1)) else {
                return Value::Null;
            };
            // Character positions; `as` saturates huge or infinite numbers.
            let len = text.chars().count() as i64;
            let start = start as i64;
            let from = if start < 0 {
                len.saturating_add(start).max(0)
            } else {
                start.saturating_sub(1).max(0)
            }
            .min(len);
            let count = match args.len() {
                3 => match num(2) {
                    Some(n) if n >= 0.0 => n as i64,
                    _ => return Value::Null,
                },
                _ => len,
            };
            let to = from.saturating_add(count).min(len);
            let byte = |i: i64| {
                text.char_indices()
                    .nth(i as usize)
                    .map_or(text.len(), |(b, _)| b)
            };
            text_value(text[byte(from)..byte(to)].to_owned())
        }
        Func::Trim | Func::Ltrim | Func::Rtrim => {
            let value = arg(0);
            let Some(text) = value.as_text() else {
                return Value::Null;
            };
            let set = if args.len() == 2 {
                match arg(1).into_text() {
                    Some(s) => s.into_owned(),
                    None => return Value::Null,
                }
            } else {
                " \t".to_owned()
            };
            let strip = |c: char| set.contains(c);
            text_value(
                match func {
                    Func::Trim => text.trim_matches(strip),
                    Func::Ltrim => text.trim_start_matches(strip),
                    _ => text.trim_end_matches(strip),
                }
                .to_owned(),
            )
        }
        Func::Replace(regex, replacement) => arg(0).as_text().map_or(Value::Null, |t| {
            text_value(regex.replace_all(&t, replacement.as_str()).into_owned())
        }),
        Func::Match(regex) => arg(0)
            .as_text()
            .map_or(Value::Null, |t| Value::Bool(regex.is_match(&t))),
        Func::ToNumber => {
            let value = arg(0);
            if let Value::Num(n) = value {
                return Value::Num(n);
            }
            let Some(text) = value.as_text() else {
                return Value::Null;
            };
            match args.len() {
                2 => match num(1) {
                    Some(base) if (2.0..=36.0).contains(&base) && base.fract() == 0.0 => {
                        let digits = text.trim();
                        let digits = if base == 16.0 {
                            digits
                                .strip_prefix("0x")
                                .or_else(|| digits.strip_prefix("0X"))
                                .unwrap_or(digits)
                        } else {
                            digits
                        };
                        number(
                            i64::from_str_radix(digits, base as u32)
                                .ok()
                                .map(|n| n as f64),
                        )
                    }
                    _ => Value::Null,
                },
                _ => number(field::parse_number(&text)),
            }
        }
        Func::ToString => match arg(0) {
            Value::Bool(b) => Value::Str(Cow::Borrowed(if b { "True" } else { "False" })),
            v => v.into_text().map_or(Value::Null, Value::Str),
        },
        Func::Abs => unary(f64::abs),
        Func::Floor => unary(f64::floor),
        Func::Ceiling => unary(f64::ceil),
        Func::Sqrt => unary(f64::sqrt),
        Func::Exp => unary(f64::exp),
        Func::Ln => unary(f64::ln),
        Func::Round => {
            let places = if args.len() == 2 { num(1) } else { Some(0.0) };
            let (Some(x), Some(places)) = (num(0), places) else {
                return Value::Null;
            };
            let scale = 10f64.powi(places as i32);
            number(Some((x * scale).round() / scale))
        }
        Func::Log => {
            let base = if args.len() == 2 { num(1) } else { Some(10.0) };
            number(num(0).zip(base).map(|(x, b)| x.log(b)))
        }
        Func::Pow => number(num(0).zip(num(1)).map(|(x, y)| x.powf(y))),
        Func::Min | Func::Max => {
            let values: Vec<Value<'a>> = args
                .iter()
                .map(|n| n.eval(row))
                .filter(|v| !v.is_null())
                .collect();
            let numeric = values.iter().all(|v| v.number().is_some());
            let pick = values.into_iter().reduce(|best, v| {
                let order = if numeric {
                    v.number().partial_cmp(&best.number())
                } else {
                    v.as_text().zip(best.as_text()).map(|(a, b)| a.cmp(&b))
                };
                let better = match func {
                    Func::Min => order.is_some_and(|o| o.is_lt()),
                    _ => order.is_some_and(|o| o.is_gt()),
                };
                if better { v } else { best }
            });
            pick.unwrap_or(Value::Null)
        }
        Func::In => {
            let value = arg(0);
            Value::Bool(
                !value.is_null()
                    && args[1..]
                        .iter()
                        .any(|n| compare_values(&value, &n.eval(row)).is_some_and(|o| o.is_eq())),
            )
        }
        Func::CidrMatch => {
            let (cidr, ip) = (arg(0), arg(1));
            match (cidr.as_text(), ip.as_text()) {
                (Some(c), Some(i)) => Value::Bool(cidr_match(&c, &i)),
                _ => Value::Null,
            }
        }
        Func::SearchMatch(expr) => Value::Bool(expr.matches(row)),
        Func::TypeOf => Value::Str(Cow::Borrowed(match arg(0) {
            Value::Num(_) => "Number",
            Value::Field(s) if field::parse_number(&s).is_some() => "Number",
            Value::Str(_) | Value::Field(_) => "String",
            Value::Bool(_) => "Boolean",
            Value::Null => "Invalid",
        })),
    }
}
