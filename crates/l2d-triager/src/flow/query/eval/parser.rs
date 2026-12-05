//! The parser of eval expressions: operators by precedence, unary operators and
//! function calls with their arguments checked when the expression is compiled.

use std::{borrow::Cow, collections::VecDeque};

use super::super::{
    Compiler,
    field::{self, Value},
    search::{self, MAX_DEPTH},
};
use super::{Func, Node, Op, Tok};

pub(super) struct Parser<'c, 'b> {
    pub(super) tokens: VecDeque<Tok>,
    pub(super) compiler: &'c mut Compiler<'b>,
}

impl Parser<'_, '_> {
    fn take(&mut self, ops: &[Op]) -> Option<Op> {
        match self.tokens.front() {
            Some(Tok::Op(op)) if ops.contains(op) => {
                let op = *op;
                self.tokens.pop_front();
                Some(op)
            }
            _ => None,
        }
    }

    fn binary(
        &mut self,
        depth: usize,
        ops: &[Op],
        next: fn(&mut Self, usize) -> Result<Node, String>,
    ) -> Result<Node, String> {
        let mut node = next(self, depth)?;
        while let Some(op) = self.take(ops) {
            node = Node::Bin(op, Box::new(node), Box::new(next(self, depth)?));
        }
        Ok(node)
    }

    pub(super) fn or(&mut self, depth: usize) -> Result<Node, String> {
        self.binary(depth, &[Op::Or, Op::Xor], Self::and)
    }

    fn and(&mut self, depth: usize) -> Result<Node, String> {
        self.binary(depth, &[Op::And], Self::not)
    }

    fn not(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_DEPTH {
            return Err(format!("Eval nesting is limited to {MAX_DEPTH} levels."));
        }
        if self.take(&[Op::Not]).is_some() {
            return Ok(Node::Not(Box::new(self.not(depth + 1)?)));
        }
        self.equality(depth)
    }

    fn equality(&mut self, depth: usize) -> Result<Node, String> {
        let mut node = self.relational(depth)?;
        while let Some(op) = self.take(&[Op::Eq, Op::Ne, Op::Like]) {
            if op == Op::Like {
                let Some(Tok::Str(pattern)) = self.tokens.pop_front() else {
                    return Err("LIKE needs a quoted pattern such as \"%error%\".".into());
                };
                node = Node::Like(Box::new(node), field::like(&pattern));
            } else {
                node = Node::Bin(op, Box::new(node), Box::new(self.relational(depth)?));
            }
        }
        Ok(node)
    }

    fn relational(&mut self, depth: usize) -> Result<Node, String> {
        self.binary(depth, &[Op::Lt, Op::Le, Op::Gt, Op::Ge], Self::additive)
    }

    fn additive(&mut self, depth: usize) -> Result<Node, String> {
        self.binary(depth, &[Op::Add, Op::Sub, Op::Concat], Self::multiplicative)
    }

    fn multiplicative(&mut self, depth: usize) -> Result<Node, String> {
        self.binary(depth, &[Op::Mul, Op::Div, Op::Mod], Self::unary)
    }

    fn unary(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_DEPTH {
            return Err(format!("Eval nesting is limited to {MAX_DEPTH} levels."));
        }
        if self.take(&[Op::Sub]).is_some() {
            return Ok(Node::Neg(Box::new(self.unary(depth + 1)?)));
        }
        if self.take(&[Op::Add]).is_some() {
            return self.unary(depth + 1);
        }
        match self.tokens.pop_front() {
            Some(Tok::Num(n)) => Ok(Node::Lit(Value::Num(n))),
            Some(Tok::Str(s)) => Ok(Node::Lit(Value::Str(Cow::Owned(s)))),
            Some(Tok::Field(name)) => Ok(Node::Field(self.compiler.fields.resolve(&name))),
            Some(Tok::Ident(name)) if self.tokens.front() == Some(&Tok::Open) => {
                self.tokens.pop_front();
                self.call(&name, depth + 1)
            }
            Some(Tok::Ident(name)) => Ok(Node::Field(self.compiler.fields.resolve(&name))),
            Some(Tok::Open) => {
                let node = self.or(depth + 1)?;
                if self.tokens.pop_front() != Some(Tok::Close) {
                    return Err("Missing closing parenthesis in eval expression.".into());
                }
                Ok(node)
            }
            other => Err(format!(
                "Expected a value, field or function in eval expression, found {other:?}."
            )),
        }
    }

    fn call(&mut self, name: &str, depth: usize) -> Result<Node, String> {
        let mut args = Vec::new();
        if self.tokens.front() == Some(&Tok::Close) {
            self.tokens.pop_front();
        } else {
            loop {
                args.push(self.or(depth)?);
                match self.tokens.pop_front() {
                    Some(Tok::Comma) => {}
                    Some(Tok::Close) => break,
                    _ => {
                        return Err(format!(
                            "{name}() is missing a comma or closing parenthesis."
                        ));
                    }
                }
            }
        }
        let lower = name.to_ascii_lowercase();
        let arity = |min: usize, max: usize| {
            if (min..=max).contains(&args.len()) {
                Ok(())
            } else if min == max {
                Err(format!("{lower}() takes {min} argument(s)."))
            } else {
                Err(format!("{lower}() takes {min} to {max} arguments."))
            }
        };
        let func = match lower.as_str() {
            "if" => arity(3, 3).map(|()| Func::If)?,
            "case" => {
                if args.is_empty() || args.len() % 2 != 0 {
                    return Err("case() takes condition, value pairs.".into());
                }
                Func::Case
            }
            "coalesce" => arity(1, 64).map(|()| Func::Coalesce)?,
            "isnull" => arity(1, 1).map(|()| Func::IsNull)?,
            "isnotnull" => arity(1, 1).map(|()| Func::IsNotNull)?,
            "isnum" => arity(1, 1).map(|()| Func::IsNum)?,
            "isstr" => arity(1, 1).map(|()| Func::IsStr)?,
            "isint" => arity(1, 1).map(|()| Func::IsInt)?,
            "null" => arity(0, 0).map(|()| Func::Null)?,
            "true" => arity(0, 0).map(|()| Func::True)?,
            "false" => arity(0, 0).map(|()| Func::False)?,
            "len" => arity(1, 1).map(|()| Func::Len)?,
            "lower" => arity(1, 1).map(|()| Func::Lower)?,
            "upper" => arity(1, 1).map(|()| Func::Upper)?,
            "substr" => arity(2, 3).map(|()| Func::Substr)?,
            "trim" => arity(1, 2).map(|()| Func::Trim)?,
            "ltrim" => arity(1, 2).map(|()| Func::Ltrim)?,
            "rtrim" => arity(1, 2).map(|()| Func::Rtrim)?,
            "replace" => {
                arity(3, 3)?;
                let replacement = literal(&args[2], &lower)?;
                let regex = self.compiler.regex(&literal(&args[1], &lower)?)?;
                args.truncate(1);
                Func::Replace(Box::new(regex), backreferences(&replacement))
            }
            "match" => {
                arity(2, 2)?;
                let regex = self.compiler.regex(&literal(&args[1], &lower)?)?;
                args.truncate(1);
                Func::Match(Box::new(regex))
            }
            "like" => {
                arity(2, 2)?;
                let pattern = field::like(&literal(&args[1], &lower)?);
                return Ok(Node::Like(Box::new(args.swap_remove(0)), pattern));
            }
            "tonumber" => arity(1, 2).map(|()| Func::ToNumber)?,
            "tostring" => arity(1, 1).map(|()| Func::ToString)?,
            "abs" => arity(1, 1).map(|()| Func::Abs)?,
            "round" => arity(1, 2).map(|()| Func::Round)?,
            "floor" => arity(1, 1).map(|()| Func::Floor)?,
            "ceil" | "ceiling" => arity(1, 1).map(|()| Func::Ceiling)?,
            "sqrt" => arity(1, 1).map(|()| Func::Sqrt)?,
            "exp" => arity(1, 1).map(|()| Func::Exp)?,
            "ln" => arity(1, 1).map(|()| Func::Ln)?,
            "log" => arity(1, 2).map(|()| Func::Log)?,
            "pow" => arity(2, 2).map(|()| Func::Pow)?,
            "min" => arity(1, 64).map(|()| Func::Min)?,
            "max" => arity(1, 64).map(|()| Func::Max)?,
            "in" => arity(2, 64).map(|()| Func::In)?,
            "cidrmatch" => arity(2, 2).map(|()| Func::CidrMatch)?,
            "searchmatch" => {
                arity(1, 1)?;
                let expr = search::parse(&literal(&args[0], &lower)?, &self.compiler.fields)?;
                args.clear();
                Func::SearchMatch(Box::new(expr))
            }
            "typeof" => arity(1, 1).map(|()| Func::TypeOf)?,
            "now" | "time" | "random" | "relative_time" => {
                return Err(format!(
                    "{lower}() is not supported: a saved view must replay identically."
                ));
            }
            _ => {
                return Err(format!(
                    "Unknown eval function {lower}(). Supported: if, case, coalesce, isnull, \
                     isnotnull, isnum, isstr, isint, null, true, false, len, lower, upper, substr, \
                     trim, ltrim, rtrim, replace, match, like, tonumber, tostring, abs, round, \
                     floor, ceiling, sqrt, exp, ln, log, pow, min, max, in, cidrmatch, \
                     searchmatch, typeof."
                ));
            }
        };
        Ok(Node::Call(func, args))
    }
}

fn literal(node: &Node, name: &str) -> Result<String, String> {
    match node {
        Node::Lit(Value::Str(s)) => Ok(s.to_string()),
        _ => Err(format!("{name}() needs a quoted string literal here.")),
    }
}

/// Splunk writes back-references as `\1`; the regex crate as `${1}`.
fn backreferences(replacement: &str) -> String {
    let mut out = String::with_capacity(replacement.len() + 8);
    let mut chars = replacement.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '$' => out.push_str("$$"),
            '\\' if chars.peek().is_some_and(char::is_ascii_digit) => {
                out.push_str("${");
                while let Some(d) = chars.next_if(char::is_ascii_digit) {
                    out.push(d);
                }
                out.push('}');
            }
            '\\' if chars.next_if_eq(&'\\').is_some() => out.push('\\'),
            c => out.push(c),
        }
    }
    out
}
