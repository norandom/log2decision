//! The eval expression language used by `where` and `head (...)`. Bare words
//! are field names, double quotes delimit strings and single quotes delimit
//! field names. String comparisons are case-sensitive. Operators bind as in
//! SPL: `* / %`, `+ - .`, `< <= > >=`, `= == != LIKE`, NOT, AND, then OR/XOR.
use std::collections::VecDeque;

use regex::Regex;

use super::{
    Compiler,
    field::{FieldRef, Piece, Value},
    search::{self},
};

mod call;
mod node;
mod parser;

use call::call;
use node::{cidr_match, number, text_value, truth};
use parser::Parser;

const MAX_TOKENS: usize = 256;
/// Rust prints an f64 without an exponent, so 1e300 takes about 310 bytes.
pub(super) const NUMBER_TEXT: u64 = 400;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Concat,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Xor,
    Not,
    Like,
}

#[derive(Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Field(String),
    Op(Op),
    Open,
    Close,
    Comma,
}

pub(super) enum Func {
    If,
    Case,
    Coalesce,
    IsNull,
    IsNotNull,
    IsNum,
    IsStr,
    IsInt,
    Null,
    True,
    False,
    Len,
    Lower,
    Upper,
    Substr,
    Trim,
    Ltrim,
    Rtrim,
    Replace(Box<Regex>, String),
    Match(Box<Regex>),
    ToNumber,
    ToString,
    Abs,
    Round,
    Floor,
    Ceiling,
    Sqrt,
    Exp,
    Ln,
    Log,
    Pow,
    Min,
    Max,
    In,
    CidrMatch,
    SearchMatch(Box<search::Expr>),
    TypeOf,
}

pub(super) enum Node {
    Lit(Value<'static>),
    Field(FieldRef),
    Neg(Box<Node>),
    Not(Box<Node>),
    Bin(Op, Box<Node>, Box<Node>),
    Like(Box<Node>, Vec<Piece>),
    Call(Func, Vec<Node>),
}

pub(super) fn parse(source: &str, compiler: &mut Compiler<'_>) -> Result<Node, String> {
    let mut parser = Parser {
        tokens: lex(source)?,
        compiler,
    };
    if parser.tokens.is_empty() {
        return Err("Expected an eval expression.".into());
    }
    let node = parser.or(0)?;
    if let Some(token) = parser.tokens.front() {
        return Err(format!("Unexpected {token:?} in eval expression."));
    }
    Ok(node)
}

fn lex(source: &str) -> Result<VecDeque<Tok>, String> {
    let mut tokens = VecDeque::new();
    let mut chars = source.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        if tokens.len() == MAX_TOKENS {
            return Err(format!(
                "An eval expression is limited to {MAX_TOKENS} tokens."
            ));
        }
        let token = match c {
            '(' => Tok::Open,
            ')' => Tok::Close,
            ',' => Tok::Comma,
            '+' => Tok::Op(Op::Add),
            '-' => Tok::Op(Op::Sub),
            '*' => Tok::Op(Op::Mul),
            '/' => Tok::Op(Op::Div),
            '%' => Tok::Op(Op::Mod),
            '.' if !chars.peek().is_some_and(|(_, n)| n.is_ascii_digit()) => Tok::Op(Op::Concat),
            '=' => {
                chars.next_if(|(_, n)| *n == '=');
                Tok::Op(Op::Eq)
            }
            '!' => {
                if chars.next_if(|(_, n)| *n == '=').is_none() {
                    return Err("Use NOT to negate in eval; != compares.".into());
                }
                Tok::Op(Op::Ne)
            }
            '<' | '>' => {
                let equal = chars.next_if(|(_, n)| *n == '=').is_some();
                Tok::Op(match (c, equal) {
                    ('<', true) => Op::Le,
                    ('<', false) => Op::Lt,
                    (_, true) => Op::Ge,
                    (_, false) => Op::Gt,
                })
            }
            '"' => {
                let mut text = String::new();
                loop {
                    match chars.next() {
                        None => return Err(format!("Unclosed quote at byte {}.", start + 1)),
                        Some((_, '"')) => break,
                        Some((_, '\\')) => match chars.next_if(|(_, n)| matches!(n, '"' | '\\')) {
                            Some((_, n)) => text.push(n),
                            None => text.push('\\'),
                        },
                        Some((_, c)) => text.push(c),
                    }
                }
                Tok::Str(text)
            }
            '\'' => {
                let mut name = String::new();
                loop {
                    match chars.next() {
                        None => return Err(format!("Unclosed field quote at byte {}.", start + 1)),
                        Some((_, '\'')) => break,
                        Some((_, c)) => name.push(c),
                    }
                }
                Tok::Field(name)
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut end = start + 1;
                while let Some((i, n)) = chars.next_if(|(_, n)| n.is_ascii_digit() || *n == '.') {
                    end = i + n.len_utf8();
                }
                if let Some((i, e)) = chars.next_if(|(_, n)| matches!(n, 'e' | 'E')) {
                    end = i + e.len_utf8();
                    if let Some((i, s)) = chars.next_if(|(_, n)| matches!(n, '+' | '-')) {
                        end = i + s.len_utf8();
                    }
                    while let Some((i, n)) = chars.next_if(|(_, n)| n.is_ascii_digit()) {
                        end = i + n.len_utf8();
                    }
                }
                let text = &source[start..end];
                Tok::Num(
                    text.parse::<f64>()
                        .ok()
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| format!("Cannot read number {text:?}."))?,
                )
            }
            c if c.is_alphabetic() || c == '_' => {
                let mut end = start + c.len_utf8();
                while let Some((i, n)) = chars.next_if(|(_, n)| n.is_alphanumeric() || *n == '_') {
                    end = i + n.len_utf8();
                }
                match &source[start..end] {
                    "AND" => Tok::Op(Op::And),
                    "OR" => Tok::Op(Op::Or),
                    "XOR" => Tok::Op(Op::Xor),
                    "NOT" => Tok::Op(Op::Not),
                    "LIKE" => Tok::Op(Op::Like),
                    word => Tok::Ident(word.to_owned()),
                }
            }
            c => return Err(format!("Unexpected {c:?} in eval expression.")),
        };
        tokens.push_back(token);
    }
    Ok(tokens)
}
