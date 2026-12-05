//! The tokens of a `search` expression: terms, quoted phrases, `TERM()` and `CASE()`
//! directives, comparisons, parentheses and operators.

use std::{collections::VecDeque, iter::Peekable, str::CharIndices};

use super::{Compare, MAX_TOKENS};

#[derive(Debug)]
pub(super) enum Token {
    Word(String),
    Quoted(String),
    /// `TERM(...)` (false) or `CASE(...)` (true).
    Directive(bool, String),
    Compare(Compare),
    Open,
    Close,
    Comma,
    And,
    Or,
    Not,
    In,
}

fn stop(c: char) -> bool {
    c.is_whitespace() || matches!(c, '(' | ')' | '"' | '=' | '!' | '<' | '>' | ',' | '|')
}

fn quoted(chars: &mut Peekable<CharIndices<'_>>, start: usize) -> Result<String, String> {
    let mut word = String::new();
    loop {
        let Some((_, c)) = chars.next() else {
            return Err(format!("Unclosed quote at byte {}.", start + 1));
        };
        match c {
            '"' => return Ok(word),
            '\\' if chars.next_if(|(_, n)| *n == '"').is_some() => word.push('"'),
            // Keep an escaped backslash escaped for wildcard translation.
            '\\' if chars.next_if(|(_, n)| *n == '\\').is_some() => word.push_str(r"\\"),
            c => word.push(c),
        }
    }
}

fn directive(chars: &mut Peekable<CharIndices<'_>>, name: &str) -> Result<String, String> {
    while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {}
    let inner = if let Some((start, _)) = chars.next_if(|(_, c)| *c == '"') {
        let text = quoted(chars, start)?;
        while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {}
        if chars.next_if(|(_, c)| *c == ')').is_none() {
            return Err(format!("{name}() takes one term."));
        }
        text
    } else {
        let mut text = String::new();
        loop {
            match chars.next() {
                Some((_, ')')) => break,
                Some((_, c)) => text.push(c),
                None => return Err(format!("{name}( is missing its closing parenthesis.")),
            }
        }
        text.trim().to_owned()
    };
    if inner.is_empty() {
        return Err(format!("{name}() needs a term."));
    }
    Ok(inner)
}

pub(super) fn lex(source: &str) -> Result<VecDeque<Token>, String> {
    let mut tokens = VecDeque::new();
    let mut chars = source.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if tokens.len() == MAX_TOKENS {
            return Err(format!("A search stage is limited to {MAX_TOKENS} tokens."));
        }
        let token = match ch {
            '(' => Token::Open,
            ')' => Token::Close,
            ',' => Token::Comma,
            '"' => Token::Quoted(quoted(&mut chars, start)?),
            '=' => {
                if chars.next_if(|(_, n)| *n == '=').is_some() {
                    return Err("search compares fields with =. == belongs to where.".into());
                }
                Token::Compare(Compare::Eq)
            }
            '!' => {
                if chars.next_if(|(_, n)| *n == '=').is_none() {
                    return Err("Use NOT to negate an expression or != to compare a field.".into());
                }
                Token::Compare(Compare::Ne)
            }
            '<' | '>' => {
                let equal = chars.next_if(|(_, n)| *n == '=').is_some();
                Token::Compare(match (ch, equal) {
                    ('<', true) => Compare::Le,
                    ('<', false) => Compare::Lt,
                    (_, true) => Compare::Ge,
                    (_, false) => Compare::Gt,
                })
            }
            '|' => return Err("Unexpected | inside a search stage.".into()),
            '[' => return Err("Subsearches ([ ... ]) are not supported.".into()),
            '`' => return Err("Search macros are not supported.".into()),
            _ => {
                let mut word = String::new();
                let mut c = ch;
                loop {
                    if c == '\\' {
                        match chars.peek().map(|&(_, n)| n) {
                            Some(n @ ('*' | '\\')) => {
                                word.push('\\');
                                word.push(n);
                                chars.next();
                            }
                            Some(n) if stop(n) => {
                                word.push(n);
                                chars.next();
                            }
                            _ => word.push('\\'),
                        }
                    } else {
                        word.push(c);
                    }
                    match chars.next_if(|&(_, n)| !stop(n)) {
                        Some((_, n)) => c = n,
                        None => break,
                    }
                }
                match word.as_str() {
                    "AND" => Token::And,
                    "OR" => Token::Or,
                    "NOT" => Token::Not,
                    "IN" => Token::In,
                    "XOR" => {
                        return Err(
                            "XOR is not a search operator. Use where, or quote it to search the text."
                                .into(),
                        );
                    }
                    "TERM" | "CASE" if chars.next_if(|(_, n)| *n == '(').is_some() => {
                        Token::Directive(word == "CASE", directive(&mut chars, &word)?)
                    }
                    _ => Token::Word(word),
                }
            }
        };
        tokens.push_back(token);
    }
    Ok(tokens)
}
