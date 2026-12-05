//! Splitting a query into its stages, and a stage into its arguments and options:
//! words, quoted strings, lists and `name=value` pairs.

use std::collections::HashMap;

use super::MAX_STAGES;
use super::field::{FieldRef, Fields};

/// Split at `|` outside double quotes and drop ```comments```.
pub(super) fn stages(source: &str) -> Result<Vec<String>, String> {
    let mut out = vec![String::new()];
    let mut chars = source.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        let current = out.last_mut().expect("one stage");
        match c {
            '\\' => {
                current.push(c);
                if let Some(n) = chars.next() {
                    current.push(n);
                }
            }
            '"' => {
                quoted = !quoted;
                current.push(c);
            }
            '`' if !quoted && chars.next_if_eq(&'`').is_some() => {
                if chars.next_if_eq(&'`').is_none() {
                    return Err("Search macros are not supported.".into());
                }
                let mut ticks = 0;
                loop {
                    match chars.next() {
                        Some('`') => {
                            ticks += 1;
                            if ticks == 3 {
                                break;
                            }
                        }
                        Some(_) => ticks = 0,
                        None => return Err("Unclosed ``` comment.".into()),
                    }
                }
                current.push(' ');
            }
            '|' if !quoted => {
                if out.len() == MAX_STAGES {
                    return Err(format!("A query is limited to {MAX_STAGES} stages."));
                }
                out.push(String::new());
            }
            c => current.push(c),
        }
    }
    if quoted {
        return Err("Unclosed quote in search.".into());
    }
    Ok(out)
}

/// Command arguments: words, quoted strings, `=`, `!=`, commas and parentheses.
#[derive(Debug, PartialEq)]
pub(super) enum Arg {
    Word(String),
    Quoted(String),
    Eq,
    Ne,
    Comma,
    Open,
    Close,
}

pub(super) fn args(text: &str) -> Result<Vec<Arg>, String> {
    let mut out = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        out.push(match c {
            c if c.is_whitespace() => continue,
            '=' => Arg::Eq,
            ',' => Arg::Comma,
            '(' => Arg::Open,
            ')' => Arg::Close,
            '!' if chars.next_if_eq(&'=').is_some() => Arg::Ne,
            '"' => {
                let mut s = String::new();
                loop {
                    match chars.next() {
                        None => return Err("Unclosed quote in command arguments.".into()),
                        Some('"') => break,
                        // As the stage splitter does: \" is a quote and \\ stays
                        // an escaped backslash for the regex.
                        Some('\\') => match chars.next_if(|n| matches!(n, '"' | '\\')) {
                            Some('"') => s.push('"'),
                            Some(_) => s.push_str(r"\\"),
                            None => s.push('\\'),
                        },
                        Some(c) => s.push(c),
                    }
                }
                Arg::Quoted(s)
            }
            c => {
                let mut s = String::from(c);
                loop {
                    match chars.peek() {
                        None => break,
                        Some(&n)
                            if n.is_whitespace() || matches!(n, '=' | ',' | '(' | ')' | '"') =>
                        {
                            break;
                        }
                        Some('!') => {
                            let mut ahead = chars.clone();
                            ahead.next();
                            if ahead.peek() == Some(&'=') {
                                break;
                            }
                            s.push('!');
                            chars.next();
                        }
                        Some(&n) => {
                            s.push(n);
                            chars.next();
                        }
                    }
                }
                Arg::Word(s)
            }
        });
    }
    Ok(out)
}

/// Splits `key=value` options from positional arguments.
pub(super) fn options(
    list: Vec<Arg>,
    known: &[&str],
    command: &str,
) -> Result<(Vec<Arg>, HashMap<String, String>), String> {
    let mut positional = Vec::new();
    let mut options = HashMap::new();
    let mut items = list.into_iter().peekable();
    while let Some(item) = items.next() {
        if let Arg::Word(word) = &item
            && items.peek() == Some(&Arg::Eq)
            && known.contains(&word.as_str())
        {
            items.next();
            let value = match items.next() {
                Some(Arg::Word(v) | Arg::Quoted(v)) => v,
                _ => return Err(format!("{command} option {word} needs a value.")),
            };
            options.insert(word.clone(), value);
            continue;
        }
        positional.push(item);
    }
    Ok((positional, options))
}

pub(super) fn boolean(value: &str, option: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "t" | "1" | "yes" => Ok(true),
        "false" | "f" | "0" | "no" => Ok(false),
        _ => Err(format!("{option} takes true or false, got {value:?}.")),
    }
}

pub(super) fn count(value: &str, command: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("{command} expects a whole number, got {value:?}."))
}

pub(super) fn row_field(fields: &Fields, name: &str, command: &str) -> Result<FieldRef, String> {
    let field = fields.resolve(name);
    if field.occurrence() {
        return Err(format!(
            "{command} orders originals, but {name} varies by occurrence. Filter on {name} with search or where first."
        ));
    }
    Ok(field)
}
