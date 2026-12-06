//! Three-valued expressions over named sets, and the names they refer to.

use serde_json::{Value, json};

use super::super::wire::{Fault, MAX_SETS};
use super::State;

/// A set expression over named operands, by their index in the request's `sets`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Expr {
    Name(usize),
    Union(Vec<Expr>),
    Intersection(Vec<Expr>),
    Difference(Box<Expr>, Box<Expr>),
    /// What the parent holds and the operand does not; unknown stays unknown.
    Complement(Box<Expr>),
    /// Whether the persisted state of the named set is the given one: known in or
    /// out for every original, so that an expression can select what a producer did
    /// not evaluate (interface.md, "The `state` selector").
    Is(usize, State),
}

/// The most nodes of an expression, and how deep it may nest.
const MAX_NODES: usize = 64;
const MAX_DEPTH: usize = 8;

impl Expr {
    /// Reads the expression tree of a request: a set name, or an object with exactly
    /// one of `union`, `intersection` (two or more operands), `difference` (two) and
    /// `complement` (one, relative to the parent of the view).
    pub fn parse(value: &Value, names: &[&str]) -> Result<Self, Fault> {
        let mut nodes = 0;
        Self::parse_at(value, names, 0, &mut nodes)
    }

    fn parse_at(
        value: &Value,
        names: &[&str],
        depth: usize,
        nodes: &mut usize,
    ) -> Result<Self, Fault> {
        *nodes += 1;
        if *nodes > MAX_NODES || depth > MAX_DEPTH {
            return Err(Fault::invalid(format!(
                "`expr` has more than {MAX_NODES} nodes or nests deeper than {MAX_DEPTH}"
            )));
        }
        match value {
            Value::String(name) => names
                .iter()
                .position(|known| known == name)
                .map(Expr::Name)
                .ok_or_else(|| {
                    Fault::invalid(format!(
                        "`expr` names the set `{}`, which `sets` does not define",
                        crate::service::wire::clip(name, 64).0
                    ))
                }),
            Value::Object(fields) if fields.len() == 1 => {
                let (operator, operands) = fields.iter().next().expect("one field");
                if operator == "state" {
                    return Self::parse_state(operands, names);
                }
                let operands = operands.as_array().ok_or_else(|| {
                    Fault::invalid(format!("`{operator}` in `expr` takes a list of operands"))
                })?;
                let parsed = |nodes: &mut usize| {
                    operands
                        .iter()
                        .map(|operand| Self::parse_at(operand, names, depth + 1, nodes))
                        .collect::<Result<Vec<_>, _>>()
                };
                match operator.as_str() {
                    "union" | "intersection" if operands.len() < 2 => Err(Fault::invalid(format!(
                        "`{operator}` in `expr` takes two or more operands"
                    ))),
                    "union" => Ok(Expr::Union(parsed(nodes)?)),
                    "intersection" => Ok(Expr::Intersection(parsed(nodes)?)),
                    "difference" if operands.len() != 2 => Err(Fault::invalid(
                        "`difference` in `expr` takes exactly two operands",
                    )),
                    "complement" if operands.len() != 1 => Err(Fault::invalid(
                        "`complement` in `expr` takes exactly one operand",
                    )),
                    "complement" => {
                        let mut one = parsed(nodes)?;
                        Ok(Expr::Complement(Box::new(one.pop().expect("one operand"))))
                    }
                    "difference" => {
                        let mut both = parsed(nodes)?;
                        let right = both.pop().expect("two operands");
                        let left = both.pop().expect("two operands");
                        Ok(Expr::Difference(Box::new(left), Box::new(right)))
                    }
                    other => Err(Fault::invalid(format!(
                        "`expr` uses `{}`; the operators are `union`, `intersection`, \
                         `difference` and `complement`",
                        crate::service::wire::clip(other, 64).0
                    ))),
                }
            }
            _ => Err(Fault::invalid(
                "`expr` is a set name or an object with one of `union`, `intersection`, \
                 `difference`, `complement` and `state`",
            )),
        }
    }

    /// `{"state": {"set": NAME, "is": "in" | "out" | "not_evaluated"}}`.
    fn parse_state(selector: &Value, names: &[&str]) -> Result<Self, Fault> {
        let refused = || {
            Fault::invalid(
                "`state` in `expr` is an object {\"set\": a name of `sets`, \"is\": \"in\", \
                 \"out\" or \"not_evaluated\"}",
            )
        };
        let fields = selector
            .as_object()
            .filter(|fields| fields.len() == 2)
            .ok_or_else(refused)?;
        let (Some(Value::String(set)), Some(Value::String(is))) =
            (fields.get("set"), fields.get("is"))
        else {
            return Err(refused());
        };
        let index = names.iter().position(|known| known == set).ok_or_else(|| {
            Fault::invalid(format!(
                "`state` in `expr` names the set `{}`, which `sets` does not define",
                crate::service::wire::clip(set, 64).0
            ))
        })?;
        let state = match is.as_str() {
            "in" => State::In,
            "out" => State::Out,
            "not_evaluated" => State::Unknown,
            _ => return Err(refused()),
        };
        Ok(Expr::Is(index, state))
    }

    /// The membership of one original, given its membership in every operand.
    pub fn eval(&self, operand: &impl Fn(usize) -> State) -> State {
        match self {
            Expr::Name(index) => operand(*index),
            Expr::Union(parts) => parts
                .iter()
                .fold(State::Out, |state, part| state.or(part.eval(operand))),
            Expr::Intersection(parts) => parts
                .iter()
                .fold(State::In, |state, part| state.and(part.eval(operand))),
            Expr::Difference(left, right) => left.eval(operand).and(right.eval(operand).not()),
            Expr::Complement(inner) => inner.eval(operand).not(),
            Expr::Is(index, state) => {
                if operand(*index) == *state {
                    State::In
                } else {
                    State::Out
                }
            }
        }
    }

    /// The expression with every name replaced by `named`: the canonical form a view
    /// records and its handle is derived from.
    pub fn describe(&self, named: &impl Fn(usize) -> Value) -> Value {
        let list = |parts: &[Expr]| -> Vec<Value> {
            parts.iter().map(|part| part.describe(named)).collect()
        };
        match self {
            Expr::Name(index) => named(*index),
            Expr::Union(parts) => json!({"union": list(parts)}),
            Expr::Intersection(parts) => json!({"intersection": list(parts)}),
            Expr::Difference(left, right) => {
                json!({"difference": [left.describe(named), right.describe(named)]})
            }
            Expr::Complement(inner) => json!({"complement": [inner.describe(named)]}),
            Expr::Is(index, state) => json!({"state": {"set": named(*index), "is": state.name()}}),
        }
    }
}

/// Checks the names of a request's `sets`: at most `most`, each a short identifier.
pub(crate) fn check_names<'a>(
    names: impl Iterator<Item = &'a String>,
    most: usize,
) -> Result<(), Fault> {
    let mut count = 0;
    for name in names {
        count += 1;
        let usable = (1..=16).contains(&name.len())
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
            && name.as_bytes()[0].is_ascii_lowercase();
        if !usable {
            return Err(Fault::invalid(
                "a name in `sets` is 1 to 16 lower-case letters, digits or '_' and starts \
                 with a letter",
            ));
        }
    }
    if count > most.min(MAX_SETS) {
        return Err(Fault::invalid(format!(
            "`sets` names {count} sets; at most {} are taken here",
            most.min(MAX_SETS)
        )));
    }
    Ok(())
}
