//! The values page of a field: asked for by Enter on the field, shown as a menu of
//! drills, and kept for its view when it ends after the analyst moved on, so Enter on
//! the field shows it later without another call.

use serde_json::{Value, json};

use super::op::{Action, Item, Mode, Op};
use super::{Workbench, draw, pair};

/// One value of a values page with its counts.
#[derive(Debug, Clone)]
pub(super) struct ValueRow {
    pub(super) text: String,
    pub(super) originals: u64,
    pub(super) occurrences: u64,
}

/// A values page as the service returned it: the field, its listed values, the
/// originals and occurrences without a value, and how many values the field has.
///
/// It holds no more than the text of the result it was read from, which the service
/// bounds (`wire::MAX_RESULT_BYTES`); a page lists at most `VALUE_ROWS` values.
#[derive(Debug, Clone)]
pub(super) struct Values {
    pub(super) field: String,
    pub(super) rows: Vec<ValueRow>,
    pub(super) missing: (u64, u64),
    pub(super) total: u64,
    pub(super) ranking_exact: bool,
}

impl Values {
    /// Reads the values page of `field` from a `triager_inspect` result.
    pub(super) fn from_result(field: String, result: &Value) -> Self {
        let rows = result["field"]["values"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|value| {
                let (originals, occurrences) = pair(value);
                Some(ValueRow {
                    text: value["value"].as_str()?.to_string(),
                    originals,
                    occurrences,
                })
            })
            .collect();
        Self {
            field,
            rows,
            missing: pair(&result["field"]["missing"]),
            total: result["page"]["values_total"].as_u64().unwrap_or(0),
            ranking_exact: result["field"]["ranking_exact"] != false,
        }
    }
}

impl Workbench {
    /// Enter on the selected field: shows the page kept for this view when it is that
    /// field's, and otherwise asks for the page.
    pub(super) fn open_values(&mut self) -> Result<(), String> {
        let active = self.active;
        let field = self.frames[active]
            .fields
            .ready()
            .and_then(|fields| fields.get(self.field_index))
            .map(|field| field.name.clone())
            .ok_or("No field is selected.")?;
        // The kept page moves into the menu: it is held once, not copied.
        match self.frames[active]
            .values
            .take_if(|kept| kept.field == field)
        {
            Some(kept) => self.show_values(active, kept),
            None => self.queue.push_back(Op::Values {
                frame: active,
                field,
            }),
        }
        Ok(())
    }

    /// A values page that ended: shown where the analyst asked for it, otherwise kept
    /// for its view (replacing the page kept before) and announced.
    pub(super) fn values_ready(&mut self, frame: usize, values: Values) {
        if self.waiting_on(frame) {
            self.show_values(frame, values);
            return;
        }
        self.notice = format!(
            "The values of {} are ready; Enter on the field opens them.",
            draw::safe(&values.field)
        );
        self.frames[frame].values = Some(values);
    }

    /// The menu of a values page: each value, and the originals without one, drill.
    fn show_values(&mut self, frame: usize, values: Values) {
        let Values {
            field,
            rows,
            missing,
            total,
            ranking_exact,
        } = values;
        let label = |what: &str, (originals, occurrences): (u64, u64)| {
            format!("{what:<24} {occurrences:>9} occ. {originals:>8} orig.")
        };
        let mut items: Vec<Item> = rows
            .into_iter()
            .map(|row| Item {
                label: label(
                    &draw::excerpt(&row.text, 24),
                    (row.originals, row.occurrences),
                ),
                action: Action::Op(self.refine(
                    frame,
                    format!("{field} = {}", row.text),
                    json!({"kind": "field", "field": field, "value": row.text}),
                )),
            })
            .collect();
        if missing.0 > 0 {
            items.push(Item {
                label: label("(missing)", missing),
                action: Action::Op(self.refine(
                    frame,
                    format!("{field} missing"),
                    json!({"kind": "field", "field": field, "missing": true}),
                )),
            });
        }
        let ranking = if ranking_exact {
            ""
        } else {
            ", ranked among retained values"
        };
        self.mode = Mode::Menu {
            title: format!(
                "{} · {} of {total} values by occurrences{ranking}",
                draw::safe(&field),
                items.len()
            ),
            items,
            selected: 0,
        };
    }
}
