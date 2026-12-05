//! Where the workbench opens: the handles a recipe bound, or a reopened receipt, and
//! the kinds of handle they name.

use serde_json::Value;

/// Where the workbench opens: a snapshot, the named sets that get membership columns,
/// further views to offer as branches and the view to show first.
#[derive(Debug, Clone, PartialEq)]
pub struct Start {
    pub snapshot: String,
    pub named: Vec<(String, String)>,
    pub views: Vec<(String, String)>,
    pub active: Option<String>,
    /// What the start was: "recipe" or the receipt's handle.
    pub origin: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Snapshot,
    Selection,
    View,
    Final,
}

impl Kind {
    pub(super) fn of(handle: &str) -> Option<Self> {
        Some(match handle.split_once('-')?.0 {
            "snap" => Self::Snapshot,
            "set" => Self::Selection,
            "view" => Self::View,
            "final" => Self::Final,
            _ => return None,
        })
    }
}

impl Start {
    /// The start of a recipe: the snapshot bound last; every bound selection as a
    /// named set (by its binding's name, in lower case); every bound view or final
    /// set as a branch; the handle bound last as the first view.
    pub fn from_bindings(bound: &[(String, Value)]) -> Result<Self, String> {
        let mut start = Self {
            snapshot: String::new(),
            named: Vec::new(),
            views: Vec::new(),
            active: None,
            origin: "recipe".into(),
        };
        for (name, value) in bound {
            let Some(handle) = value.as_str() else {
                continue;
            };
            match Kind::of(handle) {
                Some(Kind::Snapshot) => {
                    start.snapshot = handle.to_string();
                    start.active = Some(handle.to_string());
                }
                Some(Kind::Selection) => {
                    let name = name.to_lowercase();
                    start.named.retain(|(known, _)| known != &name);
                    start.named.push((name, handle.to_string()));
                }
                Some(Kind::View | Kind::Final) => {
                    start.views.push((name.clone(), handle.to_string()));
                    start.active = Some(handle.to_string());
                }
                None => {}
            }
        }
        if start.snapshot.is_empty() {
            return Err("the recipe binds no snapshot: bind the `snapshot` of its \
                        `triager_open`, for example \"bind\": {\"S\": \"snapshot\"}"
                .into());
        }
        Ok(start)
    }

    /// The start of a reopened receipt (`triager_open {"receipt": R}`): its snapshot,
    /// the sets it names, every other set as a branch and the saved set first.
    pub fn from_reopened(result: &Value) -> Result<Self, String> {
        let snapshot = result["snapshot"]
            .as_str()
            .ok_or("the reopen result names no snapshot")?
            .to_string();
        let mut start = Self {
            snapshot,
            named: Vec::new(),
            views: Vec::new(),
            active: result["set"].as_str().map(str::to_string),
            origin: result["receipt"].as_str().unwrap_or("receipt").to_string(),
        };
        for set in result["sets"].as_array().into_iter().flatten() {
            let Some(handle) = set["handle"].as_str() else {
                continue;
            };
            if let Some(name) = set["name"].as_str() {
                start.named.push((name.to_string(), handle.to_string()));
            } else if matches!(Kind::of(handle), Some(Kind::View | Kind::Final)) {
                let label = format!(
                    "saved {} ({})",
                    set["kind"].as_str().unwrap_or("view"),
                    set["producer"].as_str().unwrap_or("expression")
                );
                start.views.push((label, handle.to_string()));
            }
        }
        Ok(start)
    }
}
