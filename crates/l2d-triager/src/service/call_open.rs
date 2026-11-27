//! The requests of `triager_open` and `triager_save`: what they read, and the
//! directories the host allowed.

use std::path::PathBuf;

use l2d_core::ZipInputSettings;
use l2d_core::zip_input::MAX_RECORD_BYTES;
use serde_json::json;

use super::ops::OpenTask;
use super::state::Task;
use super::wire::transport_bytes;
use super::wire::{Fault, MAX_SETS};
use super::{
    Args, DisclosureProfile, ENTRY_ECHO_TRANSPORT_BYTES, MAX_ENTRY_PATTERN_BYTES, Service,
};
use super::{project, receipt, state, wire};

impl Service {
    // --- Requests --------------------------------------------------------------------

    pub(super) fn parse_open(
        &self,
        args: &Args<'_>,
    ) -> Result<(Task, Option<(String, String)>), Fault> {
        if args.has("receipt") {
            args.only(&["v", "receipt", "idempotency_key"])?;
            let name = args.required_text("receipt")?;
            let path = receipt::receipt_path(&self.shared.config, name)?;
            if !path.is_file() {
                return Err(Fault::new(
                    "unknown_receipt",
                    format!("the receipt directory holds no receipt `{name}`"),
                ));
            }
            let task = receipt::ReopenTask {
                receipt: name.to_string(),
                path,
            };
            return Ok((Task::Reopen(task), args.key("triager_open")?));
        }
        if args.has("snapshot") {
            // An explicit re-scan: the occurrence projection of a snapshot that is open.
            args.only(&["v", "snapshot", "projections", "idempotency_key"])?;
            let snapshot = self
                .registry()
                .require_snapshot(args.required_text("snapshot")?)?;
            state::source_not_retained(&snapshot, "an occurrence projection")?;
            let spec = project::Spec::parse(args.required("projections")?)?;
            let task = project::ProjectTask {
                source: project::ProjectSource::Snapshot(snapshot),
                spec,
            };
            return Ok((Task::Project(Box::new(task)), args.key("triager_open")?));
        }
        let projections = args
            .get("projections")
            .map(project::Spec::parse)
            .transpose()?;
        let (task, key) = self.parse_source(args)?;
        match projections {
            None => Ok((Task::Open(task), key)),
            Some(spec) => Ok((
                Task::Project(Box::new(project::ProjectTask {
                    source: project::ProjectSource::Open(task),
                    spec,
                })),
                key,
            )),
        }
    }

    /// `triager_save`: a candidate view or a final work set, with an optional
    /// `parent_receipt` when the saved set replays the recipe of another receipt.
    pub(super) fn parse_save(
        &self,
        args: &Args<'_>,
    ) -> Result<(receipt::SaveTask, Option<(String, String)>), Fault> {
        args.only(&["v", "handle", "sets", "idempotency_key", "parent_receipt"])?;
        if self.shared.config.receipts.is_none() {
            return Err(Fault::new(
                "receipts_not_configured",
                "the host configured no receipt directory; nothing is saved",
            ));
        }
        let set = self.registry().require_set(args.required_text("handle")?)?;
        if set.kind == state::SetKind::Selection {
            return Err(Fault::new(
                "wrong_handle_kind",
                format!(
                    "`{}` is a selection; a receipt retains a candidate view or a final work \
                     set: compose a view of it with `triager_compose` and save that",
                    set.handle
                ),
            ));
        }
        let parent_receipt = match args.text("parent_receipt")? {
            None => None,
            Some(parent) => {
                let path = receipt::receipt_path(&self.shared.config, parent)?;
                if !path.is_file() {
                    return Err(Fault::new(
                        "unknown_receipt",
                        format!("the receipt directory holds no receipt `{parent}`"),
                    ));
                }
                Some(parent.to_string())
            }
        };
        // The sets the hunt goes on with beside the saved one, such as a C that was not
        // used to make it: retained with it, over its originals.
        let beside = self.named_sets(args, &set.snapshot.handle, MAX_SETS)?;
        let lineage = receipt::lineage(
            &set,
            &beside
                .iter()
                .map(|(_, set)| set.clone())
                .collect::<Vec<_>>(),
        )?;
        let task = receipt::SaveTask {
            set,
            lineage,
            named: beside
                .iter()
                .map(|(name, set)| (name.clone(), set.handle.clone()))
                .collect(),
            parent_receipt,
        };
        Ok((task, args.key("triager_save")?))
    }

    fn parse_source(&self, args: &Args<'_>) -> Result<(OpenTask, Option<(String, String)>), Fault> {
        args.only(&["v", "source", "projections", "idempotency_key"])?;
        let source = Args::of(args.required("source")?, "source")?;
        if let Some(adapter) = source.text("adapter")?
            && adapter != "zip"
        {
            return Err(Fault::unsupported(format!(
                "the adapter `{}` is not served by this revision: sources are ZIP archives \
                 (`zip`)",
                wire::clip(adapter, 64).0
            )));
        }
        source.only(&["ref", "path", "adapter", "entries", "max_record_bytes"])?;
        let config = &self.shared.config;
        let (path, named, public) = match (source.text("ref")?, source.text("path")?) {
            (Some(name), None) => {
                let found = config
                    .sources
                    .iter()
                    .find(|known| known.name == name)
                    .ok_or_else(|| {
                        Fault::new(
                            "unknown_source",
                            format!("the host registered no source `{}`", wire::clip(name, 64).0),
                        )
                    })?;
                (
                    found.path.clone(),
                    json!({"ref": name}),
                    found.public_fixture,
                )
            }
            (None, Some(path)) => {
                let path = PathBuf::from(path);
                self.require_allowed(&path)?;
                let shown = wire::display(&path.to_string_lossy(), wire::MAX_PATH_BYTES).0;
                (path, json!({"path": shown}), false)
            }
            _ => {
                return Err(Fault::invalid(
                    "`source` names exactly one of `ref` (a source the host registered) and \
                     `path` (an archive below a directory the host allowed)",
                ));
            }
        };
        if config.profile == DisclosureProfile::PublicDevelopment && !public {
            return Err(Fault::new(
                "disclosure_refused",
                "the host runs the public-development profile, which opens only sources it \
                 declared public fixtures; this source is private",
            ));
        }
        let mut zip = ZipInputSettings::default();
        if let Some(entries) = source.get("entries") {
            let entries = entries
                .as_array()
                .filter(|list| list.len() <= 64)
                .ok_or_else(|| {
                    Fault::invalid("`source.entries` is a list of at most 64 entry patterns")
                })?;
            // The patterns are part of what the snapshot binds, and every result about
            // the source states them whole: they are bounded here, before anything is
            // read, so that the result of the open always fits the response limit.
            let mut total = 0;
            for entry in entries {
                match entry.as_str() {
                    Some(pattern) if !pattern.is_empty() => {
                        total += pattern.len();
                        if total > MAX_ENTRY_PATTERN_BYTES {
                            break;
                        }
                        zip.entries.push(pattern.to_string());
                    }
                    _ => {
                        return Err(Fault::invalid(
                            "an entry pattern in `source.entries` is a string that is not \
                             empty",
                        ));
                    }
                }
            }
            // Written as JSON a pattern can take several times its bytes (a control
            // character is six); what counts is what the result will carry.
            let echoed = transport_bytes(&json!(zip.entries).to_string());
            if total > MAX_ENTRY_PATTERN_BYTES || echoed > ENTRY_ECHO_TRANSPORT_BYTES {
                return Err(Fault::invalid(format!(
                    "the patterns of `source.entries` take more than \
                     {MAX_ENTRY_PATTERN_BYTES} bytes together, or more than \
                     {ENTRY_ECHO_TRANSPORT_BYTES} bytes of a response once written as JSON; \
                     a snapshot states its entry patterns in every result about it, so they \
                     are kept short. Nothing was read"
                )));
            }
        }
        if let Some(bytes) = source.get("max_record_bytes") {
            zip.max_record_bytes = bytes
                .as_u64()
                .filter(|bytes| (1..=MAX_RECORD_BYTES).contains(bytes))
                .ok_or_else(|| {
                    Fault::invalid(format!(
                        "`source.max_record_bytes` is a whole number from 1 to \
                         {MAX_RECORD_BYTES}"
                    ))
                })?;
        }
        let task = OpenTask {
            path,
            zip,
            named,
            public,
        };
        Ok((task, args.key("triager_open")?))
    }

    /// A path a client names must lie below a directory the host allowed, by its
    /// resolved location.
    fn require_allowed(&self, path: &std::path::Path) -> Result<(), Fault> {
        if !path.is_absolute() {
            return Err(Fault::invalid("`source.path` is an absolute path"));
        }
        let refused = || {
            Fault::new(
                "path_not_allowed",
                "`source.path` does not name a file below a directory the host allowed; \
                 nothing was opened",
            )
        };
        let resolved = std::fs::canonicalize(path).map_err(|_| refused())?;
        let allowed =
            self.shared.config.allowed_roots.iter().any(|root| {
                std::fs::canonicalize(root).is_ok_and(|root| resolved.starts_with(root))
            });
        if allowed && resolved.is_file() {
            Ok(())
        } else {
            Err(refused())
        }
    }
}
