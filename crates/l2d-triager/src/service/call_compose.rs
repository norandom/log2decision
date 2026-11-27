//! The request of `triager_compose`, and the named sets of a request.

use super::inspect::Named;
use super::membership::{Expr, check_names};
use super::ops::ComposeTask;
use super::state::Task;
use super::wire::{Fault, MAX_SETS};
use super::{Args, Service};
use super::{allocate, state};

impl Service {
    /// The named sets of a request, each a selection or view of `snapshot`.
    pub(super) fn named_sets(
        &self,
        args: &Args<'_>,
        snapshot: &str,
        most: usize,
    ) -> Result<Named, Fault> {
        let Some(sets) = args.get("sets") else {
            return Ok(Named::new());
        };
        let sets = sets
            .as_object()
            .ok_or_else(|| Fault::invalid("`sets` maps names to selection or view handles"))?;
        check_names(sets.keys(), most)?;
        let registry = self.registry();
        let mut named = Named::with_capacity(sets.len());
        for (name, handle) in sets {
            let handle = handle
                .as_str()
                .ok_or_else(|| Fault::invalid("a value in `sets` is a handle"))?;
            let set = registry.require_set(handle)?;
            if set.snapshot.handle != snapshot {
                return Err(Fault::new(
                    "mixed_snapshots",
                    format!(
                        "`{name}` is a set of the snapshot `{}` and this call is about `{}`; \
                         sets of different snapshots are not combined",
                        set.snapshot.handle, snapshot
                    ),
                ));
            }
            named.push((name.clone(), set));
        }
        Ok(named)
    }

    pub(super) fn parse_compose(
        &self,
        args: &Args<'_>,
    ) -> Result<(Task, Option<(String, String)>), Fault> {
        let allocating = match args.required_text("mode")? {
            "view" => false,
            "allocate" => true,
            _ => return Err(Fault::invalid("`mode` is `view` or `allocate`")),
        };
        if allocating {
            args.only(&[
                "v",
                "mode",
                "snapshot",
                "scope",
                "sets",
                "expr",
                "budget",
                "idempotency_key",
            ])?;
        } else {
            args.only(&[
                "v",
                "mode",
                "snapshot",
                "scope",
                "sets",
                "expr",
                "idempotency_key",
            ])?;
        }
        let snapshot = self
            .registry()
            .require_snapshot(args.required_text("snapshot")?)?;
        let scope = match args.text("scope")? {
            None => state::Population::All(snapshot.clone()),
            Some(handle) => self.registry().require_population(handle)?,
        };
        if scope.snapshot().handle != snapshot.handle {
            return Err(Fault::new(
                "mixed_snapshots",
                format!(
                    "`scope` is of the snapshot `{}` and `snapshot` is `{}`",
                    scope.snapshot().handle,
                    snapshot.handle
                ),
            ));
        }
        let sets = self.named_sets(args, &snapshot.handle, MAX_SETS)?;
        if sets.is_empty() {
            return Err(Fault::invalid(
                "`sets` names the selections and views the expression uses",
            ));
        }
        let names: Vec<&str> = sets.iter().map(|(name, _)| name.as_str()).collect();
        let expr = Expr::parse(args.required("expr")?, &names)?;
        if allocating {
            let (total, pools, scores) =
                allocate::parse_budget(args.required("budget")?, &names, &sets)?;
            let task = allocate::AllocateTask {
                snapshot,
                scope,
                sets,
                expr,
                total,
                pools,
                scores,
            };
            return Ok((Task::Allocate(task), args.key("triager_compose")?));
        }
        Ok((
            Task::Compose(ComposeTask {
                snapshot,
                scope,
                sets,
                expr,
            }),
            args.key("triager_compose")?,
        ))
    }
}
