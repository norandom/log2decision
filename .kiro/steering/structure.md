# Project Structure

## Organization Philosophy

Layered crates with one fixed dependency direction, and inside a crate modules split
by responsibility. A file holds one responsibility and stays at or under 400 lines; a
module that grows gets child modules rather than a longer file.

## Directory Patterns

### Library crates
**Location**: `crates/l2d-<area>/`
**Purpose**: One area each: `core` (input, memory, archives, shared types), `baseline`
(scorer, redaction), `encoder` (NPU session), `store`, `decide` (calibration, policy),
`assess`, `eval`, `triager` (service, MCP, workbench), `train` (optional, off the
default build).
**Rule**: a crate imports only from crates earlier in the order stated at the top of
the workspace `Cargo.toml`. `l2d-cli` is last and is the only binary.

### Modules and their children
**Location**: `crates/<crate>/src/<module>.rs` with `src/<module>/<child>.rs`
**Purpose**: The parent file declares the children, re-exports what siblings need and
holds the module's documentation. New modules use this form, not `mod.rs` (two older
modules, `l2d-core` `adapters` and `l2d-cli` `cmd`, still have one).
**Example**: `service/allocate.rs` with `allocate/budget.rs`, `allocate/rules.rs`,
`allocate/fill.rs`.

### Integration tests
**Location**: `crates/<crate>/tests/<name>.rs`, or `tests/<name>/main.rs` with modules
once a test file would pass the size limit, so it stays one test binary.
**Purpose**: Drive the public surface. Shared helpers live in `tests/support/`.
**Example**: `tests/service_receipts/main.rs` with `crafted.rs`, `replayed.rs`;
memory proofs are binaries of their own named `*_memory`.

### Documents
**Location**: `docs/`
**Purpose**: Dated decision and measurement records, `docs/YYYY-MM-DD-<topic>.md`,
each indexed from the README; qualification walkthroughs under `docs/qualification/`.
A result is recorded where it was measured, with the command to repeat it.

### Data, models, runtime
**Location**: `data/<dataset>/`, `models/`, `runtime/`
**Purpose**: Data sets by name with a README on how to obtain them; model weights;
the vendor runtime with its manifests. Contents are not committed.

### Tools
**Location**: `tools/<purpose>/`
**Purpose**: Python and scripts for qualification, science gates and scale runs. Not
linked into the product; the same 400-line limit applies.

### Specs and steering
**Location**: `.kiro/specs/<feature>/`, `.kiro/steering/`
**Purpose**: Requirements, design, interface and tasks per feature; implementation
notes for later tasks are appended to `tasks.md`. `.kiro/handover.md` states where the
work stands.

## Naming Conventions

- **Crates**: `l2d-<area>`; the binary is `l2d`.
- **Files and modules**: `snake_case`, named for what they hold (`reopen_header.rs`,
  `save_publish.rs`), not for a pattern or a layer.
- **Tests**: a sentence that states the behaviour
  (`a_request_that_breaks_a_rule_of_a_budget_is_refused_as_damaged`).
- **Handles on the wire**: a kind prefix, `-` and 32 lower-case hex digits
  (`snap-`, `set-`, `view-`, `final-`, `rcpt-`).
- **Commits**: conventional prefix with the crate as scope, `fix(triager): …`.

## Import Organization

```rust
use std::sync::Arc;                      // std

use l2d_core::L2dError;                  // other crates
use serde_json::{Value, json};

use super::super::membership::Expr;      // this crate, relative
use super::damaged;
```

- Import once per file; no inline `crate::…` paths repeated through a file.
- A parent module re-exports with `pub(crate) use` what other modules of the crate
  need; visibility is the narrowest that compiles (`pub(super)`, `pub(crate)`).
- Polars comes through `l2d_core::polars`.

## Code Organization Principles

- **One list of rules**: a rule that two paths must share (a request and a reopened
  receipt, say) lives in one function both call.
- **Read, then state again**: what is read from outside is parsed into its typed form
  and described again from that form; no string is trusted by its text.
- **Doc comments say what a thing is and why**, in plain sentences, including the
  invariant a function relies on.
- **A move is only a move**: a commit that splits a file changes no behaviour; style
  findings from it become follow-ups.
- **Work lands on `main`** in reviewed commits; evidence and scratch files stay
  outside the repository.

---
_Document patterns, not file trees. New files following patterns shouldn't require updates_
