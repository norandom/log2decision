# Technology Stack

## Architecture

A Rust workspace of library crates with one binary, `l2d`. Crates depend in one fixed
direction (see `structure.md`). Everything runs in one local process: no server
component, no network access. The triager is a service inside the process, reached by
commands, by MCP tool calls over stdio and by the terminal workbench.

## Core Technologies

- **Language**: Rust only, edition 2024, toolchain pinned in `rust-toolchain.toml`.
- **Reference host**: Windows 11 laptop with an AMD NPU. Linux is expected to work for
  everything except the NPU and is checked in a container for selected paths.
- **One-off tooling**: Python under `tools/`, run with `uv`; never part of the product.

## Key Libraries

- **Polars** is the one tabular data layer (parsing and frames). Other crates import it
  through `l2d_core::polars`, not as a dependency of their own.
- **rusqlite** (bundled SQLite with FTS5) for the store; **faer** for exact vector
  distance; **ort** with AMD's Ryzen AI runtime, loaded at run time, for the NPU.
- **ratatui** and **crossterm** for the workbench; **serde_json** for the wire.
- **argmin** for the baseline's solver. The conformal layer is own code.

## Development Standards

### Dependencies
- Workspace dependencies carry a comment that says why they are there, which features
  are on and what they bring in. Versions are pinned where a newer release would link
  a network crate or another runtime API.
- No cloud, HTTP, async runtime or object-store feature may be enabled. A guard test
  over `Cargo.lock` holds this.

### Memory and resources
- Every operation that can grow is admitted against a budget before it allocates, and
  refuses with the shortfall when it does not fit. Nothing read from an input or a
  receipt is held before it is charged.
- Memory claims are proven by tests with a counting allocator, not by reasoning.
- One job on the NPU at a time; there is no CPU fallback for the encoder.

### Code quality
- `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings` are clean.
- Rust is written and reviewed with the beautiful-rust skills (named in `AGENTS.md`).
- Every source and test file is at most 400 lines; a test enforces it.
- Damaged or crafted input is refused with a reason; it never panics a worker.

### Testing
- Integration tests drive the real service against an independent oracle built in the
  test's support code.
- A fix comes with a test that fails without it. A flaky test is a defect to
  root-cause, not to rerun.
- Behaviour that must not change is shown by evidence outside the test suite as well:
  byte comparison of receipts, replays, and crafted-input runs with no abnormal end.

## Development Environment

### Required tools
Rust (pinned toolchain), PowerShell on the reference host, `uv` for Python one-offs.

### Common commands
```powershell
# Build output stays off the repository
$env:CARGO_TARGET_DIR = '<project target under the build-artifacts drive>'
cargo fmt --all -- --check
cargo clippy --locked -j 4 -p l2d-triager -p l2d-cli --all-targets -- -D warnings
cargo test --locked -j 4 -p l2d-cli -p l2d-triager --no-fail-fast
cargo test --locked -j 4 -p l2d-core --test file_lines
```
Storage limits, the shared target directory and the one-heavy-job rule are in
`AGENTS.md`.

## Key Technical Decisions

- **Local only**: the dependency tree names no network crate, by construction.
- **Distinct originals with occurrence counts** are the unit of work; a per-occurrence
  field or time comes from the occurrence, not from the text.
- **Handles are derived from content**: a set's handle binds its population and what
  made it; its `revision` identifies its membership only.
- **Receipts are content-addressed** and checked on reopen before any value is used;
  the format changes only by a recorded decision.
- **Vendor runtime**: the newest AMD runtime release the tool is built for is pinned
  and its files are checked against a manifest before loading.
- **Model weights and data** live in the project directory (`models/`, `data/`), never
  on the system drive and never in git.

---
_Document standards and patterns, not every dependency_
