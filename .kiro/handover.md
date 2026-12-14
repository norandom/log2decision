# Handover: npu-log-decision

## Where the work stands (14 December 2026)

**State.** `origin/main` == `main` == the commit of this handover; the tree is clean apart from the untracked `.openidea/`, which is not ours. The tag `v0.1.0` is on 0a54a09 and pushed. Since the tag, the work is the 400-line split of the crates after `l2d-triager` (step 10 below holds the record and the method).

**Done since the tag (all reviewed by a fresh reviewer, committed and pushed):**
- `l2d-core`: C1–C6 (c413160 … 69435e6), 23 files.
- `l2d-store`: S1–S4 (c48d0f4 … a17467b), 10 files.
- Method order of split `impl` blocks in the older triager units (ca3cf52): the public pages of `Workbench`, `Workflow` and `Scope` listed their methods in another order since T5–T7, also in v0.1.0; repaired by `mod` line order. Evidence: `D:\BuildArtifacts\log2decision\split-400\impl-order\`.
- `l2d-decide`: D1 (f7f1afa) `conformal`, `close_enough`, `exploration`; D2 (ab8d2dc) `fill`, `policy`, `triage` (no source file of the crate is left on the allow list); D3 (33ac439) the tests `conformal`, `conformal_csic`, `conformal_fixture`, `close_enough`; D4 (c7c433b) the tests `policy`, `triage`, `triage_memory`; D5 (255f76e) the tests `encode_store`, `npu_encode_store`, with which no file of the crate is left on the allow list. The crate's tests were 154 passed and 8 ignored (162 tests in 18 binaries) before and after every unit.
- `l2d-baseline`: B1 (3509c4c) `redact`, `markscore`, `logreg`; B2 (bab1ea6) `scorer` (no source file of the crate is left on the allow list). The crate's tests were 132 passed and 7 ignored (139 tests in 13 binaries) before and after both units; its public rustdoc build has no warning, its private build one, unmoved.
- `l2d-baseline` tests: B3 (24c2b40) split the scorer tests. B4 (5d6962b) split the redact and markscore tests. B5 (a6873be) split hashing, logreg and markscore_memory. Every Rust file in this crate now meets the 400-line limit. Across B4 and B5, the 13 integration binaries retained all 139 tests, with 132 passing and seven ignored. Evidence is in `split-400/B4/dec14` and `split-400/B5/dec14`.

- `l2d-encoder` (6e45396) split eight source files and fourteen integration-test or support files. The largest resulting files have 399 lines. Four runs on each side gave 162 passed, 24 ignored and one filtered host-device query. The reviewer checked 597 function bodies and the rendered public API. Evidence is in `split-400/encoder-20261214/`.

**400-line refactor complete (14 December).** Commit 9b3edd0 split the final five eval files, 16 CLI files and 12 Python files. The guard now covers 812 Rust files under `crates/` and 81 Python files under `tools/`, with zero exceptions. The largest Rust file has 400 lines. The largest Python file has 364.

The four paired runs for each Rust crate retained the original results. Eval passed 52 tests with one ignored. The CLI passed 112 with one ignored. Workspace formatting, Clippy and the file-size guard passed. The Python checks covered 51 provisioning tests, 11 science tests, module exports, CLI help and oracle output.

Commit d3e5089 updated the core scale harness for task 3.1. On a snapshot without projections, it checks that field and histogram inspection return a rescan estimate without scanning the archive. It checks unsupported operations and refinements that require projections separately. The streamed, spill and tight legs passed on 24,008 records. Replaying the named-field and histogram rescans read the archive once each and scored zero rows. A separate service issue remains open. On a snapshot without projections, a fields summary with no named field offers a rescan with an empty projection declaration. Replaying it returns invalid_arguments. Evidence for the refactor and the core leg is under `split-400/final33/`.

**How a unit is run** (owner decisions of 5 and 7 December; reusable briefs since 8 December):
- The four briefs are in `D:\BuildArtifacts\log2decision\split-400\briefs\`: `source-unit.md` and `test-unit.md` for the implementer, `source-review.md` and `test-review.md` for the reviewer. They hold every rule of the method, including all the rules the reviews added (step 10 below lists them). A unit's prompt says "read the brief" and adds only the particulars: unit, crate, files with lengths, HEAD, evidence folder `split-400\<UNIT>\`, the crate's state (test counts, doc warnings, ignored tests), and what is particular to the files. A review prompt adds the old → new files and the implementer's declared points as numbered questions.
- **Models (owner, evening of 8 December): from D5 on the implementer and the reviewer run on GLM-5.4 high** (`zai/glm-5.4#high` in OpenCode), each unit still reviewed by a fresh reviewer and gated, until the owner says otherwise. Up to D4 they ran on Opus high (the decision of 5 December below). The coordinator since the evening of 8 December is OpenCode on GLM-5.4 (before: Claude Code). The implementer leaves the unit uncommitted; a fresh reviewer checks it with its own scripts (based on the previous reviewer's, in `split-400\<UNIT>\review\`). A regroup the review asks for goes back to the same implementer (resume it with a message); a comment or doc line is fixed directly, then fmt, clippy, `file_lines` and the affected tests are run again. Then commit on `main` (`refactor(<crate>): …` for source units, `test(<crate>): …` for test units) and push: the owner gave a standing yes for pushes of reviewed commits whose gates pass; tags are always asked for. Attribution (owner, 8 December): a commit ends with `Co-Authored-By: GLM-5.4 <noreply@z.ai>` for work GLM-5.4 did; before it, with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; a commit both worked on names both.
- On 14 December the owner approved parallel Codex implementation for B4 and B5. A separate reviewer checked both units. The B5 implementer edited and checked the source in a detached worktree. The coordinator ran Cargo serially on the integrated tree.
- Each unit's style findings go to `D:\BuildArtifacts\log2decision\split-400\followups.md`, not into the unit.
- The machine is shared: another project (`D:\Source\drift-rdp`) runs long cargo jobs. Every cargo run waits until no cargo or rustc process runs and RAM is below 85 % (the laptop kills at 92 %); waits of up to 45 minutes are normal. Never stop a process this work did not start. Logs go under `D:\BuildArtifacts\log2decision\`, never into the repository (two agents left logs in the repository root; both were removed).
- 33 tracked `.rs` files are LF in the working tree (`core.autocrlf=true`); every file a unit writes is CRLF, and proofs compare content with line endings normalised.
- In OpenCode: `C:\Users\mariu\Source` is a junction to `D:\Source`, so the session's working directory is the repository. The Skill tool offers `kiro-review` but not the beautiful-rust skills: a subagent reads the `SKILL.md` of `rust-best-practices` or `rust-review` under `C:\Users\mariu\.claude\plugins\cache\beautiful-rust\beautiful-rust\1.6.0\skills\` instead, and says so in its report. The provider `opencode`, the only one with Opus there, refused its API key on 8 December as expired: a subagent on one of its models fails at its first call and runs nothing. The usage limit of the model (a window of five hours) stopped the review of B2 on 9 December at 11:07; the same reviewer session was resumed at 13:48, after the reset, with its scripts and outputs intact: resume, never start again.

**Waiting for the owner** (asked on 8 December, no answer yet; do nothing about them unasked):
- Three types whose private documentation pages list methods in another order than before the split, which a `mod` order cannot repair, because the parent keeps a block that came first: `Service` and `flow::query::Compiler` in `l2d-triager`, `LabelledAdapter` in `l2d-core`. Their public pages are as before. Options per type: accept, or move the parent's block into a child module (details in `split-400\followups.md`, section "Impl method order"). Recommendation given: accept.
- A release run of the eight ignored measurement tests of `l2d-store`'s `store_csic` (they run in another order since S4; by reading no figure depends on it), to confirm the figures the constants of `lib.rs` and `query.rs` cite. It needs the machine to itself.
- An optional pointer in `.kiro/specs/npu-log-decision/design.md:895` (`encode_into_store` is now in `fill/encode.rs`).
- An optional pointer in `.kiro/specs/npu-log-decision/tasks.md:320` (asked on 9 December): the plan line of task 1.22 names `propose_redactions` in `redact.rs`; since B1 it is defined in `redact/counting.rs` and re-exported by `redact.rs`. The implementer filed it as dated history; the review of B1 would correct it to `` (`redact/counting.rs`; re-exported by `redact.rs`) ``.
- `.kiro/specs/npu-log-decision/design.md:152-156`, a tree of `l2d-baseline/src/`, was stale before the split (it lacks `redact.rs` and `markscore.rs` and says "via faer/linfa"); since B1 and B2 it also lacks the seventeen children. It is a picture of the module as a whole, so no unit corrected it (asked on 9 December: refresh it once the crate's tests are split?).

**Files close to the limit** (the next edit needs a cut first): `l2d-store` `tests/store_csic/main.rs` 397 and `csic_searches.rs` 395; `l2d-decide` `src/triage/scoring.rs` 391 (a planned cut is in `followups.md`), `tests/triage/main.rs` 379; `l2d-baseline` `src/scorer.rs` 382 (its module documentation of 240 lines grows with a task; the smallest cut is named in `split-400\B2\followups.txt`), `src/scorer/fitting.rs` 358, `src/scorer/loading.rs` 352.

## 400-line split (handover 6 December, kept as the record)

**How we work from now on (owner, 30 November):**
- `main` is the single source of truth. There are no feature branches and no worktrees: work is committed on `main`.
- A branch that is still needed for some reason is merged into `main` and then deleted.
- Releases are tagged once enough work is finished. The first tag comes after the triager final validation returns GO; ask the owner for the version name then.
- The old branches `triager-3.4` and `split-400` were merged into `main` and deleted.

**Owner decisions of 5 December:**
- **Models.** Implementation subagents run on Sonnet, Opus high or Opus xhigh, chosen by the task's complexity. Reviews run on Opus high. Spec work, design work and conceptual assessments run on Fable.
- **Rust skills.** Rust is written, reviewed and ported with the beautiful-rust plugin skills. The rule is in AGENTS.md under "Rust code". A unit that only moves code records the skills' style findings as follow-ups.

**Owner decision of 30 November on tests.** Test functions that do not fit in 400 lines move into real child modules, never `include!`. Every test keeps its name, and its path may gain one module segment. An integration test becomes `tests/<name>/main.rs` with modules, so it stays one test binary.

**State on 6 December.** The triager split is finished: `main` holds task 3.4 (ea051de), the guard and the split units T1–T8b, and no `l2d-triager` file is left on the allow list. (The push rule of that day was replaced on 7 December: see the section above.)
- **Guard (39203a0).** `crates/l2d-core/tests/file_lines.rs` fails on any `.rs` file under `crates/` or `.py` file under `tools/` that is longer than 400 lines.
  - `file_lines_allow.txt` lists the files that were longer when the limit was set, with their length then (157 at the start).
  - A listed file may shrink but not grow. Its line is removed once it is split, and no line is ever added.
  - The rule is in AGENTS.md under "File size".
- **Done.** Each unit was split by an implementer, approved by a fresh reviewer, and committed:
  - T1 (4d50ec3): `service.rs`, `state`, `tables`, `membership`, `schema`.
  - T2 (cbbc0ae): `ops`, `refine`.
  - T3 (47c650a): `receipt`, `allocate`.
  - T4 (f6db794): `service/project`, `facets`, `inspect`.
  - T5 (28835b9): `service/recommend`, `scope`, `scope/index`, `scope/join`.
  - T6 (d04a7d0): `flow`, `flow/query` and its `eval`, `field`, `search` and tests. 15 tests gained a module segment.
  - T7 (d1f14b5): `bench`, `bench/draw`, `ui`, `ui/draw`, `mcp`, `input`.
  - T8a (344225e): the tests `bench`, `scope`, `scope_memory`, `service`, `service_reduce`, `service_tables` and `support/mod.rs`. 46 tests gained a module segment.
  - T8b (c5a8783): the tests `service_drill`, `service_drill_round2`, `service_drill_memory`, `service_memory`, `service_projection`, `service_receipts`, `service_receipt_memory`. 41 tests gained a module segment. The helper `run` of the two memory tests moved to a child module as `pub(super)`.
- **Tests after T8b.** 316 passed, 0 failed, 3 ignored; 319 tests in 30 binaries, as before the split. One full run failed on the known flaky `service_drill_round2` test `listed_selections_on_disk_hold_the_members_they_hold_in_memory`; its code is unchanged and the reruns passed.
- **Method.**
  - Code only moves. Paths are kept by re-exports, and visibility is widened at most to `pub(super)`.
  - The test inventory is the same before and after.
  - Item, order and attribute checks are run against HEAD.
  - A function too long for one file is cut into helpers, with a proof that re-inlining gives the original line for line. Extracting inner blocks is preferred; a tail-call phase split is a last resort, with at most 7 parameters.
  - An `impl` block too long for one file is split into several blocks; every method moves whole and in order.
  - A child that needs the reach an item had one level up names that module with `pub(in crate::...)`, never a wider one.
  - Scripts and logs are in `D:\BuildArtifacts\log2decision\split-400\T1..T8b\`; each unit's reviewer evidence is in its `review\` folder.
- **Build output.** The owner had the Cargo build output cleaned on the evening of 5 December, so the next build of this project starts from an empty target.

**Order agreed with the owner on 30 November:**
1. Finish the triager split: done on 5 December.
2. The T3 follow-up: done on 6 December (f6fdb03), reviewed as a refactor that preserves behaviour.
   - `save` and `reopen` in `service/receipt/` work on phase types: `Job`, `ReceiptReader`, `ReopenHeader`, `RowFeed`, `RetainedRows`, `ReopenedSet`, `SaveBlocks`, `JudgedSet`, `SaveCounts`. No function there takes more than 7 parameters, and the four `too_many_arguments` allows are gone.
   - Evidence: seven receipts byte identical, 25 reopen, inspect and save results identical, 1096 malformed receipts refused identically, admitted peaks of `service_receipt_memory` unchanged. The first server's heap peak in that test varies by about 1 MiB with host load, at the old code too.
   - Scripts and logs: `D:\BuildArtifacts\log2decision\receipt-phases\` (`design.md` first; `receipt_bytes.py` needs the absolute scratch path, because the path is in every header).
3. The review follow-ups: done on 6 December (980a4c3), style, docs and visibility only. Evidence in `D:\BuildArtifacts\log2decision\followups\`.
4. Task 3.5: done on 6 December, reviewed and ticked. Esc in a search or budget input leaves the input first and a second Esc cancels the job (this replaces "Esc cancels a running job" in the 3.2 record below for those two inputs). A values page that ends after the analyst moved on is kept for its view, one per view, and Enter on the field shows it without a call. Evidence dated 6 December in `D:\BuildArtifacts\log2decision\task-3.5\` (older files there belong to an unrelated earlier task). The PTY and SSH driver was not rerun; its Esc cases do not touch the changed path. Tests: 322 (319 passed, 3 ignored).
5. Receipt defects: done on 6 December (a54a214, pushed), reviewed. A re-saved final work set reopens (on reopen the allocation spec is renamed to the reopened sets); a header that is no JSON object and four more damaged shapes are refused instead of panicking the worker. 336 tests: 333 passed, 3 ignored. Evidence: `D:\BuildArtifacts\log2decision\receipt-defects\`.
6. Replay of receipts saved from reopened sets, the structural spec rename and four small review items: done on 7 December, reviewed. The work stopped on 6 December was complete; the review found one more case, fixed before the commit: operand names of an allocation must be strings, usable as the keys of a request's `sets` and distinct, or the receipt is refused as damaged.
   - A reopened view or final work set states its producer with the sets of the session that reopened it, by their places among its saved inputs, so a receipt saved from reopened sets replays (checked over three rounds). The allocation request is read as a save writes it and stated again from the parsed form; no string is taken for a set by its text. A description that does not read gives a recipe with `replayable: false` and a reason.
   - No format change. Of the evidence receipts only `private-final`, `final-resaved` and `judged-resaved` change bytes. 347 tests: 344 passed, 3 ignored. Crafted receipts: 666 cases, none ends abnormally. Memory peaks as recorded.
   - Evidence: `D:\BuildArtifacts\log2decision\receipt-replay\` (`exit-codes.txt`, the block of 7 December after the fix), review in `review2\review.md`.
7. Owner decisions of 7 December, before the tag: all done on 7 December.
   - The flaky `service_drill_round2` test (`bounds::listed_selections_on_disk_hold_the_members_they_hold_in_memory`) was a defect of the test (09ac436): its two runs had archives at two paths, a policy report derives its IDs from the path, so the runs were given different policies. It failed in about one run of nine. Report: `D:\BuildArtifacts\log2decision\flaky-round2\report.md`.
   - A reopened allocation is read by the rules of a request (review finding F2), reviewed: the rules moved from `parse_budget` to `service/allocate/rules.rs` (`read_budget`), which a request and a reopen share; a crafted receipt that breaks one, or whose score key names a set that keeps no scores, is refused as damaged. A request reads as before (48 requests, the same answers from the old and the new binary). The style items of the review are in. Receipts written are byte-identical; crafted receipts: 666 cases, none ends abnormally; memory peaks as recorded. 348 tests: 345 passed, 3 ignored. Evidence: `D:\BuildArtifacts\log2decision\f2-budget-rules\` (review in `review\review.md`).
   - A reply the workbench cannot read as JSON is a failed call that says why on the status line, not an empty result (unit test only: the service never returns such a reply).
   - A set's `revision` identifies its membership only, by design (`service/ops/seal.rs`); `interface.md` and the triager skill now say so and name the handle or the producer's `content_sha256` as what tells a changed recommendation.
8. Steering: done on 7 December (b56d7e3). `.kiro/steering/product.md`, `tech.md` and `structure.md` were written from the README, the workspace manifest, `AGENTS.md` and the crate layout, and committed on the owner's word.
9. `/kiro-validate-impl triager`, first run on 7 December at 4cfc78b: NO-GO for two small mismatches between tasks, with every test passing. Report: `D:\BuildArtifacts\log2decision\validate-triager\report.md`. Owner decisions of 7 December on it, all carried out and reviewed (review in `D:\BuildArtifacts\log2decision\validate-remediation\review\review.md`):
   - One mapping from a failed service reply to the CLI error (`service::reply_error`): `l2d tui --receipt` and `l2d mcp --replay` exit alike. The service imports nothing from its adapters or the first workbench (`MAX_REQUEST_BYTES` in `service/wire.rs`, the shared field parsers in `field_text.rs`). The disclosure allowance is spent in `Shared` only. 349 tests: 346 passed, 3 ignored.
   - Both workbenches are kept in v0.1.0 and the design says which requirements each meets. The partly met requirements 1.1, 2.4 and 4.4 are accepted limits of v0.1.0, stated in `interface.md` ("Limits of this revision"), with tasks 4.1 to 4.4 for after the tag.
   - The scale harness and the SSH/PTY driver were rerun on 0a54a09 (`validate-triager\harness\`). `facets.py`, one server under 512 MiB and two servers streamed: every counter equals 27 November. `service.py`, local, over SSH, and over SSH at full scale with cancellation: the same receipts as on 27 November. Timings were slower while another project built on the machine; system-related. The core leg of `tools/triager-scale/run.py` is out of date since task 3.1 (it expects `histogram` and `fields` to be refused) and stops there, also with the binary of 27 November; bringing it up to date is a follow-up.
   - Second run at 0a54a09: GO (`validate-triager\report-2.md`). **The tag `v0.1.0` is on 0a54a09 and pushed (7 December).**
10. The other crates, one at a time, after the tag (owner decisions of 7 December: this order; each commit is pushed once it is reviewed and its gates pass; `tools/triager-scale/run.py` is brought up to task 3.1 when the pass reaches `tools/`).
    - **`l2d-core`: done on 8 December.** 23 files left the allow list in six units, each split by an implementer, checked by a fresh reviewer and committed: C1 (c413160) `input`, `adapters/labelled`, `memory`, `resource`, `parts`; C2 (07f0f6d) `marks`, `mark_ids`, `selections`; C3 (59f33bf) `patterns`, `patterns/refinement`; C4 (c304fe5) `zip_input`, `zip_input/parallel`, `zip_directory`, `zip_spill`; C5 (95965b4) the tests `input_adapters`, `csic2010`, `memory_batches`, `result_parts`; C6 (69435e6) the tests `marks`, `marks_memory`, `zip_input`, `zip_memory`, `zip_parallel`. The crate's tests were 217 passed and 7 ignored before and after every unit (224 tests in 26 binaries); 154 tests gained one module segment in C5 and C6. Scripts, logs and reviews: `D:\BuildArtifacts\log2decision\split-400\C1..C6\`.
    - **`l2d-store`: done on 8 December.** 10 files left the allow list in four units, each split by an implementer, checked by a fresh reviewer and committed: S1 (c48d0f4) `lib`, `query`, `marks`, `vector`; S2 (da3521e) the tests `marks`, `marks_memory`, `release`; S3 (ac7c117) the tests `search`, `store`; S4 (a17467b) the test `store_csic`. The crate's tests were 101 passed and 8 ignored before and after every unit (109 tests in 8 binaries); 105 tests gained one module segment in S2 to S4. Scripts, logs and reviews: `D:\BuildArtifacts\log2decision\split-400\S1..S4\`.
      - The eight ignored measurement tests of `store_csic` were not run after the split. Under `--test-threads=1` five of them run at another place in the order than before; by reading, no printed figure depends on the order (commit message of a17467b). A release run on request would confirm the figures the constants of `lib.rs` and `query.rs` cite.
      - `tests/store_csic/main.rs` (397 lines) and `csic_searches.rs` (395, one measurement test of 387 lines) are close to the limit: the next edit to either needs a cut first.
    - **`l2d-decide`: done on 8 December.** 15 files left the allow list in five units, each split by an implementer, checked by a fresh reviewer and committed: D1 (f7f1afa) `conformal`, `close_enough`, `exploration`; D2 (ab8d2dc) `fill`, `policy`, `triage` (no source file of the crate stayed on the allow list); D3 (33ac439) the tests `conformal`, `conformal_csic`, `conformal_fixture`, `close_enough`; D4 (c7c433b) the tests `policy`, `triage`, `triage_memory`; D5 (255f76e) the tests `encode_store`, `npu_encode_store`. The crate's tests were 154 passed and 8 ignored before and after every unit (162 tests in 18 binaries); 113 tests gained one module segment in D3 to D5 (58, 37 and 18).
      - D5: `encode_store` (1250 lines) is `main.rs` (353) with six children for its four test sections (`store_origins`, `memory`, `stored_rows`, `plan_and_record`, `rollback`, `one_transaction`); the section on rows that cannot be stored, failures and the record (450 lines) has three of them: `stored_rows` with its banner, and `plan_and_record` and `rollback` with a doc that names it. `npu_encode_store` (416) is `main.rs` (142), which keeps `#![cfg(windows)]` and the helpers, and `on_the_npu.rs` (282) with the one ignored hardware test. Nothing is widened. The type check `the_session_on_the_npu_is_the_tools_encoder` stands under the banner of the transaction section as at HEAD: a flaw of the moved code, recorded in `D5\followups.txt`. The two ignored tests (`one_transaction::one_transaction_measured`, `on_the_npu::the_fixture_is_encoded_on_the_npu_and_stored`) were not run after the split; each is the only ignored test of its binary, so no printed figure depends on an order. D5 was implemented and reviewed on GLM-5.4 high. Scripts, logs and reviews of the five units: `D:\BuildArtifacts\log2decision\split-400\D1..D5\`.
    - **`l2d-baseline`: in progress** (B1 and B2 done on 8 and 9 December; the tests B3 to B5 are next; see the section at the top).
      - B1 (3509c4c): `redact.rs` (1292) is 364 lines with `candidates`, `counting`, `read`, `rules`; `markscore.rs` (944) is 284 with `collector`, `fit`, `origin`; `logreg.rs` (767) is 328 with `design`, `solver`. Ten private items are `pub(super)`, no field; no `impl` is cut; four `#[cfg(doc)]` imports keep links resolving that the imports of the moved code served before. The one rustdoc warning of the private build (an unresolved link to `copy_share` in a doc comment of `LogSink::beside`, dangling since 747c3a5) moved with its code to `markscore/collector.rs:163` and is recorded.
      - B2 (bab1ea6): `scorer.rs` (2147) is 382 lines with `directory`, `fitting`, `loading`, `provenance`, `revision`, `saving`, `scoring`, `settings`. `impl BaselineScorer` (35 methods) is five blocks in five children, declared in their order through three groups of `mod` lines. 51 private items are `pub(super)`, 17 of them fields: the deviation in the rules below. The gate step that compares the public pages exits 1 by design there (the `BaselineScorer` page gains four `impl` headers); the next step proves that this is the only difference.
    - **Checked on 8 December** (ca3cf52): the order of the methods of split `impl` blocks in the triager units T1–T7 and C1. Three public pages were repaired by `mod` order; three private pages wait for the owner (see the top).
    - **Rules the reviews of these units added to the method above:**
      - The children that hold the blocks of a split `impl` are declared in the order the blocks had. rustdoc lists inherent methods in the order of the `mod` declarations, and rustfmt sorts a group of `mod` lines; so either the child names sort in block order, or the `mod` lines stand in groups divided by a blank line, with a comment that says why. A module's own `impl` blocks are listed after those of its child modules, so a parent cannot keep a block that came before a child's.
      - Intra-doc links of moved comments must resolve on every target. Where a moved comment links a name its new file does not use, the file imports it under `#[cfg(doc)]` with the comment `// Named by intra-doc links only.` Links and imports of code that is configured out on Windows are checked by reading, because only Windows is built here.
      - A widening that makes rustfmt wrap a signature anew is avoided by placing the item elsewhere, for example in the parent, whose private items its children reach. It is accepted only where no placement keeps both the line and the order of the methods (C4, `ZipInput::require_held`).
      - A test module that moves whole into its own file loses four spaces of indent, and rustfmt may then lay a statement out anew. That is allowed when the tokens are the same and formatting the moved lines at the old indent gives the old lines.
      - A test binary that measures the heap of the process keeps its one counting allocator and its one lock in `main.rs`. libtest starts tests in the order of their full paths, and the first test to read carries about 1.2 MiB of one-time allocations in its heap figures; so the module names keep the test that started first before the split first, and a comment says so (C6, `marks_memory`, `zip_memory`).
      - A test that something starts by its path (`--exact` and the name, in another test, a script or a document) keeps that path: it stays in `main.rs`, with a comment that says why (S2, the two `*_child` tests of `marks`). Before a test file is split, the workspace is searched for every place that names one of its tests, its binary or the file. A current pointer to the old file is corrected to the new one, also in a doc comment under `src/`; a dated record of what was run stays as it is.
      - A section banner never stands above a test that came from another section. Tests that leave their section go to a module without that banner whose doc names the section (S3).
      - A comment on a module name or an order claims only what the evidence of the unit shows (S2, S4).
      - Helpers that several test modules use and `main.rs` has no room for go to one helper module, widened to `pub(super)` and imported into `main.rs` (S4, `shared`).
      - A type whose `impl` is cut has all its blocks in child modules; the struct may stay in the parent, where children reach its private fields (D1, D2).
      - A test may stay in `main.rs` when that is forced or keeps a measured start order, with a comment that gives the real reason (D3, `conformal_csic`, `close_enough`).
      - A flaw in moved code moves as it is and is recorded in a comment and in the unit's follow-up file, never repaired in the move (D4, the joined banner of `triage_memory`; D5, a type check that runs by default under a banner that says "on request").
      - Style findings of a unit are recorded in `D:\BuildArtifacts\log2decision\split-400\followups.md` and not applied in it.
      - An inner attribute of a test crate, such as `#![cfg(windows)]`, stays in `main.rs`, the root of the binary: in a child it would configure out that child alone (D5, `npu_encode_store`).
      - A helper that no child names, but that is reached through another helper, is said to be reached, not used: a sentence at the `mod` lines is checked against the list of which children reach each helper (D5, `Formula` and `Expected` of `encode_store`).
      - A struct whose private fields several new files read stays in the parent while the parent has room within 400 lines. Only when no placement keeps it there may it go to a child with its fields widened to `pub(super)`; the report then names it a deviation and lists the alternatives, each with the parent's line count and the number of its widenings (B2: four structs with 17 fields; the parent could have taken one of them, for 43 widenings instead of 51; the review accepted the placement and asked for the record, which is in `followups.md`; the owner is told).
      - The page comparison of a source unit's gates fails when a page is gone, not only when one differs; a step that exits non-zero by design is followed by a step that proves that the difference is the accepted one and that no page is gone (B2, finding 2 of its review: three lines in `pagediff.py`).
      - A run that the usage limit of the model stops is resumed on its session, not started again: its scripts and outputs stay in its folder and its findings carry over (B2, 9 December).

**Open follow-ups** (the list is `D:\BuildArtifacts\log2decision\split-400\followups.md`), all after the tag: receipts saved from reopened sets before 7 December stay unreplayable (they could be mapped through `retained_from.handle`); a rule refused on reopen does not say which rule; and style items that were left out because they are larger or touch drop points.

**Build output.** Never build another copy of the sources (for example a `git archive` export) into the project's target directory: Cargo gives it the same artifact names and overwrites the workspace's.

**Owner decisions of 30 November on task 3.4** (recorded in its tasks.md record and in interface.md):
- The names `cost.moved_to_disk {tables, bytes, refused_attempt}`, `activity.tables_moved_to_disk` and `activity.bytes_moved_to_disk` are confirmed as built.
- A refused attempt stays counted in the server's counters and is disclosed by the job. The scale harness allows at most one such extra scan.
- Push `main` (done with this handover).

## Triager task 3.4, 27 November

Committed tables now move to disk when memory runs short.
- **What happens.** When a job is refused for memory, the service moves every committed set, score and projection table still in memory to the work directory, then runs the job once more. Handle, revision, membership and order stay the same. Reads that were running during the move read what they read before.
- **The 3.1 case passes.** Three projected snapshots in one 512 MB server now complete the re-scan: 8 tables (197 MB) moved, and the counted peak stayed under the limit. The warm legs afterwards show no source read, scoring or model call.
- **What the job reports.** The retried job states `cost.moved_to_disk`: the tables and bytes moved, and every work counter its refused attempt used. A disk without room moves nothing and states both figures. The code is `crates/l2d-triager/src/service/relocate.rs` and `service/tables.rs`.
- **Review.** Round 1 was rejected: the refused attempt reported only 3 of its 9 work counters. Round 2 was rejected too: a rule skipped the move by reading the shortfall from the refusal text, which fallback paths make unreliable. The skip was dropped, and round 3 was approved by a fresh reviewer.
- **Records.** [Task 3.4 record](specs/triager/tasks.md) · evidence in `D:\BuildArtifacts\log2decision\triager-3.4\`

Waiting for the owner:
- Confirm the names `cost.moved_to_disk {tables, bytes, refused_attempt}`, `activity.tables_moved_to_disk` and `activity.bytes_moved_to_disk`.
- A refused attempt's archive scan stays counted in the server's counters. The scale harness allows at most one such extra scan, and only when the job reports it.

Owner decision of 27 November: every source and test file in the workspace is split to at most 400 lines, across all crates and the tracked `tools/` Python. It runs before task 3.5:
- moves only, with no change of behaviour;
- one crate at a time, triager first;
- each crate reviewed on its own;
- a workspace check then fails any file over 400 lines.

## Triager task 3.2, 27 November

`l2d tui` now also runs over the triager service:
- **Start.** `l2d tui --requests FILE` (a recipe of MCP tool calls) or `--receipt R` takes the host options of `l2d mcp` and makes the same tool calls on a service in its own process. Its views, allocation and receipts are an MCP client's. On every host the receipt saved by keys was the MCP receipt itself, with the same content address. The code is `crates/l2d-triager/src/bench.rs` and `bench/draw.rs`.
- **Keys.** `1`–`4` and `i` `o` `u` choose regions; `/` searches; Tab and Enter drill regions and fields; `t` drills time; Enter shows evidence and `x` an excerpt; `f` allocates and `s` saves. Esc cancels a running job, and `r` loads again what was cancelled. A view that ends after the analyst moved on is kept and announced, never switched to. `[ ] - +` and the mouse resize the panes; `w` reads the work counters. `--trace` records layout, drawing and call times apart, with the service's own time of each job. `--demo` and `--report` refuse the service options by name.
- **SSH.** The SSH analysis host is a Debian container (`tools/triager-e2e/ssh/`, `docker compose`). The driver is `tools/triager-e2e/service.py`. It passed locally (ConPTY) and over SSH, on the small fixture and on the 4.4 M-record timestamped fixture of 3.1, with a cancelled search at full scale. The demo and report drivers passed too.
- **Audit key.** Requirement 5.4 is settled on the policy's 64-bit key: the demo's audit slot is now R06, and native receipts are version 2.
- **Reopened receipts** read excerpts from the source registered under the receipt's name; the archive's SHA-256 is checked first.
- **Linux.** `l2d-core` had no Linux free-disk-space reading, so the service could not open a snapshot there. It now uses `statvfs` (a cross-spec fix, recorded in the 3.2 record).

Workspace: 1,155 passed, 0 failed, 58 ignored. Clippy (warnings denied, and on Linux for `l2d-core`, `l2d-triager` and `l2d-cli`) and fmt are clean. Review round 1 was rejected (stuck panes after a cancel, silently ignored options, untested time drill, polling-dominated job times, no RED evidence), and so was round 2 (a job ending after the analyst moved on took over the view and typed input; `--inline-wait-ms` ignored; stored drill costs counted as service time). Both were fixed; the acceptance runs were repeated in `round3\`, and round 3 was approved by a fresh reviewer. [Task 3.2 record with measurements and deviations](specs/triager/tasks.md) · evidence in `D:\BuildArtifacts\log2decision\triager-3.2\`

What to know before building on it:
- **Recipe bindings:** a recipe's bound handles are read by prefix (`snap-`, `set-`, `view-`, `final-`). Name the sets a, b and c for the quick keys and the allocation.
- **Cross-platform receipts:** the Linux fit of the same `labelled.csv` gives another scorer revision than Windows, so receipts differ across platforms.
- **SSH host:** the container keeps its build, keys and data in Docker volumes. Its test key and `ssh -F` config are in `D:\BuildArtifacts\log2decision\triager-3.2\ssh\`; it was left running.

Owner decisions of 27 November:
- Push `main` (done after this handover was committed).
- Stop the SSH container and keep its volumes (done). `docker compose -f tools/triager-e2e/ssh/compose.yaml start`, with `TRIAGER_SSH_CLIENT` and `TRIAGER_SSH_DATA` set, brings it back with its build, keys and fixtures.
- Both review suggestions become task 3.5: Esc leaves an input before it cancels a job, and a late values page is kept.
- The Linux scorer revision differing from Windows is recorded only; receipts are compared per host.

Next, only when the owner asks: task 3.4 (re-placing committed tables) or 3.5. Task 3.3 stays deferred. The flaky `service_drill_round2::listed_selections_on_disk…` passed in this task's workspace run.

## Triager task 3.1, 26 November

`l2d mcp` now serves occurrence-aware field and time views:
- **Projections.** Fields and a timestamp are declared at `triager_open {source, projections}` or added later with an explicit re-scan, `triager_open {snapshot, projections}`. One admitted pass sees every occurrence before identical texts collapse, through `ZipBatches::observe` in `l2d-core`, and writes a sorted occurrence table to memory or disk. The code is in `service/project.rs` and `service/facets.rs`.
- **Views and drills.** `triager_inspect` serves `fields` and `histogram`. `triager_refine` serves `field` and `time` drills as child views on the same snapshot, and a record's evidence lists every occurrence with `in_view`. None of these reads the source, scores or calls a model.
- **Missing declarations.** A field or timestamp that no projection declares returns `projection_missing` with the scan estimate and the exact `rescan` request, and runs nothing. A declared timestamp with no valid value returns `time_unavailable` and offers occurrences by archive entry instead, labelled "not time".

Round 1 of the independent review was rejected: the scale leg declared no timestamp, and an undeclared timestamp answered `time_unavailable`. Round 2 was approved by a fresh reviewer. The task is merged to `main` without pushing (`2843396`, merge `efa42b0`). Workspace: 1,142 passed, 0 failed, 58 ignored; Clippy and fmt are clean.

Scale evidence, release binary `70A9834F…9A19`:
- **Legs:** streamed 512 MB, spill 256 MB with tables and dedup on disk, and tight 192 MB all match an independent oracle.
- **Fixtures:** the 1.3 fixture covers fields and the re-scan; a new timestamped variant (`generate.py --timestamps`) covers time. The default generator output is unchanged.
- **Warm sequence:** 69 interactions per leg, with work counters unchanged. View p95 was 253–265 ms, a fresh drill 141–179 ms, and a replay under 1 ms.

[Task 3.1 record with deviations, test gaps and the confirmed names](specs/triager/tasks.md) · evidence in `D:\BuildArtifacts\log2decision\triager-3.1\scale2\` (round 1 in `scale\`)

What to know before building on it:
- **Text timestamps:** a timestamp read from a record's text is the same for every repeat of that text. Only an occurrence source, the entry path with `time.from: entry`, puts one original in several time buckets.
- **Child-view counts:** a field or time child view counts whole originals and reports `matching_occurrences` apart. There is no occurrence-level set algebra.
- **Timestamp format:** UTC only. A timestamp needs `Z` or an offset, or `format: date`.
- **Field values:** a field keeps its first `max_values` values (default 10,000). The rest are counted as overflow and flagged with `exact: false` and `ranking_exact: false`.
- **Snapshots per server:** three projected snapshots in one 512 MB server refuse a re-scan with figures, because tables stay where they were placed. The scale legs therefore use two servers.
- **Open result:** the `projections` capability block is left out of the open result. The 2.1 test `service_drill_memory` has an 89-byte margin at 16 MiB because the job-table copy is not counted as `unowned`. Fix that accounting first.

Cleanup done on 26 November:
- The merged branches `triager-1.1` to `triager-3.1` were deleted.
- Eight `codex/*` branches were deleted together with their worktrees. All were merged and unchanged since 18 November.
- The shared target's dev profile was cleaned: 26.3 GiB removed, the target is now 2.0 GiB, and D: has 142 GiB free. The release binary `70A9834F…` is kept.
- On the owner's decision, `codex/task-2.22` and its worktree were removed too, together with its uncommitted draft of 18 November (`docs/qualification/end-to-end-triage-status.md`, superseded by the 2.22 result). No task branches or worktrees remain; only `main`.

Owner decisions of 26 November:
- The names added in 3.1 are confirmed as built: `projections`, the `fields` and `histogram` views, the `field` and `time` refines, `projection_missing`, `time_unavailable`, and the fault codes and result fields listed in the tasks.md record.
- Push `main` (done after this handover was committed).
- Drop the 2.22 draft without a copy (done).
- New task 3.4: move a committed set table to disk when memory runs short, so the three-snapshot case of 3.1 completes in one 512 MB server.
- Plain-file and store sources get no task for now; they stay refused by name as an accepted limit of this milestone.

Next, only when the owner asks:
- task 3.2: the TUI over the service, the SSH PTY acceptance, excerpts after reopen by checking the source hash again, and the MCP and terminal audit keys, which still differ (64-bit and 32-bit FNV-1a);
- task 3.4: re-placing committed tables (depends on 1.3 and 3.1).

Task 3.3, the model judge, stays deferred.

No decisions are waiting for the owner.

Things that will bite:
- The test `service_drill_round2::listed_selections_on_disk…` fails about one run in three, because its Venn allocation follows IDs derived from the tempdir path. It failed once in the 3.1 implementer's round-2 run.
- The first build after the clean is a full dev rebuild.
- An AIT or fixture leg takes about 10 to 15 minutes; timings are system-related.

## Triager service, tasks 1.1–2.2, 25 November

The service milestone named under "Triager workflow, 18 November" is done. `l2d mcp` is a local stdio MCP server with no network crates, and `--requests FILE` runs the same calls as a recipe. It does the following:
- binds score, filter, membership and recommendation sets to one scoped source;
- reduces them as three-valued A/B/C sets;
- drills into patterns, neighbours and a third set;
- saves and reopens hunts as content-addressed receipts;
- allocates a review budget into named reserve and audit pools, using the `l2d_decide::policy` rules.

Tools: `triager_open`, `triager_select`, `triager_compose`, `triager_inspect`, `triager_job`, `triager_refine`, `triager_save`. Membership files are JSON lines, one `{"id","state"}` object per line, and TSV is refused. A reopened receipt reads no source and runs no inference; it refuses excerpts with `source_not_retained` until task 3.2 checks the source hash again. The project skill `triager` (`.claude/skills/triager/SKILL.md`) walks an agent through the recipe.

All four tasks were reviewed and approved, then merged to `main` without pushing (2.2: `eefaaf1`, merge `db55163`). The last workspace run had 1,124 passed, 0 failed and 58 ignored. Scale evidence:
- **Fixture:** the 4.4 M-record fixture (seed 20261125) matches an independent oracle for reduction, allocation and reopen in the streamed, spill and tight legs.
- **Cold run:** a cold run on the public archive `russellmitchell.zip` held 512 MB. It filled general 18/18, unfamiliar 4/4 and audit 2/2, and both audit slots fell outside the candidate.
- **Third set (C):** C needs its own server at 1,536 MB, because the 2.1 pattern catalogue deduplicates in memory and is refused at 512 MB on the full archive.
- **Warm reopen:** 17 ms, with all work counters at 0.

[Triager tasks with records, deviations and test gaps](specs/triager/tasks.md) · evidence in `D:\BuildArtifacts\log2decision\triager-1.3\`, `triager-2.1\` and `triager-2.2\`

Owner decisions of 25 November:
- Keep `l2d mcp`, its host options and the request limits: 64 KiB and 1,024 JSON values per line; 64 entry patterns and 1,024 bytes.
- Membership files become JSON lines (done in 2.2).
- The model judge for `recommend` moves to the new task 3.3, with its open questions. Do not start it until a comparison shows value. A selected external provider is acceptable, but only with small data and bounded cost, both stated before any run. Do not call a model or start Ollama for triage until then.

Next steps, open decisions and known problems from this section are carried into "Triager task 3.1, 26 November" above.

## Task 2.25, 23 November

Score order with reserved slots for unsupported records was not shown to help on the last fresh fold-zero panel, and the planned arm could have gained at most three positives. An encoder-free control was not distinguishable from it. Unsupported and off-endpoint records are nearly the same set, so whether the vectors add to ranking stays undecided on this fold. The policy was never ahead of score alone on either panel. Both first report drafts of 2.24 and 2.25 overstated their findings and were rejected in review: state what a test could have shown before reading its result. Fold zero is used up for low-share panels (180 fresh good records left); more ranking evidence needs data where endpoint and outcome are not tied, such as a second dataset or the protected cohort of 2.22. Automation stays parked. [Report](../docs/2026-11-23-score-with-unsupported-reserve.md) · evidence in `D:\BuildArtifacts\log2decision\task-2.25\`

## Task 2.24, 23 November

The policy does not beat score alone on a 10 % positive panel of 1,000 fresh held fold-zero records, at any of five budgets, and ties at equal effort. It sent 53 of 100 positives to low priority. Unsupported records were 22 of 27 positive, but 18 of the 20 records off the dominant endpoint are unsupported and 17 of those 20 are positive, so the panel cannot separate the vector evidence from the endpoint. The first report draft overstated this and was rejected in review; read the published report, not earlier summaries. Automation stays parked. Task 2.25 is drafted and awaits owner approval: score order with reserved unsupported slots against an encoder-free control on the last fresh panel of this fold. [Report](../docs/2026-11-23-triage-low-share-comparison.md) · evidence in `D:\BuildArtifacts\log2decision\task-2.24\`

## Task 2.23, 23 November

Unsupported records can now have their own review slots. A policy JSON that states `unsupported_slots` selects a second allocation rule; `unknown_slots` then serves disagreements alone. Policies without the field behave and serialize as before, and earlier reports reload unchanged. One test enumerates all 96 routing cases. Reviewed and approved; workspace 1,001 passed, 0 failed, 56 ignored. On the old 96-record panel the yield stays at 11 with the new reservation, as expected where score alone already reached the ceiling. Task 2.24 is next: a 10 % positive panel of fresh held fold-zero records with a sweep of budgets. One endpoint supplies nearly all held good records, so it will dominate that panel. The reusable Cargo target is near its 30 GiB admission limit. [Contract](../docs/qualification/venn-policy-contract.md) · evidence in `D:\BuildArtifacts\log2decision\task-2.23\`
## Triage concept and owner decisions, 18 November

The [triage concept](../docs/2026-11-18-triage-concept-decision-procedures.md) orders the pipeline, separates the three meanings of Venn and parks agents, remote sources, the SPL translator and a host memory ledger with their preconditions. Owner decisions of 18 November, all exploratory: unsupported records get their own review slots in a new policy revision; the next comparison uses a low positive share and a sweep of review budgets; the memory gaps stay parked. Neither change has a task yet. Propose tasks in the parent spec before starting.

A one-off analysis of the frozen 96-record panel found the score's top 35 are 35 of 35 positive, like the policy's 35 non-low-priority records. The first negative is at score rank 42. In ranks 42 to 96 (55 records, 28 positive), the 7 unsupported records were all positive and the 48 low-priority ones 21 positive. The next panel must test whether unsupported records are positive at a higher rate than their score rank predicts.

## Triager workflow, 18 November

Press `r` on a result or its evidence to browse the current view's originals. Long records page through the full retained text. Esc restores the result selection or evidence scroll position. Browsing a final work set follows its allocation order and preserves the receipt.

The first native Rust workbench opens with `l2d tui --demo --session hunt.json` or `l2d tui --report policy-report.json`. Taffy lays out the panes, Ratatui draws them and Crossterm handles terminal input. The reference walkthrough, actual parent CLI producer and native PTY share acceptance cases. A candidate can be handed off before allocation. [Cross-spec cases and replay](../docs/qualification/triager-e2e.md) · [Analyst flow](specs/triager/analyst-flow.md) · [Interactive design](specs/triager/prototype/index.html)

The final native binary passed the synthetic and 96-original policy PTY cases on Windows. Independent review verified immutable finals, guarded receipt updates, exact console-mode restoration and diagnostic score labels. In the workspace run, 960 of 962 tests passed on the first attempt and 56 were skipped. Two test fixtures reused a stale SQLite path after Windows recycled a process ID. Both suites now use isolated temporary directories, and all 23 enabled tests in them passed on rerun. The full run and recheck are recorded in `D:\BuildArtifacts\log2decision\triager-e2e\workspace-final.log` and `fixture-recheck.log`.

The next service milestone binds archive score and filter memberships to one source, drives the reduction over MCP stdio and compares the resulting counts with the terminal. The native client currently works from bounded retained evidence. The large-data targets, SSH deployment test and cross-client receipts remain open. Parent 2.22 owns qualification on future cases. The frozen executable for the earlier 96-record comparison was preserved in its run directory as `l2d-9215ee72.exe`; the replay script verifies its original SHA-256. [Worked recipe](specs/triager/recipe.md) · [Performance contract](specs/triager/performance.md) · [Triager tasks](specs/triager/tasks.md)

## Foreground comparison, 18 November

Task 2.22 now has a frozen three-way comparison on the same 96 held CSIC development records. At 12 reviews per workflow, score alone recovered 12 of 69 benchmark positives, Venn recovered 11 and automatic patterns recovered 8. None of the 16 learned templates matched a held record. The Venn allocation recovered three positives missed by score alone and omitted four positives found by score alone. All 17 unsupported cases were positive and deferred. Independent review reproduced the decisions, counts and endpoint breakdown. [Report and frozen evidence](../docs/2026-11-18-triage-workflow-comparison.md)

Final qualification still needs independent analyst outcomes, operational review and missed-case targets, reserved allocations and a protected final cohort. One endpoint supplied 84 of the 96 development records. Task 2.22 stays open and 2.21 awaits it.

## Overnight run, 17–18 November

The overnight run integrated tasks 2.20, 2.9 and 3.1–3.6. The final code merge was `7af9416`. The reviewed workspace passed 944 tests with zero failures and 56 ignored. The final CLI passed all 30 real-NPU workflow checks on this workstation. The spec has 53 checked tasks and 10 open. [Commits, evidence and worktrees](overnight/2026-11-18-report.md)

In the earlier five-fold development replay, score alone recovered 500 of 15,964 CSIC positives at 100 reviews per fold. Comparable pattern and policy selections for that full five-fold run remain unavailable. Its audit is in `D:\BuildArtifacts\log2decision\worktrees\task-2.22`. [Overnight evidence and replay command](overnight/2026-11-18-report.md#worktrees-and-replay)

## Current roadmap update — 2026-11-17

Latest owner decision (2026-11-17): exploratory comparison first for the next
score-transfer gate; no deployment qualification claim. Keep the final qualification
holdout untouched. Operational review capacity, missed-case targets and final
reserved/audit allocations remain unset; report exploratory evidence on development
partitions without inventing pass/fail thresholds. Do not ask this choice again.

The owner accepted the recommended pattern-discovery/Venn workflow and requested
integration into Kiro. Requirements 17–20, design and the active roadmap in
tasks.md now contain it; amendment-2026-11-17-pattern-discovery-and-triage.md
records the rationale. Scope: lexical patterns first, NPU vector expansion next,
independently qualified reusable score, then investigate/review/low-priority
queues with reserved review for unknown/conflicting cases and explicit feedback.
Assumed background remains available for exploration; qualification requires
reviewed good/bad evaluation examples. Venn means Vector Decision Models.

Task 1.23 wrap-up completed on 2026-11-17 as merge `883ce5e`. Fresh independent
review found and then approved fixes for redaction expansion before a budget check
and held-out reporting copies before refusal. Verification: 788 passed, 0 failed,
49 ignored; fmt, Clippy and CLI help passed. Logs are in
`D:\BuildArtifacts\log2decision\fix-1.23-memory\`. Both old task worktrees were
verified clean/merged and removed. Task 1.25 is complete (reviewed commit `cd103f6`):
file/archive phrase and regex marking, matching text/positions, whole JSON and
optional saved MarkSets. Independent review approved; 9 task tests and 797
workspace tests passed (0 failed, 49 ignored); fmt, Clippy and actual CLI smoke
passed. Logs: `D:\BuildArtifacts\log2decision\task-1.25\`.

Task 1.24 is complete (reviewed commit `84bb15a`): host/NPU admission with
wait/refuse policy, final resource accounting, bounded store-ID spilling, reader
fault/cancellation coverage and a real concurrent store-writer test. Independent
review caught two reporting defects; re-review approved their fixes. Verification:
820 passed, 0 failed, 50 ignored; fmt, Clippy, three Python regressions and actual
CLI/AIT smoke passed. Evidence: `D:\BuildArtifacts\log2decision\task-1.24\`.
The two-round AIT comparison retains 64 pieces: 128 is faster with two readers
forced but slower with defaults, which admit only one reader at 512 MiB. All
eight runs preserved 22,880,272 records and 5,642,082 distinct texts. A batch
boundary accounting fix also preserves the results and keeps the counted peak
within the limit. Native NPU memory remains explicitly unaccounted in the Rust
throughput reservations; outside-tool NPU utilization is unknown. These are not
claims that all of Requirements 15.2/15.12 are closed.

Keep work scoped to this project: do not monitor, inspect or wait for unrelated
processes. Serialize this project's own heavy jobs.

Task 1.26 is complete (reviewed commit `65a00fb`): unlabelled SelectionSets,
literal/whole-record glob/regex and explicit store FTS5 trigram modes, source-bound
review previews and format-3 reviewed MarkSet exports. Unresolved/conflicting
members remain explicit exclusions from both supervised classes. Existing MarkSet
formats 1/2 retain their behavior. Persist the reviewed SelectionSet receipt
alongside exports when building the discovery CLI (1.28). Store counts are
source-qualified log IDs, not independent text support.
Independent re-review approved the native FTS memory fix. The full workspace had
831 passed, 0 failed, 50 ignored before scoped capacity/FTS corrections; all 54
affected tests, native SQLite heap regression, fmt, Clippy and CLI help passed on
the corrected source. Evidence: `D:\BuildArtifacts\log2decision\task-1.26\`.
FTS is store-only and intrinsically insensitive; unquoted prefix expansion
refuses because its native allocation cannot be bounded by expression length.
Selection membership overflow refuses explicitly. Next: task 2.8 (support gate).

Task 1.27 is complete (reviewed commit `b62236d`): bounded pattern catalogue,
disk membership, deterministic source-bound revisions, representative/variable/
boundary evidence, separate occurrence and distinct/reviewed support, explicit
ungrouped overflow and an occurrence-aware store adapter. Independent review:
APPROVED; 26 independently replayed tests passed. Workspace evidence: 843 passed,
0 failed, 51 ignored before the final transaction admission fix; after that fix,
19 store, 39 baseline/redaction, 8 core and one release qualification test passed.
Fmt, Clippy and CLI help passed. Parent rechecked artifact hashes, fmt and the
release qualification before merging. Evidence: `D:\BuildArtifacts\log2decision\task-1.27`.
The frozen 20-text engineering comparison selected Drain-style (TP7/FP0/FN1)
over trigram (TP6/FP1/FN2); this is not human-labelled deployment qualification.

Task 1.28 uses the owner-selected `l2d discover ...` group. Partial batch review
must preserve existing decisions outside its target; save the reviewed SelectionSet
receipt alongside exported MarkSets. Query preview must state its background scope.
Build storage now follows `AGENTS.md`: one reused project target, no debug symbols
or incremental compilation, 30 GiB target/50 GiB free preflight limits, serialized
heavy jobs. The old project debug cache was cleaned (27.7 GiB); release evidence
was retained. The owner resolved the shared cargo-target cleanup separately.
Task 1.28 is complete (reviewed commit `6f03c0b`): the owner-selected
`l2d discover` group implements search, pattern inspection, split/merge, priority,
query preview/save, explicit partial review and receipt-bundled format-3 export.
Independent review APPROVED; source and binary hashes matched. Full workspace
before final metadata reporting: 851 passed, 0 failed, 51 ignored. Final reporting
changes passed 17 affected tests, fmt, Clippy and actual human/JSON CLI smoke;
reviewer replayed 18 tests. No full-suite-after-reporting claim. Native heap growth
536,225 B; refused load 1,045 B; counted peak 79,560,704 B under 128 MiB.
Evidence: `D:\BuildArtifacts\log2decision\task-1.28\validation.md`; command guide:
`docs/qualification/pattern-refinement-contract.md`. Refinement explicitly refuses
oversized whole-membership snapshots. Query background is other selected members.
Next task 2.19 adds vector exploration, keeping retrieval distinct from qualification.
Task 2.19 is complete (reviewed commit `65d2b15`): `discover explore` adds
bounded direct exemplar retrieval through the pinned stable 2.17 two-graph NPU
profile or explicitly named character-trigram/Jaccard arithmetic. Outside-query
expansion requires a second saved artifact; suggestions remain unlabelled and
source-bound. Complete originals above 1,024 UTF-8 bytes are unsupported, not cut.
Independent review APPROVED; 858 workspace tests passed (0 failed, 52 ignored),
fmt/Clippy and actual NPU/CLI smoke passed. Reviewer replayed 10 tests and exactly
reproduced the NPU neighbours. Frozen synthetic fixture: 3/3 missed relevant
examples recovered, expansion precision 3/4 with a misleading successful login.
All eight candidates were inside the radius; top-k, not radius, supplied selectivity.
No deployment/classification qualification follows. Native provider memory remains
an estimate; source/pattern diversity is not endpoint independence. Guide and limits:
`docs/qualification/vector-exploration-contract.md`. Evidence:
`D:\BuildArtifacts\log2decision\task-2.19\validation.md`. Build cache: 18.18 GiB.
Next: the owner-selected exploratory score-transfer comparison in task 2.18.
Task 2.18 completed the owner-selected exploratory comparison (reviewed commit
`d99bd59`), independently APPROVED as measurement only. The product MarkSet
baseline's held-endpoint mean ROC AUC was 0.61631 raw versus 0.61581 redacted:
these training-derived host/path redactions did not demonstrate agnostic transfer.
The vector diagnostic's mean rose slightly but its gap change was uncertain and
pooled ranking worsened. P@100=1 in every arm is the diagnostic budget ceiling,
not qualification. Beyond-seed/collision sensitivity retains the conclusion.
The reviewer verified all 412 hashes, 40 ROC/AP partition results, original and
transformed separation, fold-correct encoder training/calibration and accounting.
All five NPU exports (256,080 vectors), product fits, six helpers and deterministic
replays passed; fmt/targeted Clippy passed. No production behavior changed.
Report: `docs/2026-11-17-redaction-transfer-comparison.md`; evidence:
`D:\BuildArtifacts\log2decision\task-2.18\validation.md`. Final Requirements
19.1/19.2/19.5/19.6 remain incomplete: no new human review, untouched final cohort,
finished policy comparison or operational targets. Temporal transfer is untested.
Next: task 2.8, conservative support gating; never infer qualification from this
exploratory result. Build target 19.313 GiB, D: free about 208 GiB after review.
Task 2.8 is complete (reviewed commit `fe51fe3`): bounded MarkSet grouping,
snapshot-bound group deselection and conservative local support. Distinct explicit
labels supply support; unmarked background stays separate. Supported results retain
the exact saved MarkSet ratio and compatible calibration. Endpoint evidence uses
real group keys, with unknown keys explicit. Invalid representations are reported
as unsupported; genuine encoder errors propagate and restore the budget hold.
Independent re-review APPROVED after correcting that distinction. Verification:
872 workspace tests passed, 0 failed, 55 ignored; fmt, Clippy, actual NPU/memory
and CLI-help smoke passed. The reviewer replayed 17 tests and both previously
failing adversarial cases. Evidence: `D:\BuildArtifacts\log2decision\task-2.8\remediation1\validation.md`;
contract: `docs/qualification/mark-set-support-contract.md`.
This is the library milestone, with CLI/policy integration still pending. Exact
original equality is the only positive payload-match test; live-store consumers
must enforce snapshot checks. MarkSet scorers now identify as `mark-set`; legacy
baseline-tagged calibration must be recalibrated. Native-provider memory remains
estimated, and no deployment qualification follows. Build cache: 21.204 GiB.
Task 2.11 is complete (reviewed commit `43e2101`): bounded k-th-neighbour
squared-L2 distance ranking, default k=5, exact stored-query exclusion, per-label
counts/means, and Store-owned original-vector validation and generation guards.
Independent review APPROVED; 880 workspace tests passed, 0 failed, 56 ignored;
fmt, Clippy and CLI smoke passed. All 384 CSIC result rows reproduced, and the
reviewer independently checked distances and metrics. Larger k did not improve
the constructed endpoint-presence proxy: AUC 0.89019/0.87370/0.85113/0.85938 for
k=1/5/11/21. Three endpoint groups per class and encoder-training overlap make
this development evidence only. Default k=5 stays. Report:
`docs/2026-11-17-outlier-k-comparison.md`; evidence:
`D:\BuildArtifacts\log2decision\task-2.11\validation.md`. External-query provenance
is a caller precondition; task 2.9 enforces actual encoder flags/profile. Memory
evidence is counted reservation, not full process-peak qualification. Cache: 23.559 GiB.
Remaining execution order: 2.20 → 2.9 → 2.22 → 2.21. This supersedes sequencing below.
First usable discovery milestone 1.28 is complete. Complete qualified triage: 2.22.
Review-budget values, reserved/audit allocations and missed-case targets must be
recorded before final evaluation; no universal thresholds were selected.

## Previous handover — retained historical record

Written 2026-11-16, end of session. Branch `main`, pushed (this file's commit
follows the merge of task 1.23). Remote: https://github.com/norandom/log2decision

This file describes the state as it is now. It replaces the handover of
2026-11-15.

## Where things stand

The spec `npu-log-decision` is in implementation
(`.kiro/specs/npu-log-decision/`). Each finished task was implemented by one
agent, checked by an independent reviewer, then committed and pushed.

Tests for the merged 1.23 source (fresh validation 2026-11-17): 788 passed,
0 failed, 49 ignored. `cargo fmt` and
`clippy -D warnings` are clean.

What works from the command line: a file or a zip archive of logs is read,
scored, calibrated and triaged with the baseline scorer; `baseline score` on an
archive writes Parquet parts with a manifest; `ingest` reads two archive
entries at once by default. What works as library code, not yet as commands:
the store and its search, mark sets (1.21), redaction (1.22), a score fitted
from a mark set with the held-out-group report (1.23), and encoding logs into
the store on the NPU (2.7).

**No agent is running. No worktree is open. Next is task 1.25, the `l2d mark`
command (owner decision of 2026-11-16), then 1.24, then gate 2.18.**

### Finished tasks

| Task | What it is | Commit |
| --- | --- | --- |
| 1.1 | Rust workspace, shared core types | `92f2714` |
| 1.2 | Command-line skeleton (stubs), test fixture | `fd64eb9` |
| 1.3 | Readers for lines, CSV, JSONL; deduplication | `5895ba7` |
| 1.4 | HTTP CSIC 2010 reader | `90da638` |
| 1.5 | Character n-gram hashing with routing modes | `ff89b83` |
| 1.6 | Deterministic logistic regression, sparse and dense | `3675d61` |
| 1.14 | Polars as the data layer; CSIC group key = URL path | `b1e9198` |
| 1.15 | Batches sized to free memory; memory limit that holds | `786ff1b` |
| 1.7 | Baseline scorer: fit, score, save, load | `d5d0be7` |
| 1.13 | Conformal calibration over any scorer | `fc1f253` |
| 1.8 | SQLite store with a text index and the vectors | `5f4a9b5` |
| 1.18 | Own conformal code; the `conformal-prediction` crate is gone | `a60f981` |
| 1.9 | Search by phrase, label, source and nearest vectors | `b0def83` |
| 1.10 | Triage: ranking, review budget, placement by label set | `52918fc` |
| 2.2 | Hardware gate: the 8-bit spike model runs on the NPU from Rust | `bdabad2` |
| 2.3 | Runtime file check, NPU device query, `L2D_RUNTIME_DIR` | `3b12989` |
| 2.13 | Provisioning from AMD's NuGet ZIP (release 1.8.0) | `e3413ef` |
| 2.14 | Provisioning release 1.9.0 from AMD's NuGet package | `bb2f4f1` |
| 2.5 | Log text to the encoder's input (`ByteCodec`) | `9ced82b` |
| 1.11 | Commands `ingest`, `baseline fit`, `baseline score`, `calibrate`, `triage` | `7e70f43` |
| 2.4 | Encoder package with a verified revision; the 1.8.0 build switch removed | `150cef6` |
| 1.12 | Baseline gate: grouped evaluation on CSIC in `l2d-eval` | `775b08a` |
| 2.12 | Rows right and fast on the NPU: the texts as rows of one image | `51aa056` |
| 2.1 | Science gate: decided by the owner on 2026-11-13 | `51aa056` |
| 1.16 | Zip archives read in batches under the memory limit | `8ba2e95` |
| 2.6 | Encoder session on the NPU, NPU only by evidence | `0491f8d` |
| 2.15 | Gate: embedding qualification with diagrams (did not pass for the published encoder) | `a713fd8` |
| 1.17 | Results in Parquet parts on disk, deduplication on disk | `e7cbbce` |
| 2.16 | Gate: hierarchical byte encoder, entropy patches against two controls (record) | `acb9767` |
| 2.7 | Encode logs and store the vectors, one transaction, release recorded | `7e1bc77` |
| 1.20 | `l2d ingest` deduplicates on disk only when needed; partition room by distinct keys | `15ee402` |
| 2.17 | Gate: stable entropy-patch encoder; vectors do not classify on unseen endpoints; owner decision | `28c69b3`, `8fded88` |
| 1.19 | Archive entries read at once: `ingest` 2 by default (faster), `baseline score` 1 (not faster) | `170e013` (merge of `6088015`) |
| 1.21 | Mark sets on a file, archive or store | `4f7deeb` (merge of `a53708e`) |
| 1.22 | Redaction: proposals with counts, confirmed rules before hashing | `ac3580f` (merge of `cfd2ade`) |
| 1.23 | A score fitted from a mark set; held-out-group report | merge of `747c3a5` |

Review rounds on 2026-11-16: 1.19 approved in round 1; 1.21 in round 2; 1.22
in round 1; 1.23 in round 3 (rounds 1 and 2 rejected memory held outside the
budget). The reviews' figures are in the `- <task>, review` notes of tasks.md.

Spec changes on 2026-11-16 (owner decisions, in tasks.md):
- **Task 1.24** added: guards for a busy machine (15.6 to 15.10: one
  resource-hungry operation per host, one encoder session on the NPU across
  processes, wait or refuse, record at the end), reader robustness tests from
  1.19, 128 reader pieces measured against 64, store mark sets on disk, a real
  concurrent-writer test for store marking. Runs before gate 2.18 (confirmed
  at the end of the session).
- **Task 1.25** added: `l2d mark` on a file or an archive (phrase or regex,
  prints the matches with positions, saves the mark set), pulled forward from
  2.9 so a new dataset can be searched from the command line. Runs next,
  before 1.24.

## Next, in order (one heavy job at a time)

1. **1.25** `l2d mark` on a file or an archive. Needs neither the NPU nor the
   store. Read the `- 1.21:` notes (positions, entry patterns,
   `require_input(summary, archive_entries)`) and the `- 1.19:` notes
   (entries-at-once default of `ingest`).
2. **1.24** hardening (see above). The measurement of 128 reader pieces runs
   alone, in release, two rounds, on `russellmitchell.zip`; D: needs 88 to 99
   GiB free for all-entries runs.
3. **Gate 2.18:** does redaction make scores agnostic? On the 2.17 folds (five
   by endpoint), CSIC attacks found by regular expressions standing in for an
   analyst's marks, the mark-set score with and without the proposed rules;
   held-out against fitted ROC AUC with spreads. Run alone. The 1.23 CSIC run
   (a `drop table` mark set) gave 1.0000 on both sides with and without rules:
   that regex marks its own payload, so it says nothing about agnosticism; the
   gate needs mark sets whose texts carry endpoint fragments.
4. **2.8** grouping of a mark set and "close enough" (Venn's
   `nearest_outcome`), **2.11** outlier ranking, **2.9** the remaining commands.
5. Milestones 3 and 4.

Distance to the owner's goals, as stated on 2026-11-16: a score fitted from
marks that reports its own agnosticism exists as library code (1.23); evidence
that redaction makes it agnostic is gate 2.18; Venn's "close enough" is 2.8;
the decision to investigate (where score and decision model meet) is not a
task yet.

## Decisions waiting for the owner

None.

## Decisions in force

From 2026-11-11:

- Output is a bad/good ratio per log for triage, not a verdict.
- Rust only. No Python in the tool; Python only during development, in a `uv`
  environment that belongs to this project.
- General text embeddings were dropped (EmbeddingGemma: 2.3 logs/s on the NPU,
  worse than character n-grams).
- The baseline scorer is character n-grams plus logistic regression.
- Polars is the one data layer, pinned to 0.52.0 (later releases link
  networking code).
- No crate that can open a network connection. A test guards the lock file.
- CSIC is grouped by URL path alone. Single-label groups are reported
  separately from the cross-endpoint score.
- Memory (requirement 12): read free memory before loading, size and rescale
  batches, refuse instead of running out.
- The store is SQLite with its text-search extension.

From 2026-11-12:

- Conformal calibration is own code.
- Triage places logs by label set and states that the error rate holds only for
  logs that resemble the calibration logs.
- A single log text in the store may be at most 1 MiB. `faer` stays for the
  vector search.
- Requirement 13: zip archives read in batches without extracting; gzip the
  only nested format; results to `<project>/work/<run>/`; maximum record length
  64 KiB.
- The runtime files are provisioned from AMD's packages by the method of the
  sibling project `npu_rag_from_folder`.
- The project code is under the MIT licence.
- Design text is brought in line after each approved task.

From 2026-11-13:

- **Decide on measured metrics, not estimates.** AMD release 1.9.0, "always
  forward".
- **NPU only.** No CPU fallback, no NPU-against-CPU comparison. 4.5 withdrawn;
  4.6: the same vector for the same text whatever its place in a batch. A host
  without an NPU uses the baseline scorer.
- **Baseline gate figure: pooled,** the mean over folds beside it. L2 penalty
  stays at 1 until repeated on AIT.
- **NPU input stays float.** Requirement 1.5 has two truncation flags.
- **Zip input (1.16):** own zip-directory reader; lines before damage kept;
  exit code 2 for a damaged entry.

From 2026-11-14:

- **Encoder direction:** convolutional architecture; bytes, then patches, then
  one vector per line; entropy patches after BLT; no cutting; n dimensions.
  Vector sets are qualified for classification by distinct feature ablation
  (information view).
- **No `blaze`.**
- **Zip and parts (1.17):** `flate2` on `zlib-rs` (built at `opt-level = 3` in
  dev); five Parquet codecs; disk estimate 6 bytes per row until a second
  archive is measured; `statvfs` later.
- **1.20:**
  - `ingest` touches the disk only when the set outgrows memory;
  - partition room is judged by distinct keys;
  - `baseline score` checks its parts and a bound for `keys.bin` before the
    read, and deduplication at the freeze;
  - buffers are sized at the freeze.
- **Store (2.7):** both truncation flags plus "empty"; a fill is one
  transaction; the store stays usable after a refused fill.
- **Field machines (requirement 15, design's operating criteria):**
  - batching;
  - spilling datatypes and one global memory limit;
  - streaming where possible;
  - one hungry operation at a time.

  The reference host kills processes at 92 % of memory. Development pipelines
  follow the same rules.

From 2026-11-15:

- **Gate 2.17, option 1:** the baseline scorer classifies logs. The encoder, in
  the stable layout of 2.17 (cut from the 8-bit byte graph, line graph of
  stride-1 convolutions), serves search, grouping and near-duplicate views.
- **The score is agnostic, not dataset-specific.** A score that works because
  it learned certain hosts or endpoints is against the idea. The flow
  (Requirement 16):
  1. the analyst marks n samples (phrase, regex, positions);
  2. they are grouped by string similarity and the analyst de-selects;
  3. hardcoded fragments are redacted, proposed by the tool and confirmed by
     the analyst;
  4. the baseline scorer is fitted on the redacted texts;
  5. Venn decides "close enough", and a log that is not close enough gets no
     ratio.

  CSIC and AIT labels measure agnosticism only (they stand in for an analyst's
  marks); they are not the source of a product score.
- **Requirement 16 details:**
  - the other class is the unmarked logs of the same input by default (good
    marks allowed);
  - the group key is per kind of log and settable (CSIC: URL path; AIT: host);
  - the margin for "depends on seen groups" is 0.05 ROC AUC;
  - without an NPU, grouping is by character n-gram similarity.
- **Requirement 15 wording approved as written.**

From 2026-11-16:

- **Reading archive entries at once (1.19):** kept only where faster within the
  same limit. `ingest` reads 2 at once by default when the readers fit an
  eighth of what the limit leaves; `baseline score` reads 1 by default;
  `--entries-at-once` 1 to 8 on both. Each reader holds a fixed 19 MiB (64
  pieces of 256 KiB).
- **Marking a store (1.21):** a stored log is named by its `log_id`; the
  store's content hash is a SHA-256 over its `log_id`s in sorted order,
  streamed; a mark set records its kind of source (input or store) and refuses
  the other; phrase through the store's text index, regex through a batched
  read; a trait in `l2d-core` implemented by `l2d-store`. A mark set of an
  archive is checked with its entry patterns; a store is hashed again after
  marking. `regex` is a direct dependency of `l2d-core` (it was already
  linked).
- **Redaction (1.22):** proposals in two passes (a bounded counter, then an
  exact count), refused when what the counter dropped could hide a qualifying
  fragment; literal rules bounded by tokens (`/tienda1/` but not `/tienda10/`);
  placeholder SUB (0x1A); the routing option `strip` is itself a rule; rules
  saved in the mark-set file (format 2).
- **Mark-set score (1.23):** de-selected logs are kept out of fitting and out
  of the proposals (neither side); texts that become equal after redaction stay
  rows of their own (redaction inside the hashing); `baseline.json` format 3
  with copies of the mark sets, revision over the rules' digest and the copies;
  the scorer column says `mark-set`; the held-out report folds by a hash of the
  group key (`Folds::hashed`, the science gate's rule). A fit from an archive
  keeps room for two batches' copies, because the reader sizes one batch ahead;
  each batch is checked against the figure it was sized with.
- **Order:** 1.25 (`l2d mark`), then 1.24, then gate 2.18.

### Follow-ups, not yet tasks

- Calibration (`ScorerKind` in `l2d-decide`) has no mark-set kind; a mark-set
  score is calibrated as a plain baseline scorer. Needed before 2.8 gives
  label sets for a mark-set score (16.11).
- `statvfs` free-disk query on systems other than Windows.
- A measured disk check at the freeze (replaces the 6-byte estimate; would also
  tighten the `keys.bin` bound, about three quarters of the limit under the
  default limit). AIT all-entries asks 88 to 99 GiB and writes about 1.2 GB.
- `"incomplete": true` in the JSON of `triage` and `baseline score` on plain
  inputs.
- `ingest` reads its frames back from disk although only their number is
  needed.
- Closed on 2026-11-17: the held-out report now preflights its copies and retained
  workspace, with dedicated allocator regression tests (merge `883ce5e`).
- A refused archive read in a mark-set fit pushes one stray `BatchRoom` while
  building its message (harmless).
- The session's placement rule against the provider's duplicated dequantize
  node: stated, not changed.
- The 8-bit cut of 2.17 holds only while the byte graph stays bit-identical on
  the NPU: re-check on every new driver or Ryzen AI release.
- 2.17 record, minor: `hg17_run.py:741` treats the published encoder's
  `seen_linear` as seed-free (0.973, n = 5; over 15 runs 0.9726 ± 0.0089).
- From the 2.7 review: the refusal message wording; `VectorOrigin`'s public
  fields; the message of `Fill::store`; a free-disk check in 2.9; the
  `npu_gate` cache directory under `L2D_NPU_WORK_DIR`.
- Remove the CPU provider comparison from `tests/npu_gate.rs`; repeat the
  penalty comparison on AIT; process CPU seconds as the energy proxy
  (requirement 9.4); AIT labels (a separate amendment later).

The task file's `## Implementation Notes` section holds what each finished task
left for the next ones. Read the notes of the tasks a new task depends on
before starting it.

## How the work is run

Autonomous mode, review required (`.claude/skills/kiro-impl/`):

1. One heavy task at a time on this machine. Dispatch an implementer agent in
   its own worktree with the task text, the spec sections, the implementation
   notes and the host rules. Tests first. Its report must end with the exact
   `## Status Report` block; ask for it again if missing.
2. Dispatch an independent reviewer (`.claude/skills/kiro-review/SKILL.md`).
   Give it the code and the implementer's claims to verify, not the conclusion.
   On a rejection, send the findings back to the same implementer, then
   re-review with the same reviewer. At most two remediation rounds; after a
   third rejection, a debug agent (`kiro-debug`).
3. Commit the reviewed work on the task branch, merge into `main` with
   `git merge --no-ff --no-commit <branch>` (`tasks.md` may conflict in the
   notes; keep both sides), re-run the checks there, mark the task `[x]`, add a
   `- <task>, review` note, update the README status table and this file, then
   commit and push (the owner asked for a push after each approved task).
   Commit messages end with the `Co-Authored-By` line.
4. Remove the worktree and delete its branch. Agent worktrees are locked by the
   harness: check that the branch is in `main` (`git merge-base
   --is-ancestor`) and the worktree is clean, then `git worktree unlock` before
   `git worktree remove`.

Put into every brief: never stop processes you did not start (stop your own
run by its process tree, never all `cargo`/`rustc` on the host); for anything
that reads in batches and keeps something per row, charge everything held,
including the first batch and the one-batch lag of `ZipBatches::hold_beside`,
with a counting-allocator memory test over archive and store and a red run.

Checks, from the repository root, with a target folder under
`D:\BuildArtifacts\log2decision\`:

```
cargo fmt --all -- --check
cargo test --workspace -j 4
cargo clippy --workspace --all-targets -j 4 -- -D warnings
```

The workspace tests take about 10 minutes in debug on this laptop.

Hardware tests are ignored by default and run on request, in release, one job
on the NPU at a time, with a reduced `PATH` to show that no Python is involved:

```
$env:PATH = 'C:\Windows\System32;C:\Windows;C:\Users\mariu\.cargo\bin'
$env:L2D_RUNTIME_DIR = 'D:\Source\log2decision\runtime\ryzenai'
cargo test --release -j 4 -p l2d-encoder --test npu_rows -- --ignored --nocapture
```

Others: `npu_gate`, `npu_throughput`, `npu_quality`, `npu_session`,
`npu_embedding_export` (2.15), `npu_hierarchical_gate` (2.16, 2.17). The CSIC
tests of 1.22 and 1.23 (`redact_csic`, `markscore_csic`) are ignored and run in
release with `L2D_CSIC_CSV=data\csic-2010\csic_database.csv`.

With the owner: answer the question asked first and briefly, say plainly
whether anything needs attention, and bring open decisions as a menu (choices
with a recommendation first).

## Results worth remembering

- **CSIC 2010:** 61,065 records, 25,608 distinct texts, 1,632 path groups, 8 of
  them with both labels.
- **Baseline gate (1.12):** cross-endpoint ROC AUC 0.914 pooled, 0.919 mean
  over five folds by URL path, routing stripped; bar 0.90.
- **Calibration on CSIC:** the 5 % error rate holds on endpoints the
  calibration logs cover, not on others.
- **NPU, rows (2.12):** texts as the rows of one image; every row
  bit-identical to the text encoded alone.
- **NPU, speed:** 16,000 to 42,000 logs/s end to end for the published encoder
  over recorded runs; 2,037 to 2,166 logs/s for the hierarchical encoder of
  2.17 (two graphs); requirement 1,000. Ranges; the laptop's variation is not
  pursued.
- **NPU session (2.6):** NPU only by evidence (placement report plus a profile
  of the first run). A damaged provider cache can run on the CPU while its
  report claims the NPU.
- **Embedding qualification (2.15):** the published encoder's vectors are nearly
  one-dimensional (first component 87.9 %, participation ratio 1.3 of 128).
  The cause is a label-only objective.
- **Hierarchical encoder (2.16):** 12 to 32 components for 95 %; classification
  on unseen endpoints unsettled.
- **Stability gate (2.17)**, `docs/2026-11-15-entropy-encoder-stability-gate.md`:
  randomness ruled out; cuts stable from 8 bits to the NPU; on five folds by
  endpoint × three seeds the masked-byte encoder's linear head reaches 0.786
  seen and 0.722 ± 0.070 unseen, the baseline 0.961 and 0.923 ± 0.097 and wins
  every fold; the vectors mostly hold the endpoint's template.
- **AIT `russellmitchell.zip` (7.1 GB), 512 MB, ranges over 2–3 rounds (1.19):**
  - `ingest`, `*.log` entries (22.9 million lines, 5.6 million distinct, in
    memory): 33–34 s one entry at a time, 28 s two at once, peaks under 420 MiB;
  - `ingest`, all entries (30.9 million lines, 8.3 million distinct, on disk):
    74–81 s one at a time, 50–71 s two at once;
  - `baseline score`, all entries: 434–482 s one at a time, 376–458 s two at
    once, 451–469 s four at once (not consistently faster);
  - counts and `rows_sha256` identical in every run.
- **Redaction on CSIC (1.22):** a `drop table` mark set (168 marked, 25,440
  unmarked) gives 56 proposals; the host `localhost:8080` and all five endpoint
  paths are proposed with exact counts, no payload token; six rules change
  25,596 of 25,608 logs; the routing rule equals `strip` on all logs.
- **Mark-set score (1.23):** the held-out report warns on a planted
  endpoint-specific score (0.53 held out against 0.996 fitted) and not on an
  agnostic one (1.0 against 1.0); on CSIC the score gives ratios and survives
  save and load (revisions `43977c27...` plain, `aa217bf8...` with rules).
- **Store:** CSIC's 25,608 logs added in about 3.5 s into a 46 MiB file;
  nearest-vector search about 36 ms; store format 2 records vector origin and
  runtime release.

## Things that will bite

- **The host kills processes at 92 % of physical memory** (29.6 GiB). Exit code
  -536870911 (0xE0000001) means killed for memory. A died process is never a
  mystery: say which jobs ran together and how much each held. Cures:
  batching, one heavy job at a time.
- **One heavy job at a time:** one training, one measurement, one large build,
  one job on the NPU. Builds use `-j 4`.
- **Never stop other processes.** On 2026-11-16 an implementer stopped every
  cargo/rustc process on the host to end its own run. Stop only your own
  process tree.
- **Spike scripts must stream.** `tools/science/hg17.py` (2.17) holds bounded,
  stated amounts only. `tools/science/memguard.py` runs a step under an
  OS-enforced memory limit and records its peak.
- **Shared build folder.** `CARGO_TARGET_DIR` is `D:\BuildArtifacts\cargo-target`
  for every Rust project on this machine. Worktrees, reviewers and scratch
  copies build with their own target under `D:\BuildArtifacts\log2decision\`.
  Each task target is 4 to 20 GiB; clean them with `cargo clean --target-dir`
  once the task is merged.
- **Disk.** The disk check of an all-entries AIT run asks 88 to 99 GiB free on
  D:; on 2026-11-15 a run was refused at 84.3 GiB free. Recheck free space before
  each measurement; build targets and other host jobs change it.
- **Debug builds are slow where it matters.** Run evaluations and large archive
  cases in release.
- **Timings on this host vary** (laptop power management; the owner sometimes
  runs it in low-power, silent mode overnight). State ranges; do not
  investigate.
- **Polars.** Import only as `l2d_core::polars`. Do not enable its `csv`,
  `json`, `strings` or `streaming` facade features or upgrade it without
  checking `cargo tree` for network crates. It drops a byte-order mark at the
  start of any buffer it parses (handled since 1.16).
- **Runtime directory.** `runtime\ryzenai\` holds the five files of release
  1.9.0, provisioned from
  `C:\Users\mariu\Downloads\RyzenAI_Deployment.1.9.0.nupkg` with
  `uv run --no-project --python 3.12 python tools/runtime/provision.py --nupkg <path>`.
  Do not provision or run hardware tests while another process has the DLLs
  loaded. A missing DLL ends the process without an error.
- **NPU provider traps:** `error_on_failure` and the placement report do not
  make a session NPU only; the compiled-model cache trusts its key alone.
- **What reviews reject.** Figures and causes stated but not measured;
  comparisons across different heads or splits (2.17 round 1); code that
  accepts input it cannot handle; and above all memory held outside the
  budget. Every task that touched memory was rejected at least once on it: on
  2026-11-16, 1.21 (a regex compiled before the archive's directory was
  charged; a save that built the whole file) and 1.23 twice (no room for the
  first batch's copies; then the reader's one-batch lag). Tests that cannot show
  a fault in the heap show it through a refusal point or a per-batch check.
- **Host rules.** PowerShell only, no Git Bash, no `wsl`; containers through
  `docker` and `docker compose`. Models in `./models` (never C:), datasets in
  `./data/<dataset>/`, documents in `./docs/` with a date prefix and a README
  row. Caches and temp under `D:\BuildArtifacts\`, never a drive root.
- **Large files.** A hook blocks reading a file of 150 lines or more in one go;
  read in ranges or through `smart_read`.
- **Untracked on purpose.** `.openidea/` is IDE state; `.claude/worktrees/`
  holds agent worktrees. `log2ml/`, `models/`, `reports/`, `runtime/ryzenai/`,
  `runtime/cache/` and the dataset files are ignored.

## Data and artifacts outside git

- **AIT Log Data Set V2:** all eight testbeds, 121.7 GB, in `data/ait-lds-v2/`,
  verified against their MD5 sums, read in place.
- **CSIC 2010:** `data/csic-2010/csic_database.csv`.
- **Science gate:** runs and models in
  `D:\BuildArtifacts\log2decision\science-2.1\runs\`; the published model in
  `models/science-2.1/` (the weakest of three seeds).
- **Encoder gates:** `D:\BuildArtifacts\log2decision\task-2.15\`, `task-2.16\`,
  `task-2.17\` (with the review's figures and the option 2(a) result in
  `task-2.17\review\`); 2.17 model weights in `models/task-2.17/`.
- **Task 1.19 measurements:** `D:\BuildArtifacts\log2decision\task-1.19\`
  (`ait-measurement.log`, `runs\`, `scripts\measure-ait.ps1`, `run-all.ps1`).
- **Baseline gate reports:** `reports/2026-11-13-csic-2010-baseline.{json,md,run.json}`.
- **Evidence of the tasks:** the `task-*` and `review-*` log folders under
  `D:\BuildArtifacts\log2decision\` (red and green runs, check outputs, CSIC
  runs). Build target folders of finished tasks were removed.
- **AMD packages on the owner's machine:**
  `C:\Users\mariu\Downloads\RyzenAI_Deployment.1.9.0.nupkg` and
  `C:\Users\mariu\Downloads\ryzen_ai_nuget_1.8.0 (1).zip`.

## Other records

- Session memory for agents: `mmhmem` project `log2decision` holds a checkpoint
  of the same state.
- Research documents: `docs/`, indexed in `README.md`.
- Amendment records in `.kiro/specs/npu-log-decision/`:
  `amendment-2026-11-12-zip-batch.md`,
  `amendment-2026-11-12-vector-decision-heads.md`,
  `amendment-2026-11-15-analyst-flow.md`. All merged; where they differ from the
  spec, the spec wins.
- Spec input and early decisions: `brief.md` and `research.md`. Where they
  disagree with `design.md`, the design wins.
