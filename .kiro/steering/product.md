# Product Overview

`l2d` reads text logs on the analyst's own machine and reduces them to what is worth
reviewing first. It serves a security analyst with a laptop and too many logs: nothing
leaves the machine, source logs are preserved, and the tool stays out of the way of
whatever else the machine is doing.

## Core Capabilities

- **Read at scale within a stated memory limit**: files and zip archives are read in
  batches, deduplicated to distinct originals with their occurrence counts, and a job
  that does not fit the budget is refused with the reason rather than attempted.
- **Score and decide**: a simple character-sequence scorer ranks logs; a calibration
  (conformal prediction) turns a score into review, scored down, uncertain or unlike at
  a chosen error rate. A score can be fitted from logs the analyst marked.
- **Reduce by evidence (the triager)**: selections from independent signals (score,
  filter, pattern, neighbours, policy routes, model judgments) are compared as counted
  regions, composed into a candidate view, and a review budget is allocated once over
  named pools. Not-evaluated is a state of its own, never read as "out".
- **Hand off and replay**: a hunt is saved as a receipt named by its content. Another
  client reopens it without the source, and its recipe replays against the source.
- **Three faces of one service**: the `l2d` commands, the MCP tools (`l2d mcp`) for an
  agent, and the terminal workbench (`l2d tui`) for the analyst.

## Target Use Cases

- Triage of a large local log archive to a review list that fits the analyst's time.
- Asking what a search missed, what two signals agree on, and what a recommendation
  could not assess, with counts first and bounded evidence second.
- Building a score from marked examples, with redaction of fragments that would tie it
  to one data set.
- Handing a hunt to another analyst or agent as a receipt that can be checked.

## Value Proposition

- **Local and bounded**: no network crate is linked; memory, disk and the NPU are
  admitted against measured limits and reported.
- **Honest about what it does not know**: completeness, not-evaluated records, cut
  texts, endpoints a calibration never saw and recipes that cannot be replayed are
  stated, with the reason.
- **The analyst decides**: the tool ranks, counts and explains; a model's output is a
  recommendation with provenance, never a reviewed label.
- **Agnostic by method**: scores are built from the analyst's marks and redaction
  rules, not from data-set-specific models.

## Direction

- The simple scorer classifies. The NPU encoder supplies vectors for search, grouping
  and near-duplicate views only (owner decision after gate 2.17).
- Decisions are made on measured results, recorded as dated documents with their
  evidence; an estimate does not settle a gate.
- Task 3.3 of the triager (a model judge) is deferred on purpose.

---
_Focus on patterns and purpose, not exhaustive feature lists_
