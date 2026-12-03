# Implementation ledger: single-qubit route, 2026-10-16

- User approved the route and requested Agent + dataset implementation in place.
- Ruling: edit the existing dirty local checkout, no commits or resets; user explicitly wants this local code changed. Preserve all unrelated work and historical data.
- Ruling: this turn implements route and dataset semantics, not the separate durable-transport redesign. Existing unknown-job stop protections remain; no QPU/API tasks submitted. Hardware reliability is not claimed.
- Ruling: cloud workflow uses its own physical tool registry; do not extend simulator bounds or falsely imply the synthetic backend supports the new physical experiment.
- Pre-flight: acquisition, cloud policy and dataset builder must consume the same route and cloud tool schema; finetune reader must accept the versioned new records.
- RED: route import fails because the stage engine does not yet exist. Paired readout and raw spectroscopy tests added before implementation.
- Route, paired readout and raw-response spectroscopy implemented; individual RED→GREEN evidence in current turn.
- Cloud /run all and cloud_auto share RouteState; fake backend executed all ten stages with distinct IQ batches. No network model or hardware was used.
- New builder v4, cloud training exports and finetune readers share the physical decision schema; legacy records remain readable.
- Ruling: readout-only updates mark earlier population results as comparability-review, not mandatory pi rescans. Each population acquisition has its own fresh references; otherwise readout refinement creates a pi/df/pi loop. Final certification remains disabled; review may still require actual rescans.
- Removed duplicate unused scan-key dictionary and obsolete imports; no historical sessions, raw data or labels removed.
- Verification before final review: Agent pytest246 passed/20 optional-SDK skips, SDK cloud42 passed, fake ten-stage runner3 passed, training18 passed (loopback receiver tests required escalation because sandbox blocks bind).
- Fresh read-only review found five issues, all fixed in one RED→GREEN pass:
  1. IQ validation cannot become usable again after changing the settings it measured; acquisition and output revisions are distinct.
  2. Receiver batches use canonical measurement digests excluding injected metadata, not timestamp filenames; reused initial IQ is rejected.
  3. Readout-window ZPA invalidates both IQ stage identities.
  4. Physical amplitude_values arrays are accepted by human input and scalars rejected by the shared contract.
  5. Cloud labels require source/model metadata; split manifest keeps row-aligned provenance even though upload JSONL has only provider fields.
- Final review: no deferred minor findings. Declined physical hardware behavior, device acceptance and Ramsey-sign validation remain unverified and documented; durable transport is explicitly outside this implementation scope. Unrelated older modifications preserved.
- Final verification: full Agent pytest249 passed,20 optional-SDK skips,66 subtests; SDK cloud43 passed; fake full-route runner3 passed; whole training project20 passed. git diff --check clean. No QPU/model calls made.
- Ruling: retain edits uncommitted in the user-requested local checkout instead of presenting merge/push actions; no new branch/worktree was created and the repository already contained extensive user work. Cost: user must manage version-control integration separately.
