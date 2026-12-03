# Architecture and release boundary

The release has four explicit layers:

1. `qmagent` backends acquire raw arrays and deterministic analysis code produces fit summaries.
2. `qmagent` exposes only registered calibration actions to a policy model.
3. The controller validates units, ranges, prerequisites, budgets, fit reliability and rollback before state commits.
4. The separate sibling training project learns the next registered action from
   public state and fit summaries; raw arrays and simulator truth are excluded
   from prompts. No training pipeline runs inside this Agent.

The simulation backend and a future hardware backend must satisfy the same typed observation contract. A hardware adapter is not considered validated merely because it imports successfully: it requires device-specific limits, readback, timeout, lock, emergency-stop and supervised dry-run evidence.

Interactive model mode keeps `AgentService`, session journals, the controller,
acquisition backends and reports on the local computer. `ApiPolicy` sends only
public fit summaries, state, budgets, and chat messages to an OpenAI-compatible
`/v1/chat/completions` endpoint, or a native Anthropic `/v1/messages` endpoint.
`model_protocol.py` translates provider envelopes. Calibration decisions use
`submit_calibration_decision`; conversational operation proposals use
`propose_operation` and still require terminal confirmation. The server owns model weights, adapters and GPU
runtime; it has no session, experiment, hardware or report methods. API keys are
read from an environment variable or private local config. Inline config keys
are extracted before constructing Settings and never enter session metadata,
journals, reports, or training examples.

`ReferencePolicy` is a deterministic, observable-only simulation/test baseline,
not a production model. The interactive Agent uses `ApiPolicy` for a served
model. There is no SSH model transport, local Hugging Face policy, or training
pipeline in this repository. Real-hardware dataset creation and FSDP-QLoRA
training are in the sibling `training-deepseek-v4-flash` project. The builder
imports the same decision schema as the runtime and emits OpenAI tool-call messages.

The controller validates API decisions before executing any experiment. Testing
or fine-tuning a model does not establish real-hardware safety. Hardware
deployment still requires device-specific limits, supervised dry runs and a
separate acceptance protocol.

Recovery retries only policy requests, with at most three proposals per decision.
Transient transport failures and malformed responses share that same bounded
loop; no hidden model or deterministic policy replaces the served model.
`/retry` explicitly re-arms failed planning while preserving measurement evidence,
parameters, independent IQ counters and all budgets. Execution still needs a new
UI confirmation. Chat receives the canonical domain schema and measurement
provenance, but explanations never override controller records or gates.
See [the model API audit](MODEL_API_AUDIT.md) for observed routing failures,
verification results and the remaining session/version constraints.
