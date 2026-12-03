# Real-hardware integration boundary

Version 1.0 implements single-qubit calibration only. It intentionally does not
provide a coupler object, `generate_coupler`, two-qubit gate calibration, or any
vendor-private API. Power2D optimizes the resonator/readout operating power;
ZPA2D maps the selected qubit's flux-bias coordinate against S21. Neither implies
that a tunable coupler exists.

The registered calibration actions map to these intended lab operations:

| Agent action | Intended lab operation |
|---|---|
| `sq.s21` | one-dimensional resonator S21 |
| `sq.s21_power2d` | frequency-power S21 map |
| `sq.s21_zpa2d` | frequency-flux S21 map |
| `sq.spectroscopy` | qubit drive spectroscopy |
| `sq.piamp` | pi-amplitude calibration |
| `sq.ramsey_df` | detuning and T2-star |
| `sq.t1` | energy relaxation |
| `sq.xeb` | single-qubit randomized-circuit proxy |
| `sq.iqraw` | raw state-0/state-1 single shots |

To connect a real stack, instantiate `qmagent.hardware_backend.RegisteredHardwareBackend`
with an explicit allow-list. Each handler receives `{tool, state, scan, sequence}`
and returns raw I/Q data. The adapter performs deterministic analysis afterward;
the language model never receives instrument objects or arbitrary call access.

## Startup discovery and fallback

Interactive sessions support four backend settings:

- `auto`: probe installed `qcal_agent.hardware` providers once at session startup;
  use the one healthy provider, or use `PhysicalSimulator` when no provider reports
  attached hardware.
- `hardware`: require one healthy provider and fail startup if none is available.
- `physical`: force the physics-based simulator.
- `legacy`: backward-compatible alias for `PhysicalSimulator`.

There is deliberately no mid-session fallback. If an attached device disconnects,
the handler must raise and invoke safe shutdown; mixing simulated observations into
a real-hardware session would create a false experimental record. Batch evaluation
also remains simulation-only and does not offer `auto` or `hardware`.

A laboratory integration is installed as a Python entry point:

```toml
[project.entry-points."qcal_agent.hardware"]
my_lab = "my_lab_qcal:provider"
```

The loaded `provider` object must expose two methods:

```python
class Provider:
    def probe(self) -> bool:
        # Read-only, bounded health check. Do not enable outputs here.
        return controller_is_reachable_and_device_is_attached()

    def create_backend(self):
        return RegisteredHardwareBackend(
            handlers={"sq.s21": acquire_s21},
            safety_check=validate_lab_units_channels_limits_and_lock,
            approve=approve_exact_request_at_action_time,
            safe_shutdown=disable_outputs_and_release_device_lock,
            provider_name="my-lab-controller",
        )

provider = Provider()
```

`probe()` must only establish availability. Each handler remains responsible for
unit/channel mapping, laboratory limits, exclusive locking, timeouts and readback.
The approval callback must bind approval to the exact request; provider discovery
is not approval to perform an acquisition.

Before a supervised hardware run, replace simulation bounds with laboratory limits,
validate units and channel mappings, require an exclusive device lock, implement
timeouts and safe shutdown, test readback after every write, and keep action-time
human approval enabled. A simulator pass is not evidence that these controls work
on a real dilution refrigerator.

The registered hardware adapter's acquisition sequence is
monotonic even after a logical restore, because physical acquisitions cannot be
undone.

The single-qubit XEB backend currently models a fidelity-decay proxy rather than
executing explicit random gate sequences. Google Cirq's
[XEB definition](https://quantumai.google/reference/python/cirq/xeb_fidelity)
instead begins with a specified circuit and measured bitstrings.
