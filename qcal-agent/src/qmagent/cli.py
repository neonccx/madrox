"""Run a synthetic closed loop. Never connects to SSH, QICK or lab instruments."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

from . import __version__


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def batch_main(argv=None) -> int:
    import numpy as np
    import scipy
    from .contracts import IQ_THRESHOLDS, REQUIRED_IQ_PASSES
    from .api_policy import ApiPolicy
    from .reference_policy import ReferencePolicy
    from .settings import Settings
    from .runtime import AgentRunner
    from .backends import make_backend
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("reference", "api"), default="reference")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tool-calls", type=int, default=8)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--backend", choices=("physical",), default="physical")
    parser.add_argument("--simulation-profile", choices=("nominal", "drift", "quasistatic", "ambiguous", "flux_edge", "low_xeb"), default="nominal")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-provider", choices=("openai", "anthropic", "sub2api"), default="openai")
    parser.add_argument("--decision-format", choices=("tool_calls", "json"), default="tool_calls")
    parser.add_argument("--token-limit-parameter", choices=("max_tokens", "max_completion_tokens"), default="max_completion_tokens")
    parser.add_argument("--api-key-env", default="QCAL_MODEL_API_KEY")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--request-timeout", type=float, default=180, help="Model API request timeout in seconds")
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_dict({key: value for key, value in vars(args).items()
            if key in Settings.__dataclass_fields__})
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.episodes <= 1000:
        parser.error("episodes must be between 1 and 1000")
    if args.policy == "api" and (not args.model or not args.base_url):
        parser.error("--policy api requires --model and --base-url")
    if args.policy == "reference" and (args.model or args.base_url):
        parser.error("Model options require --policy api")
    if args.seed < 0 or not np.isfinite(args.noise_scale) or args.noise_scale < 0:
        parser.error("seed/noise-scale must be nonnegative and noise-scale finite")
    if not 1 <= args.max_steps <= 1000 or not 1 <= args.max_tool_calls <= 100:
        parser.error("Invalid experiment budget")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Output directory is not empty; refusing to overwrite a previous run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    dump(args.output_dir / "run_config.json", config | {
        "version": __version__, "backend": make_backend(settings).backend_name, "synthetic": True,
        "iq_thresholds": IQ_THRESHOLDS, "required_iq_passes": REQUIRED_IQ_PASSES, "source_sha256": source_hashes,
        "model_transport": "OpenAI-compatible HTTP API" if args.policy == "api" else "deterministic reference",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "dataset_relationship": "fresh online synthetic episodes; disjoint from frozen training/test devices",
    })
    summaries = []
    policy = None
    try:
        if args.policy == "reference":
            policy = ReferencePolicy()
        elif args.policy == "api":
            policy = ApiPolicy(settings)
        for episode in range(args.episodes):
            backend = make_backend(settings, args.seed + episode)
            episode_dir = args.output_dir / f"episode_{episode:04d}"
            episode_dir.mkdir()
            with (episode_dir / "trajectory.jsonl").open("x", encoding="utf-8") as handle:
                def log_event(event):
                    handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    if event["event"] == "experiment":
                        obs = event["observation"]
                        print(f"episode={episode} step={event['step']} tool={event['tool']} "
                              f"reliable={obs['quality']['reliable']} iq_passes={event['consecutive_iq_passes']}", flush=True)
                outcome = AgentRunner(backend, policy, args.max_steps, args.max_tool_calls, log_event).run()
            outcome.pop("events")
            outcome.update(episode=episode, seed=args.seed + episode)
            dump(episode_dir / "result.json", outcome)
            summaries.append(outcome)
            print(f"episode={episode} status={outcome['status']} experiments={outcome['experiment_count']}", flush=True)
    except Exception as exc:
        dump(args.output_dir / "error.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    except KeyboardInterrupt:
        dump(args.output_dir / "error.json", {"error": "Interrupted by user", "type": "KeyboardInterrupt"})
        return 130
    finally:
        if policy is not None and hasattr(policy, "close"):
            policy.close()
    statuses = {name: sum(item["status"] == name for item in summaries)
                for name in ("accepted", "escalated", "budget_exhausted", "invalid_action", "tool_error", "policy_error")}
    successful = [item["experiment_count"] for item in summaries if item["status"] == "accepted"]
    aggregate = {"policy": args.policy, "synthetic": True, "episodes": len(summaries), "statuses": statuses,
                 "acceptance_rate": statuses["accepted"] / len(summaries),
                 "mean_experiments_success": float(np.mean(successful)) if successful else None,
                 "episode_results": summaries}
    dump(args.output_dir / "summary.json", aggregate)
    print(json.dumps({key: value for key, value in aggregate.items() if key != "episode_results"}, indent=2))
    # Scientific calibration failures are valid outcomes; software/contract errors are not.
    return 1 if statuses["invalid_action"] or statuses["tool_error"] or statuses["policy_error"] else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'local':
        from .local_lab import main as local_main
        return local_main(argv[1:])
    if argv and argv[0] == "cloud":
        from .cloud_terminal import main as cloud_main
        return cloud_main(argv[1:])
    if argv and argv[0] == "run":
        return batch_main(argv[1:])
    # Preserve the non-interactive automation form with --output-dir.
    if any(item == "--output-dir" or item.startswith("--output-dir=") for item in argv):
        return batch_main(argv)
    from .terminal import main as terminal_main
    return terminal_main(argv)


if __name__ == "__main__":
    sys.exit(main())
