"""One explicitly authorized teacher-labelled QPU attempt with bounded cost."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .cloud_acquisition import build_plan
from .cloud_session import CloudSession, DEFAULT_ROOT, write_json
from .cloud_teacher import model_review
from .full_route import CLOUD_TOOLS as TOOLS


def run(session, *, budget_cny, max_experiments=20, resume=False, skip_unconfirmed=False):
    session.start_full_route()
    multiplier = session.backend.config.get("billing_multiplier")
    if isinstance(multiplier, bool) or not isinstance(multiplier, (float, int)) or not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("无法确定实时计费倍率，禁止自动提交")
    if not 0 < budget_cny <= session.profile.get("authorized_total_budget_cny", 0):
        raise ValueError("预算超过明确授权范围")
    budget_path = session.directory / "budget.json"
    if resume:
        budget = json.loads(budget_path.read_text())
        if budget["billing_multiplier"] != multiplier or budget["limit_cny"] != budget_cny:
            raise ValueError("续跑不能改变原计费倍率或重置总预算")
        previous = session.directory / "run_outcome.json"
        if previous.exists():
            from datetime import datetime
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            write_json(session.directory / f"run_outcome-before-resume-{stamp}.json", json.loads(previous.read_text()))
    else:
        write_json(budget_path, {
            "limit_cny": budget_cny, "reserved_cny": 0, "reserved_jobs": 0,
            "billing_multiplier": multiplier, "source": "backend.config.billing_multiplier",
            "formula": "(5 + 0.005 * shots) * multiplier",
            "scope": "QPU fees only; model API fees are separate; platform tariff must remain unchanged",
        })
    print("SESSION", session.directory, flush=True)
    print("BUDGET", budget_cny, "MULTIPLIER", multiplier, flush=True)
    tool, scan = session.route.context()['next_experiment'], {}
    if resume and session.history:
        last = session.history[-1]["label"]
        tool, scan = last["next_experiment"], last["next_experiment_parameters"]
    status = "experiment_budget_exhausted"
    try:
        write_json(session.directory / "run_outcome.json", {"status": "running", "resumed": resume,
                   "completed_experiments": len(session.history), "independently_accepted": False})
        if resume and session.pending:
            request = json.loads((session.pending / "request.json").read_text())
            plan = build_plan(request["tool"], session.qubit, request["scan"],
                              zpa_limits=session.profile.get("zpa_limits"))
            remaining = sum(not (session.pending / "points" / f"{i:05d}").exists() for i in range(len(plan)))
            budget = json.loads(budget_path.read_text())
            if budget["reserved_cny"] + remaining * (5 + .005 * request["shots"]) * multiplier > budget_cny:
                raise ValueError("剩余预算不足以完成本次续采")
            if not (session.pending / "analysis.json").exists():
                session.resume_pending(skip_unconfirmed=skip_unconfirmed)
            label = model_review(session)
            tool, scan = label["next_experiment"], label["next_experiment_parameters"]
        for index in range(len(session.history), max_experiments):
            if tool not in TOOLS:
                status = "model_finished_unverified" if tool == "FINISH" else "escalated"
                break
            # Coarse 2D acquisition fits within the unchanged 500-job ceiling.
            if tool in {"sq.s21_power2d", "sq.s21_zpa2d"}:
                scan = {"frequency_points": 21} | scan
            live_multiplier = session.backend.refresh_config().get("billing_multiplier")
            if live_multiplier != multiplier:
                raise ValueError("计费倍率发生变化，停止自动提交")
            prepared = session.prepare(tool, scan)
            budget = json.loads((session.directory / "budget.json").read_text())
            expected = (5 + 0.005 * prepared["shots"]) * multiplier * len(prepared["plan"])
            if budget["reserved_cny"] + expected > budget_cny:
                status = "cost_budget_exhausted"
                break
            print(f"EXPERIMENT {index+1}: {tool}, jobs={len(prepared['plan'])}, estimated_cny={expected}", flush=True)
            session.execute(prepared)
            print("ACQUIRED", tool, flush=True)
            # Invalid model proposals cause a stopped run, not guessed labels.
            label = model_review(session)
            print("TEACHER", json.dumps(label, ensure_ascii=False), flush=True)
            tool, scan = label["next_experiment"], label["next_experiment_parameters"]
            if tool not in TOOLS:
                status = "model_finished_unverified" if tool == "FINISH" else "escalated"
                break
    except BaseException as error:
        write_json(session.directory / "run_outcome.json", {
            "status": "stopped", "error_type": type(error).__name__,
            "completed_experiments": len(session.history), "independently_accepted": False,
        })
        print("STOPPED", type(error).__name__, flush=True)
        raise
    write_json(session.directory / "run_outcome.json", {
        "status": status, "completed_experiments": len(session.history),
        "independently_accepted": False,
        "workflow": session.route.context(),
        "note": "真实采集+模型伪标签；不是人工真值或独立全流程验收。",
    })
    print("OUTCOME", status, flush=True)
    return session.directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--budget-cny", type=float, required=True)
    parser.add_argument("--max-experiments", type=int, default=20)
    parser.add_argument("--resume-session")
    parser.add_argument("--skip-unconfirmed", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.max_experiments <= 20:
        parser.error("实验上限须为1–20")
    if args.skip_unconfirmed and not args.resume_session:
        parser.error("缺点续采选项只能与--resume-session一起使用")
    from .settings import app_home, load_settings
    from .credentials import resolve_api_key
    from .api_policy import ApiPolicy
    home = app_home()
    settings = load_settings(home)
    if settings.policy != "api" or settings.model != "gpt-6-astra" or not resolve_api_key(settings, home):
        raise ValueError("GPT-6-Astra模型或认证未就绪，禁止先提交收费测量")
    client = ApiPolicy(settings, config_home=home)
    try:
        message = client._complete(client._payload([
            {"role": "user", "content": "Reply READY. Connection check only; no experiment is requested."}
        ], 32))
        client._require_output(message, "teacher readiness")
    finally:
        client.close()
    session = (CloudSession.resume(args.root, args.resume_session) if args.resume_session
               else CloudSession.connect(args.root, args.target))
    if session.target != args.target:
        raise ValueError("续跑目标与指定芯片/比特不一致")
    run(session, budget_cny=args.budget_cny, max_experiments=args.max_experiments,
        resume=bool(args.resume_session), skip_unconfirmed=args.skip_unconfirmed)


if __name__ == "__main__":
    main()
