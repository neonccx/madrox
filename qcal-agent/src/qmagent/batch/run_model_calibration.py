"""Run the registered local Agent with durable model-only calibration decisions.

No hardware retry. Model correction retries do not resubmit measurement tasks.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'qcal-agent/src'))
sys.path.insert(0,str(ROOT/'qcal-training'))
from qmagent import lab_pipeline as p
from qmagent.local_lab import LocalLabAgent
from qmagent.full_route import RouteState, CLOUD_TOOLS
from qmagent.input_summary import compact_physical_context
from qmagent.settings import load_settings
from qmagent.storage import SessionLock
from finetune.dataset import read_record, session_training_example


def export(agent, status):
    from qmagent.local_training_export import export_model_session
    return export_model_session(agent,status)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-decisions',type=int,default=30)
    args=parser.parse_args()
    agent=LocalLabAgent(ROOT)
    if agent.config['qubit_id']!='q1_3':raise ValueError('This run is authorized for q1_3 only')
    if load_settings(agent.home).model!='gpt-6-astra':raise ValueError('Expected the user-selected gpt-6-astra model')
    if not 1<=args.max_decisions<=agent.config['max_experiments']:raise ValueError('Invalid decision budget')
    policy=agent.policy()  # Credentials must be usable before acquisition.
    session=agent.current()
    status='running'
    p.save(session/'model_run_start.json',dict(started_at=p.now(),requested_model=policy.model,
        target='N36C10/q1_3',max_decisions=args.max_decisions,hardware_auto_retry=False))
    print('SESSION '+str(session),flush=True)
    try:
        for _ in range(args.max_decisions):
            s=p.state(session)
            if not agent.status()['pending']:
                route=RouteState.from_dict(s['route'])
                if route.next_stage() is None:
                    status='workflow_finished';break
                last=s['completed_steps'][-1] if s['completed_steps'] else None
                tool=last['next_experiment'] if last else route.context()['next_experiment']
                scan=last['next_experiment_parameters'] if last else None
                if tool not in CLOUD_TOOLS:
                    status='model_stopped';break
                print('ACQUIRE '+tool+' '+json.dumps(scan,ensure_ascii=False),flush=True)
                agent.run(tool,scan)
            feedback=[]
            for retry in range(3):
                context=agent.context()
                if feedback:
                    context['controller_validation_feedback']=feedback
                try:
                    # Use the same physical protocol and validators as the original CLI.
                    label=agent.validate(policy.decide_physical(context))
                    _,current,item,attempt,obs,_=agent.pending()
                    p.save(attempt/'model_proposal.json',dict(label=label,source='model',model=policy.model,
                        observation_sha256=p.sha256_json(obs),route_sha256=p.sha256_json(current['route']),
                        generation=policy.last_generation,committed=False))
                    label=agent.accept_model()
                    print('DECISION '+json.dumps(label,ensure_ascii=False),flush=True)
                    export(agent,'running')
                    break
                except ValueError as exc:
                    message=str(exc)
                    feedback.append(dict(rejected_proposal=copy.deepcopy(policy.last_label),reason=message,
                        rule='Correct the proposal using local_execution_limits and workflow; no new measurement has run'))
                    _,_,_,attempt,_,_=agent.pending()
                    p.save(attempt/f'model_rejected_{retry+1:02d}.json',dict(source='model',model=policy.model,
                        feedback=feedback[-1],generation=policy.last_generation,recorded_at=p.now()))
                    print('MODEL_PROPOSAL_REJECTED '+message,flush=True)
                    if retry==2:raise
            if label['next_action'] in {'finish','escalate_human','discard_record'}:
                status='workflow_finished' if label['next_action']=='finish' else 'model_escalated'
                break
        else:
            status='decision_budget_reached'
    except BaseException as exc:
        status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'blocked_'+type(exc).__name__
        p.save(session/'model_run_error.json',dict(type=type(exc).__name__,recorded_at=p.now(),
            message=str(exc) if isinstance(exc,ValueError) else 'See local acquisition diagnostics; no automatic hardware resubmission',
            raw_data_preserved=True))
        print('RUN_STOPPED '+status,flush=True)
        raise
    finally:
        policy.close()
        export(agent,status)
        print('SAVED '+str(session)+' status='+status,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
