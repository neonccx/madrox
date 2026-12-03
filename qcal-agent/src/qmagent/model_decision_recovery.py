"""Bounded connection recovery for a saved decision, never for acquisition.

LocalLabAgent.propose remains a single transport attempt. Batch callers use
this wrapper to recover transient gateway/TLS failures while retaining the
same complete observation and route. Only the caller may commit the decision.
"""
import hashlib
from pathlib import Path
import time

from .api_policy import is_model_transport_error


def _saved_input(agent):
    session,state,item,attempt,observation,_=agent.pending()
    if not observation.get('acquisition_coverage',{}).get('complete'):
        raise ValueError('Model recovery requires a complete saved measurement')
    if (Path(session)/'runtime/hardware_inflight.json').exists():
        raise ValueError('Model recovery cannot proceed with an unresolved hardware task')
    path=Path(attempt)/'observation.json'
    return dict(attempt=str(attempt),observation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        route_sha256=agent.p.sha256_json(state['route']))


def propose_saved_decision(agent,policy,*,check_stop=None,max_attempts=5,
        initial_failure=None,wait=time.sleep):
    if type(max_attempts) is not int or not 1<=max_attempts<=5:
        raise ValueError('Model connection attempts must be bounded to 1..5')
    identity=_saved_input(agent);session=Path(agent.current());started=time.monotonic();failures=[]
    first_attempt=1
    if initial_failure is not None:
        if not is_model_transport_error(initial_failure) or max_attempts<2:
            raise ValueError('Initial failure must be a retryable model transport error')
        failures.append(dict(attempt=1,error_type=type(initial_failure).__name__,reason=str(initial_failure)))
        first_attempt=2

    def publish(state,attempt,**extra):
        path=session/'model_request_status.json'
        previous=agent.p.read(path) if path.exists() else {}
        status=dict(previous,state=state,model=policy.model,transport_attempt=attempt,
            transport_attempt_limit=max_attempts,automatic_retry=bool(failures),
            hardware_resubmitted=False,saved_measurement_reused=True,
            recovery_seconds=time.monotonic()-started,**extra)
        agent.p.save(path,status)
        agent.p.save(session/'model_connection_recovery.json',dict(at=agent.p.now(),
            state=state,transport_attempt=attempt,transport_attempt_limit=max_attempts,
            hardware_resubmitted=False,saved_measurement_reused=True,source=identity,
            failures=failures,recovery_seconds=time.monotonic()-started))

    def check_identity(attempt):
        try:unchanged=_saved_input(agent)==identity
        except Exception as exc:
            publish('failed',attempt,reason='Saved measurement is no longer eligible for model recovery')
            raise ValueError('Saved measurement changed or is no longer complete') from exc
        if not unchanged:
            publish('failed',attempt,reason='Saved measurement or route changed during model recovery')
            raise ValueError('Saved measurement or route changed during model recovery')

    for attempt in range(first_attempt,max_attempts+1):
        if check_stop is not None:check_stop()
        if attempt>1:check_identity(attempt)
        try:
            label=agent.propose(policy)
        except Exception as exc:
            if not is_model_transport_error(exc):raise
            failures.append(dict(attempt=attempt,error_type=type(exc).__name__,reason=str(exc)))
            exhausted=attempt==max_attempts
            publish('waiting_model' if exhausted else 'retrying_model',attempt,
                decision_received=False,reason=str(exc),automatic_retries_exhausted=exhausted)
            if exhausted:raise
            wait(.25*2**(attempt-1))
        else:
            check_identity(attempt)
            publish('received',attempt,decision_received=True,automatic_retries_exhausted=False)
            return label
