"""Exact native command admission bound to the currently loaded hardware state."""
from pathlib import Path
import hashlib
import time
from . import lab_pipeline as p
from .native_program import compiled_fingerprint,read_native_state
from .native_sdk_preflight import write_input
from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest


class PreSubmissionRefusal(ValueError):
    """The complete offline native command was rejected before remote()."""


class NativeSDKAdmission:
    def __init__(self,batch,binding,pins,worker,*,read_native=read_native_state,cache_proofs=False):
        self.batch=Path(batch);self.binding=dict(binding);self.pins=dict(pins)
        self.worker=worker;self.read_native=read_native
        self.fingerprint_module=Path(__file__).with_name('native_program.py')
        self.cache_proofs=cache_proofs
        self._proofs={}

    def observe(self):
        ref,state,busy=self.read_native()
        if (busy is not False or ref!=self.binding['execution_ref']
                or full_system_parameter_fingerprint(state)!=self.binding['execution_state_sha256']
                or digest(state)!=self.binding['hardware_state_sha256']):
            raise RuntimeError('Actual loaded hardware/calibration state changed; no submission')

    def _proof_key(self,compiled,shots,sources):
        return (compiled_fingerprint(compiled,sample_period_ns=1.),shots,p.sha256_json(sources))

    def _validate(self,compiled,shots,sources,bundle,report):
        proof=p.read(report)
        # Source pins are provenance metadata only; file integrity is owned
        # by the git repository since 2026-11-17.
        if (proof['compiled_fingerprint']!=compiled_fingerprint(compiled,sample_period_ns=1.)
                or proof.get('shots')!=shots
                or proof['input_sha256']!=hashlib.sha256(Path(bundle).read_bytes()).hexdigest()
                or proof['source_pins']!=sources
                or proof['snapshot_sha256']!=self.worker.snapshot_sha
                or proof['execution_state_sha256']!=self.binding['execution_state_sha256']
                or proof['hardware_state_sha256']!=self.binding['hardware_state_sha256']
                or proof['actual_hardware_calls']!=0 or proof['live_service_mutations']!=0):
            raise RuntimeError('Exact SDK command proof differs')
        if not proof['numeric_range_passed'] or proof['sdk_clipping_detected'] or proof['issues']:
            raise PreSubmissionRefusal('; '.join(proof['issues']))
        return proof

    def remember(self,compiled,shots,sources,bundle,report):
        """Register a completed exact whole-plan proof, never a partial screen."""
        if not self.cache_proofs:return
        self._validate(compiled,shots,sources,bundle,report)
        self._proofs[self._proof_key(compiled,shots,sources)]=(Path(bundle),Path(report),
            hashlib.sha256(Path(report).read_bytes()).hexdigest())

    def __call__(self,broker,group,compiled,transaction):
        started=time.monotonic();transaction=Path(transaction)
        self.observe()
        sources=self.pins|{str(m.run/'request.json'):hashlib.sha256((m.run/'request.json').read_bytes()).hexdigest() for m in group}
        key=self._proof_key(compiled,group[0].shots,sources) if self.cache_proofs else None
        cached=self._proofs.get(key) if self.cache_proofs else None
        if cached:
            bundle,report,report_sha=cached
            if hashlib.sha256(report.read_bytes()).hexdigest()!=report_sha:
                raise RuntimeError('Cached SDK proof changed; no submission')
            timing={'wall_seconds':0.}
        else:
            bundle=transaction/'sdk-input.cloudpickle';report=transaction/'sdk-proof.json'
            write_input(bundle,compiled,sample_period_ns=1.,shots=group[0].shots,
                source_pins=sources,fingerprint_module=self.fingerprint_module)
            timing=self.worker.build(bundle,report)
        proof=self._validate(compiled,group[0].shots,sources,bundle,report)
        if self.cache_proofs and not cached:
            self._proofs[key]=(bundle,report,hashlib.sha256(report.read_bytes()).hexdigest())
        self.observe()
        if (broker.root/'STOP_REQUESTED').exists() or (broker.batch/'STOP_REQUESTED').exists():
            raise InterruptedError('STOP after exact proof, before native submission')
        p.save(transaction/'sdk-admission.json',dict(compiled_fingerprint=proof['compiled_fingerprint'],
            proof_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),worker_pid=self.worker.pid,
            proof_reused=bool(cached),proof_path=str(report),input_path=str(bundle),
            offline_build_seconds=timing['wall_seconds'],wall_seconds=time.monotonic()-started,
            execution_ref=self.binding['execution_ref'],native_worker_consumption_receipt_verified=False,
            physical_quality_verified=False,hardware_submitted=False))
