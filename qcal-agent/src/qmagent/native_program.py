"""Observe and bind pre-submit native state for a finite diagnostic only.

No service reload, calset write, task submission or physical quality decision.
The owner must prepare a source-bound full native-command preflight separately.
"""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path

import numpy as np

from . import lab_pipeline as p
from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest


def _require(condition,message):
    if not condition:
        raise ValueError(message)


def compiled_fingerprint(compiled,*,sample_period_ns):
    import envelopes.envelopes_cpp as ec
    sequence,registry,diagnostic=compiled
    rows=[]
    for channel,envelope in sorted(sequence.channels.items()):
        start,wave=ec.decode_envelope(envelope.build(),ec.WaveCache(sample_period_ns))
        array=np.ascontiguousarray(wave)
        _require(np.isfinite(array).all(),'Nonfinite native compiled envelope')
        rows.append(dict(channel=list(channel),start_ns=float(start),shape=list(array.shape),
            dtype=array.dtype.str,sha256=hashlib.sha256(array.tobytes()).hexdigest()))
    # Queue diagnostics do not change the compiled physical program.
    detail={k:v for k,v in diagnostic.items() if k!='dispatch'}
    return p.sha256_json(dict(channels=rows,registry=[dict(d) for d in registry],diagnostic=detail,
        sample_period_ns=sample_period_ns))


def read_native_state():
    """Use the same public HM ref getter used by native run_sequence."""
    import ray
    _require(ray.is_initialized(),'Connect to the existing Ray cluster before finite admission')
    manager=ray.get_actor('Hardware Manager',namespace=ray.get_runtime_context().namespace)
    busy=ray.get(manager.get_lock_status.remote(),timeout=15).get('_run_lock')
    refs=ray.get(manager.get_hardware_system_and_server_handler_ref.remote(),timeout=15)
    return refs[0].hex(),ray.get(refs[0],timeout=15),busy
