"""Read-only, source-bound fingerprints of loaded native calibration objects.

The canonical representation matches the saved calibration-impact capture.
Cache/precalc fields are excluded from parameter hashes; no loader or hardware
operation is imported or called by this module.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .storage import now


def canonical(value,skip_cache=True):
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):return value if math.isfinite(value) else {'float':str(value)}
    if isinstance(value,complex):return {'complex':[value.real,value.imag]}
    if isinstance(value,np.generic):return canonical(value.item(),skip_cache)
    if isinstance(value,np.ndarray):
        array=np.ascontiguousarray(value)
        if array.dtype.hasobject:return {'array':canonical(array.tolist(),skip_cache)}
        return dict(dtype=array.dtype.str,shape=list(array.shape),
            sha256=hashlib.sha256(array.tobytes()).hexdigest())
    if isinstance(value,dict):
        return {str(k):canonical(v,skip_cache) for k,v in sorted(value.items(),key=lambda item:str(item[0]))
            if not (skip_cache and any(s in str(k).lower() for s in ('cache','precalc')))}
    if isinstance(value,(list,tuple)):return [canonical(v,skip_cache) for v in value]
    if isinstance(value,bytes):return dict(bytes=hashlib.sha256(value).hexdigest(),length=len(value))
    return dict(type=type(value).__module__+'.'+type(value).__qualname__,state=canonical(vars(value),skip_cache))


def digest(value,skip_cache=True):
    encoded=json.dumps(canonical(value,skip_cache),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def fingerprint(system):
    """Parameter rows from the public hardware-system snapshot, without mutation."""
    rows=[]
    for board,state in system.get_DAC():
        for channel,wiring in state.get('wiring',{}).items():
            calibration=wiring.get('calset')
            rows.append(dict(board=board,channel=channel,id=getattr(calibration,'id',None),
                type=type(calibration).__name__,
                parameter_sha256=digest(calibration) if calibration is not None else None))
    return rows


def _sha256(value,label):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):
        raise ValueError('analog calibration '+label+' must be a SHA256 digest')
    return value


def _parameter_map(rows):
    if not isinstance(rows,list) or not rows:raise ValueError('analog calibration fingerprint requires calsets')
    parameters={}
    for row in rows:
        if not isinstance(row,dict):raise ValueError('invalid analog calset fingerprint row')
        identity=row.get('id')
        if not isinstance(identity,str) or not identity.strip() or identity in parameters:
            raise ValueError('analog calset identities must be nonempty and unique')
        parameters[identity]=_sha256(row.get('parameter_sha256'),'calset parameter fingerprint')
    return parameters


def full_system_parameter_fingerprint(system):
    return digest(_parameter_map(fingerprint(system)))


def verify(root,declaration,read_system):
    """Verify the bound loader receipt before making one read-only live query.

    ``read_system`` is supplied by the connected backend. This check establishes
    parameter identity only; a matching fingerprint is not a fidelity claim.
    """
    if not isinstance(declaration,dict):raise ValueError('analog calibration declaration must be a mapping')
    expected=_sha256(declaration.get('full_system_parameter_fingerprint'),'full-system fingerprint')
    source_sha=_sha256(declaration.get('loader_receipt_sha256'),'loader receipt checksum')
    source=declaration.get('loader_receipt')
    if not isinstance(source,str) or not source.strip():raise ValueError('analog loader receipt path is required')
    root=Path(root).resolve();path=Path(source)
    path=(path if path.is_absolute() else root/path).resolve()
    if path==root or not path.is_relative_to(root):raise ValueError('analog loader receipt must remain in this project')
    try:raw=path.read_bytes()
    except OSError as exc:raise ValueError('analog loader receipt cannot be read') from exc
    if hashlib.sha256(raw).hexdigest()!=source_sha:raise ValueError('analog loader receipt checksum changed')
    try:receipt=json.loads(raw.decode('utf-8-sig'))
    except (UnicodeError,ValueError) as exc:raise ValueError('invalid analog loader receipt JSON') from exc
    if not isinstance(receipt,dict) or receipt.get('complete') is not True:
        raise ValueError('analog loader receipt must declare complete=true')
    if receipt.get('after_parameter_fingerprint')!=expected:
        raise ValueError('analog loader receipt differs from declared fingerprint')
    source_parameters=_parameter_map(receipt.get('fingerprints'))
    if digest(source_parameters)!=expected:raise ValueError('analog loader receipt parameter rows do not match fingerprint')
    live_parameters=_parameter_map(fingerprint(read_system()))
    observed=digest(live_parameters)
    if observed!=expected:raise ValueError('live analog calibration parameter fingerprint differs from prepared plan')
    try:source_unchanged=hashlib.sha256(path.read_bytes()).hexdigest()==source_sha
    except OSError as exc:raise ValueError('analog loader receipt changed during live verification') from exc
    if not source_unchanged:raise ValueError('analog loader receipt checksum changed during live verification')
    return dict(verified=True,verified_at=now(),full_system_parameter_fingerprint=observed,
        loader_receipt=str(path),loader_receipt_sha256=source_sha,calset_count=len(live_parameters),
        scope='Loaded calibration parameters exclude cache/precalc fields; no calibration validity or fidelity inferred.')
