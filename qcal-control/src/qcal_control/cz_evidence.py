"""Typed prerequisite evidence binds the review to original source bytes."""
from pathlib import Path
import hashlib
from .storage import read_json
from .provenance import acquisition_origin

SCHEMA='cz-prerequisite-evidence-v1'


def validate(root,path,context_id,key=None):
    root=Path(root).resolve();path=Path(path).resolve();body=read_json(path)
    if not isinstance(body,dict):raise ValueError('prerequisite evidence must be a JSON mapping')
    # Existing operator-reviewed legacy files retain their original outer hash
    # semantics. Newly generated typed evidence has recursive source binding.
    if body.get('schema_version')!=SCHEMA:return True
    if body.get('workflow_context_id')!=context_id:raise ValueError('prerequisite evidence context differs')
    if key is not None and body.get('prerequisite')!=key:raise ValueError('prerequisite evidence key differs')
    if any(not isinstance(body.get(k),str) or not body[k].strip() for k in ('reviewer','note')):
        raise ValueError('typed evidence requires reviewer and interpretation')
    checks=body.get('checks');sources=body.get('sources')
    if not isinstance(checks,list) or not checks or any(not isinstance(c,dict) or not c.get('name') or c.get('passed') is not True for c in checks):
        raise ValueError('all declared prerequisite checks must pass')
    if not isinstance(sources,list) or not sources:raise ValueError('original prerequisite sources required')
    for source in sources:
        if not isinstance(source,dict) or set(source)!={'path','sha256'}:raise ValueError('source path and SHA256 required')
        p=Path(source['path']);p=(p if p.is_absolute() else root/p).resolve()
        if p==path or not p.is_relative_to(root) or not p.is_file():raise ValueError('invalid prerequisite source location')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=source['sha256']:raise ValueError('prerequisite source changed')
        if p.suffix=='.json':
            value=read_json(p)
            if isinstance(value,dict) and acquisition_origin(value,{},value)=='synthetic':
                raise ValueError('synthetic source cannot support native prerequisite')
    return True
