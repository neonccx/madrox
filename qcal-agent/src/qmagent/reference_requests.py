"""Represent paired references as one queue item without changing original points."""
from concurrent.futures import Future
from copy import deepcopy
from .parallel_acquisition import PointRequest


def make_request(plan,run,index,shots,profile,stage_id=None):
    point=plan['points'][index]
    entry=dict(qubit=plan['qubit'],point=point,registry_snapshot=plan['registry_snapshot'],tool=plan['tool'],
        stage_id=stage_id,carrier_mode=profile.get('mode','legacy_dynamic'))
    pair=plan['points'][index:index+2]
    atomic=(profile.get('mode')=='stable_reference_pair_v1' and len(pair)==2
        and [p['role'] for p in pair]==['reference_0','reference_1'] and pair[0]['patches']==pair[1]['patches'])
    if atomic:entry['reference_pair']=deepcopy(pair)
    return PointRequest(entry,run,index,shots,Future()),2 if atomic else 1
