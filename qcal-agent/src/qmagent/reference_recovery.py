"""Invalidate derived reference-dependent decisions without rewriting history."""
from pathlib import Path
from copy import deepcopy
import hashlib
from . import lab_pipeline as p
from .storage import SessionLock
from .reference_context import reference_context

ORDER=['readout_search','bias_map','drive_search','iq_initial','pi_calibration','pi_half_calibration','drive_refinement','readout_refinement','iq_validation','relaxation','ramsey_coherence','echo_coherence']


def inspect_correction(directory):
 directory=Path(directory);state=p.state(directory)
 previous={r['run'] for c in state.get('context_corrections',[]) for r in c['affected_runs']};bad=[]
 for run in sorted((directory/'acquisitions').glob('*')):
  if str(run) in previous or not (run/'request.json').is_file():continue
  plan=p.read(run/'request.json');context=reference_context(run,plan)
  if context.get('matched') is not False:continue
  stage=plan.get('stage_id') or ('drive_search' if plan['tool']=='sq.spectroscopy' else None)
  if stage not in ORDER:raise ValueError('Reference mismatch without an explicit stage')
  bad.append(dict(run=str(run),plan_sha256=p.sha256_json(plan),stage_id=stage,reference_context=context))
 if not bad:return None
 restart=min((r['stage_id'] for r in bad),key=ORDER.index)
 return dict(version='reference-context-correction-v1',created_at=p.now(),restart_stage=restart,affected_runs=bad,
  reason='Measured nominal 0/1 cohorts/readout carriers differ. Fresh fixed-LO atomic-reference acquisition required; old decisions are historical, not physical evidence.',old_raw_replayed=False,old_results_rewritten=False,physical_crosstalk_confirmed=False)


def apply_correction(directory,correction):
 directory=Path(directory)
 with SessionLock(directory):
  state=p.state(directory);restart=ORDER.index(correction['restart_stage'])
  archive=directory/'context_corrections'/p.sha256_json(correction)
  archive.mkdir(parents=True,exist_ok=False)
  (archive/'session-before.json').write_bytes((directory/'session.json').read_bytes())
  affected=[a for a in state['attempts'] if a.get('stage_id') in ORDER[restart:]]
  invalid=set(state.get('invalid_context_step_indices',[]))
  invalid.update(s['step_index'] for s in state['completed_steps'] if any(a['index']==s['step_index'] for a in affected))
  evidence=[]
  for attempt in affected:
   folder=directory/attempt['path'];files={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file()}
   evidence.append(dict(attempt=attempt['path'],original_status=attempt['status'],source_sha256=files))
   if attempt['status']=='pending_review':attempt['status']='context_mismatch_needs_review'
   attempt['context_correction']=str(archive/'correction.json')
  for stage,value in state['route']['stages'].items():
   if stage in ORDER[restart:]:value.update(status='stale',comparability='requires_review',context_correction=str(archive/'correction.json'))
  state['invalid_context_step_indices']=sorted(invalid)
  state.setdefault('context_corrections',[]).append(deepcopy(correction)|dict(receipt=str(archive/'correction.json')))
  state['acquisition_context_revision']=state.get('acquisition_context_revision',0)+1
  p.save(archive/'correction.json',correction|dict(attempt_evidence=evidence,invalid_context_step_indices=sorted(invalid)))
  p.save(directory/'session.json',state)
 return correction['restart_stage']
