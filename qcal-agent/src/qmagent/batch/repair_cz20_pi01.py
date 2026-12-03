"""Single-use analog Pi/PiHalf recalibration after measured current input failure."""
from pathlib import Path
from copy import deepcopy
import os,traceback
import numpy as np
from qcal_control import cz_workflow as wf
from qcal_control.raw_pi01 import summarize
from qcal_control.interlocks import require_idle
from qcal_control.storage import read_json,write_json,HardwareLock,now
from .run_cz_batch import source


def main():
 root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json';receipt=root/'runtime/cz20-20261102-pi01-repair.json'
 with HardwareLock(root/'runtime/cz-agent-worker'):
  if receipt.exists():raise ValueError('Analog Pi01 repair already claimed; no replay')
  require_idle(root,scan_legacy=True)
  batch=read_json(request);target=batch['targets'][0];folder=Path(target['round']);workflow=Path(target['workflow'])
  old=read_json(workflow);check_path=folder/'inputs/current-sq-check.json';failed=read_json(check_path)
  if old['runs'] or target['status']!='failed':raise ValueError('Only saved SQ failure before CZ is allowed')
  context=deepcopy(old['context']);patch=read_json(folder/'inputs/working-point-patch.json');saved=Path(failed['session'])
  prior=read_json(saved/'snapshot.json')['devices'];prior_patch=read_json(saved/'plan.json')['working_point_patch']['changes']
  # Continue the saved measured-frequency hypothesis. Do not collect the former Ramsey again.
  for key in ('f10','f21'):
   context['operating_point']['q1_1'][key]=prior['q1_1'][key]
   patch['changes']['q1_1'][key]=deepcopy(prior_patch['q1_1'][key])
  state=dict(status='running',pid=os.getpid(),started_at=now(),runs=[],fits={},candidate_selected=False,
      scope='Analog Pi01 response peak, not binary P1 or gate fidelity; independent current SQ checks mandatory')
  write_json(receipt,state)
  try:
   for gate,maximum in [('PiGate',1.8),('PiHalf',1.1)]:
    if request.with_suffix('.STOP_REQUESTED').exists():raise InterruptedError('User stop')
    require_idle(root,scan_legacy=True)
    diagnostic=root/'data/gate-calibrations'/('c1_2-current-pi01-'+gate+'-20261102')
    path=wf.create_workflow(root,old['qubits'],old['coupler'],context,round_directory=diagnostic)
    pp=diagnostic/'inputs/working-point-patch.json';write_json(pp,patch)
    scan=dict(target='q1_1',gate=gate,amplitudes=np.linspace(0.,maximum,37).tolist(),repetitions=[1],phase_cycles=['same'],limits={'amplitude':[0.,maximum]})
    prepared=wf.prepare(root,path,'pair.pi01_rabi',scan,shots=512,working_point_patch=pp)
    state.update(session=prepared['session'],stage=gate,updated_at=now());write_json(receipt,state)
    wf.execute_run(root,path,prepared['session']);directory,run,plan=wf.verify_run(root,prepared['session'])
    if run['status']!='completed':raise ValueError('Incomplete native Pi01 task; no replay')
    fit=summarize(plan,run['records'],directory);write_json(directory/'raw-rabi-fit.json',fit)
    state['runs'].append(str(directory));state['fits'][gate]=fit;write_json(receipt,state)
    if not fit['identifiable']:raise ValueError('Analog Rabi peak unresolved; do not apply a candidate')
   state.update(status='completed',candidate_selected=True,finished_at=now());write_json(receipt,state)
   for gate,maximum in [('PiGate',1.8),('PiHalf',1.1)]:
    value=state['fits'][gate]['candidate_amplitude'];context['operating_point']['q1_1'][gate]['amp']=value
    patch['changes']['q1_1'][gate+'.amp']=dict(value=value,bounds=[0.,maximum])
   history=folder/'inputs/sq-check-failed002.json'
   if history.exists():raise ValueError('Failure history path already exists')
   check_path.rename(history)
   patch['sources'] += [source(receipt),source(history),source(saved/'plan.json')]+[source(Path(p)/'raw-rabi-fit.json') for p in state['runs']]
   patch['note']='Measured analog Pi01 amplitude candidates under saved frequency hypothesis; fresh IQ/Ramsey/phase qualification required, no Registry or DC change'
   write_json(folder/'inputs/working-point-patch.json',patch);old['context']=context;write_json(workflow,old)
   target.setdefault('recovery_history',[]).append(dict(at=now(),previous_status=target['status'],previous_error=target.pop('error',None),
      action='Source-bound analog Pi01 candidate, independent SQ recheck required',source=str(receipt)))
   target.pop('error_type',None);target.pop('finished_at',None);target['status']='prepared'
   with HardwareLock(request.parent):write_json(request,batch)
  except BaseException as exc:
   state.update(status='failed',candidate_selected=False,error=str(exc),traceback=traceback.format_exc(),updated_at=now());write_json(receipt,state);raise
 print({g:f['candidate_amplitude'] for g,f in state['fits'].items()})


if __name__=='__main__':main()
