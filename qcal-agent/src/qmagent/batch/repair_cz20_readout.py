"""One bounded current readout-frequency search after a saved priority SQ failure."""
from pathlib import Path
from copy import deepcopy
import os,traceback,argparse
from qcal_control import cz_workflow as wf
from qcal_control.cz_readout import fresh_binary_readout
from qcal_control.interlocks import require_idle
from qcal_control.storage import read_json,write_json,HardwareLock,now
from .run_cz_batch import source


def main():
 parser=argparse.ArgumentParser();modes=parser.add_mutually_exclusive_group();modes.add_argument('--fine',action='store_true');modes.add_argument('--power',action='store_true');modes.add_argument('--read-window',action='store_true');args=parser.parse_args()
 root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json';label='read-window' if args.read_window else 'power' if args.power else 'fine' if args.fine else 'coarse'
 receipt=root/('runtime/cz20-20261102-readout-repair-'+label+'.json' if label!='coarse' else 'runtime/cz20-20261102-readout-repair.json')
 with HardwareLock(root/'runtime/cz-agent-worker'):
  if receipt.exists():raise ValueError('Single-use readout search already claimed; do not replay')
  require_idle(root,scan_legacy=True)
  batch=read_json(request);target=batch['targets'][0];folder=Path(target['round']);workflow=Path(target['workflow'])
  old=read_json(workflow);ctx=deepcopy(old['context']);patch=read_json(folder/'inputs/working-point-patch.json')
  failed=folder/'inputs/current-sq-check.json';failure=read_json(failed)
  if old['runs'] or target['status']!='failed' or 'reference failed' not in failure.get('error',''):
   raise ValueError('Expected an unmeasured CZ round with saved joint reference failure')
  q='q1_1';center=ctx['operating_point'][q]['fread'];span=.0004 if args.read_window else .0003 if args.fine else .004;lo,hi=center-span,center+span
  base_power=ctx['operating_point'][q]['ReadIn']['power'];base_ring=ctx['operating_point'][q]['ReadIn']['ring_power']
  state=dict(status='running',pid=os.getpid(),started_at=now(),runs=[],candidates=[],accepted=False,
    scope=f'Readout-frequency-only search +/-{span*1000:g}MHz around saved q1_1 readout; no drive, amplitude, DC, gate pulse or Registry changes')
  write_json(receipt,state)
  if args.power:
   state['scope']='Readout power scale only, +/-1dB around saved power with ring/plateau ratio fixed; no frequency, drive, DC, gate or Registry change'
   write_json(receipt,state)
  if args.read_window:
   state['scope']='Readout window only: frequency +/-0.4MHz and confirmed ReadIn.zpa in [0.5,1.166667] subset of [-1.5,1.5]; no continuous bias_z, drive or Registry changes'
   write_json(receipt,state)
  try:
   offsets=[-1.,-.5,0.,.5,1.] if args.power else [-.0003,-.0002,-.0001,0.,.0001,.0002,.0003] if args.fine else [-.004,-.003,-.002,-.001,0.,.001,.002,.003,.004]
   grid=[(df,z) for z in [.5,2/3,5/6,1.,7/6] for df in [-.0004,0.,.0004]] if args.read_window else [(v,None) for v in offsets]
   for index,(offset,read_zpa) in enumerate(grid):
    if request.with_suffix('.STOP_REQUESTED').exists():raise InterruptedError('User stop')
    require_idle(root,scan_legacy=True);current=deepcopy(ctx);wp=deepcopy(patch);value=center if args.power else center+offset
    current['operating_point'][q]['fread']=value;wp['changes'][q]['fread']=dict(value=value,bounds=[lo,hi])
    if args.read_window:
     current['operating_point'][q]['ReadIn']['zpa']=read_zpa
     wp['changes'][q]['ReadIn.zpa']=dict(value=read_zpa,bounds=[-1.5,1.5])
    if args.power:
     current['operating_point'][q]['ReadIn']['power']=base_power+offset;current['operating_point'][q]['ReadIn']['ring_power']=base_ring+offset
     wp['changes'][q]['ReadIn.power']=dict(value=base_power+offset,bounds=[base_power-1.,base_power+1.])
     wp['changes'][q]['ReadIn.ring_power']=dict(value=base_ring+offset,bounds=[base_ring-1.,base_ring+1.])
    diagnostic=root/'data/gate-calibrations'/f'c1_2-readout-search-{label}-20261102-{index:02d}'
    path=wf.create_workflow(root,old['qubits'],old['coupler'],current,round_directory=diagnostic)
    pp=diagnostic/'inputs/working-point-patch.json';write_json(pp,wp)
    prepared=wf.prepare(root,path,'pair.iqraw',{},shots=1000 if args.read_window else 512,working_point_patch=pp)
    state.update(session=prepared['session'],updated_at=now());write_json(receipt,state)
    wf.execute_run(root,path,prepared['session']);directory,run,plan=wf.verify_run(root,prepared['session'])
    if run['status']!='completed':raise ValueError('Incomplete readout search; no replay')
    fresh=fresh_binary_readout(plan,run['records'],directory);write_json(directory/'fresh-reference-review.json',fresh)
    score=min(x['assignment'] for x in fresh['per_qubit'].values())
    state['runs'].append(str(directory));state['candidates'].append(dict(frequency_GHz=value,
        readout_power_dbm=current['operating_point'][q]['ReadIn']['power'],ring_power_dbm=current['operating_point'][q]['ReadIn']['ring_power'],
        read_window_zpa=current['operating_point'][q]['ReadIn']['zpa'],minimum_snr=min(x['snr'] for x in fresh['per_qubit'].values()),
        passed=fresh['readout_separated'],minimum_assignment=score,fresh_review=str(directory/'fresh-reference-review.json')))
    write_json(receipt,state)
   valid=[c for c in state['candidates'] if c['passed'] and (not args.read_window or c['minimum_snr']>=2.)]
   if not valid:raise ValueError('No current readout-frequency candidate passes joint reference checks')
   best=max(valid,key=lambda c:c['minimum_assignment']);current=deepcopy(ctx);current['operating_point'][q]['fread']=best['frequency_GHz']
   if args.power:
    current['operating_point'][q]['ReadIn']['power']=best['readout_power_dbm'];current['operating_point'][q]['ReadIn']['ring_power']=best['ring_power_dbm']
    patch['changes'][q]['ReadIn.power']=dict(value=best['readout_power_dbm'],bounds=[base_power-1.,base_power+1.])
    patch['changes'][q]['ReadIn.ring_power']=dict(value=best['ring_power_dbm'],bounds=[base_ring-1.,base_ring+1.])
   if args.read_window:
    current['operating_point'][q]['ReadIn']['zpa']=best['read_window_zpa']
    patch['changes'][q]['ReadIn.zpa']=dict(value=best['read_window_zpa'],bounds=[-1.5,1.5])
   state.update(status='completed',accepted=True,selected=best,finished_at=now());write_json(receipt,state)
   index=1
   while (folder/f'inputs/sq-check-failed{index:03d}.json').exists():index+=1
   history=folder/f'inputs/sq-check-failed{index:03d}.json'
   failed.rename(history)
   patch['changes'][q]['fread']=dict(value=best['frequency_GHz'],bounds=[lo,hi])
   patch['sources'] += [source(receipt),source(history),source(Path(best['fresh_review']))]
   patch['note']='Current readout frequency candidate from actual bounded IQ search; fresh independent SQ qualification still required'
   write_json(folder/'inputs/working-point-patch.json',patch);old['context']=current;write_json(workflow,old)
   target.setdefault('recovery_history',[]).append(dict(at=now(),reason='Current readout-frequency-only search found a qualified candidate; independent recheck required',
       previous_error=target.pop('error',None),previous_round_status=target['status'],source=str(receipt)))
   target.pop('error_type',None);target.pop('finished_at',None);target['status']='prepared'
   with HardwareLock(request.parent):write_json(request,batch)
  except BaseException as exc:
   state.update(status='failed',accepted=False,error=str(exc),traceback=traceback.format_exc(),updated_at=now());write_json(receipt,state);raise
 print(state['selected'])


if __name__=='__main__':main()
