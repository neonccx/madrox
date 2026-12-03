"""Per-session native adapter. Never rewrites the batch's global target/configuration."""
import copy
from pathlib import Path
from .local_lab import LocalLabAgent, load_pipeline


class InteractiveLabAgent(LocalLabAgent):
    def __init__(self,root,home,session):
        self.root=Path(root).resolve();self.home=Path(home);self.directory=Path(session).resolve()
        allowed=self.root/'qcal-agent'/'data'
        if not self.directory.is_relative_to(allowed):raise ValueError('Interactive session outside Agent data root')
        self.p=load_pipeline(self.root)
        self.config=self.p.read(self.directory/'agent_config.json')
        if self.config['backend']!='local_lqcs':raise ValueError('Native session has wrong backend')

    def current(self):return self.directory

    def seed_snapshot(self,session):
        snapshot=super().seed_snapshot(session)
        path=self.directory/'parameter_overrides.json'
        updates=self.p.read(path) if path.exists() else {}
        q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
        for key,native,lo in [('readout_frequency_hz','fread','fc_read'),('drive_frequency_hz','f10','fc')]:
            if key in updates:
                delta=updates[key]/1e9-q[native];q[native]+=delta;q[lo]+=delta
                if native=='f10' and 'f21' in q:q['f21']+=delta
        for key,native in [('pi_amplitude','PiGate'),('pi_over_2_amplitude','PiHalf')]:
            if key in updates:q[native]['amp']=updates[key]
        if 'z_bias' in updates:q['ReadIn']['zpa']=updates['z_bias']
        return snapshot

    def set_parameters(self,updates):
        from .storage import SessionLock
        from .full_route import RouteState
        for key,value in updates.items():
            bounds=self.config['parameter_limits'].get(key)
            if bounds is None or not bounds[0]<=value<=bounds[1]:raise ValueError('参数超出已配置范围：'+key)
        with SessionLock(self.directory):
            q=next(q for q in self.seed_snapshot(self.directory)['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
            before=dict(readout_frequency_hz=q['fread']*1e9,drive_frequency_hz=q['f10']*1e9,
                        pi_amplitude=q['PiGate']['amp'],pi_over_2_amplitude=q['PiHalf']['amp'],z_bias=q['ReadIn']['zpa'])
            changed={k for k,v in updates.items() if v!=before[k]}
            path=self.directory/'parameter_overrides.json'
            old=self.p.read(path) if path.exists() else {}
            self.p.save(path,dict(old,**updates))
            state=self.p.state(self.directory);route=RouteState.from_dict(state['route'])
            if changed:route.invalidate(changed)
            state['route']=route.to_dict();self.p.save(self.directory/'session.json',state)
            self.p.event(self.directory,'operator_parameter_request',updates=updates,registry_modified=False)

    def supersede_pending(self):
        """An explicit new user command preserves the previous unreviewed attempt."""
        from .storage import SessionLock
        with SessionLock(self.directory):
            self.p.require_no_uncertain_tasks(self.directory)
            state=self.p.state(self.directory)
            for item in state['attempts']:
                if item['status']=='pending_review':
                    item['status']='superseded_by_user_request'
                    self.p.event(self.directory,'measurement_retained_without_acceptance',attempt=item['index'])
            self.p.save(self.directory/'session.json',state)

    def run(self,tool,scan=None):
        if getattr(self,'should_stop',lambda:False)():raise InterruptedError('Stop requested before next experiment')
        result=super().run(tool,scan)
        callback=getattr(self,'on_result',None)
        if callback:callback(self)
        return result

    def propose(self,policy=None):
        label=super().propose(policy)
        callback=getattr(self,'on_decision',None)
        if callback:callback(label,policy)
        return label

    def accept_model(self):
        label=super().accept_model()
        self.clear_reviewed_overrides(label)
        return label

    def human_review(self,path):
        label=super().human_review(path)
        self.clear_reviewed_overrides(label)
        return label

    def clear_reviewed_overrides(self,label):
        path=self.directory/'parameter_overrides.json'
        old=self.p.read(path) if path.exists() else {}
        for key in label['calibrated_parameters']:old.pop(key,None)
        self.p.save(path,old)


def create_native_session(root,home,folder,qubit,generate_training=False,*,interface=None):
    from qcal_control.backend_lqcs import LQCSBackend
    root=Path(root);p=load_pipeline(root)
    interface=interface if interface is not None else p.read(root/'configs/lq-interface.json')
    backend=LQCSBackend(root,interface)
    devices,wiring=backend.snapshot([qubit])
    q=devices[qubit]
    config=copy.deepcopy(p.read(root/'configs/local_agent.json'))
    lab=p.read(root/'configs/lab_config.json')
    if (lab['sample_path'] != interface['sample_path'] or lab['device_id'] != interface['device_id']
            or config['sample_path'] != interface['sample_path'] or config['device_id'] != interface['device_id']):
        raise ValueError('请先为当前样品配置 lab_config.json 和 local_agent.json 的实验参数范围')
    fc,fr=q['f10']*1e9,q['fread']*1e9
    config.update(qubit_id=qubit,device_id=interface['device_id'],sample_path=interface['sample_path'],
                  generate_training=generate_training,calibration_mode='interactive',decision_source='model',
                  spectroscopy_variant='gaussian_pi',ramsey_phase_probe=True)
    limits=config['parameter_limits']
    limits['drive_frequency_hz']=lab.get('adaptive_drive_search_limits_hz',{}).get(qubit,[fc-500e6,fc+500e6])
    limits['readout_frequency_hz']=[fr-50e6,fr+50e6]
    amp=min(3.2,max(1.8,q['PiGate']['amp']*2.2,q['PiHalf']['amp']*2.2))
    limits['pi_amplitude']=[0,amp];limits['pi_over_2_amplitude']=[0,amp]
    config['initial_drive_search_bounds_hz']=[fc-500e6,fc+500e6]
    config['default_scans']['sq.spectroscopy'].update(frequency_center_hz=fc,frequency_span_hz=1e9,frequency_points=201)
    config['default_scans']['sq.s21'].update(frequency_span_hz=40e6,frequency_points=101)
    config['default_scans']['sq.piamp'].update(amplitude_max=amp,amplitude_points=41)
    config['default_scans']['sq.ramsey_df']['delay_points']=33
    config['default_scans']['sq.s21_df']['frequency_points']=41
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    directory=Path(folder)/(interface['device_id']+'-'+qubit+'-'+stamp)
    directory.mkdir(parents=True,exist_ok=False)
    state=p.state(directory);state['identity']=[interface['device_id'],qubit,directory.name]
    p.save(directory/'session.json',state);p.save(directory/'agent_config.json',config)
    p.save(directory/'hardware_snapshot.json',dict(registry_snapshot=list(devices.values()),wiring=wiring,
        original_config=list(devices),sample_path=interface['sample_path'],captured_at=p.now(),
        source='initial readonly native snapshot; unmeasured seeds'))
    p.save(directory/'session_origin.json',dict(backend='local_lqcs',synthetic=False,generate_training=generate_training))
    from .stage_skills import pin_skills
    pin_skills(root,directory)
    return InteractiveLabAgent(root,home,directory)
