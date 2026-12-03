"""Explicit saved-spectrum review; never an independent hardware measurement."""
import copy

def is_review(observation):
    return observation.get('metadata',{}).get('saved_spectrum_review',{}).get('new_measurement') is False

def validate_source(agent,index,parameters=None):
    if type(index) is not int or index<1:raise ValueError('reuse_source_step must be a positive step index')
    s=agent.current();st=agent.p.state(s)
    if index in st.get('invalid_context_step_indices',[]):raise ValueError('Saved source has an invalid measured reference context; fresh corrected acquisition required')
    item=next((a for a in st['attempts'] if a['index']==index),None)
    if not item or item['tool']!='sq.spectroscopy' or item['status']!='reviewed':raise ValueError('Source must be a reviewed spectroscopy step in this session')
    obs=agent.p.read(s/item['path']/'observation.json')
    if is_review(obs):raise ValueError('Reuse the original measured spectrum, not a review of a review')
    if not obs.get('acquisition_coverage',{}).get('complete'):raise ValueError('Cannot reuse incomplete spectroscopy')
    if parameters is None:
        snapshot=agent.seed_snapshot(s)
        q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==agent.config['qubit_id'])
        parameters=dict(z_bias=q['ReadIn']['zpa'],readout_frequency_hz=q['fread']*1e9)
    from .spectral_trials import same_workpoint
    if not same_workpoint(obs['current_parameters'],parameters):raise ValueError('Saved spectrum workpoint differs; acquire a new spectrum')
    return item,obs

def ingest_review(agent,index):
    from .storage import SessionLock
    s=agent.current()
    with SessionLock(agent.root),SessionLock(s):
        agent.p.require_no_uncertain_tasks(s)
        st=agent.p.state(s)
        if any(a['status']=='pending_review' for a in st['attempts']):raise ValueError('Review pending acquisition first')
        if len(st['attempts'])>=agent.config['max_experiments']:raise ValueError('Decision/experiment budget exhausted')
        item,original=validate_source(agent,index)
        obs=copy.deepcopy(original)
        obs['metadata']['saved_spectrum_review']=dict(new_measurement=False,source_step_index=index,
            source_observation_sha256=agent.p.sha256_json(original),source_path=item['path'])
        folder=agent.p.ingest(s,obs)
        st=agent.p.state(s);st['attempts'][-1].update(new_measurement=False,source_step_index=index)
        agent.p.save(s/'session.json',st)
        agent.p.event(s,'saved_spectrum_review',new_measurement=False,source_step_index=index,step_index=st['attempts'][-1]['index'])
        print('SAVED_SPECTRUM_REVIEW source='+str(index)+'; no hardware task submitted',flush=True)
        return folder
