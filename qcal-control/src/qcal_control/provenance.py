"""Classify declared acquisition provenance consistently at evidence boundaries."""


def acquisition_origin(plan, state, interface):
    declarations=[]
    for item in (plan,state,interface):
        if isinstance(item,dict):
            declarations.append(item)
            if isinstance(item.get('metadata'),dict):declarations.append(item['metadata'])
    for item in declarations:
        if item.get('synthetic') is True or item.get('simulated') is True:return 'synthetic'
        for key in ('backend','source','source_kind','data_origin'):
            marker=str(item.get(key,'')).strip().lower().replace('-','_')
            if marker.startswith(('synthetic','simulat','mock','offline_example')) or marker in ('test','test_fixture'):
                return 'synthetic'
    if any(item.get('compile_only') is True or item.get('offline_snapshot') is True for item in declarations):
        return 'unknown'
    records=state.get('records',[])
    native=records and all(isinstance(r.get('analysis',{}).get('native_task_id'),str) and
                           r['analysis']['native_task_id'].strip() for r in records)
    task=state.get('terminal_task') or state.get('inflight') or {}
    native=native or bool(task.get('task_id'))
    return 'real' if interface.get('backend')=='lqcs' and native else 'unknown'
