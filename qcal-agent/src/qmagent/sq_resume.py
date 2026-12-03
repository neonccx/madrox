"""Bounded resumption of saved decisions and the explicit signed Ramsey grid."""
from collections import Counter
from pathlib import Path


def acquisition_call_budget(attempts,config,tool,stage_id):
    """Prospectively reserve only the distinct independent-IQ validation stage."""
    declared=config.get('stage_call_budgets',{})
    if declared and declared!={'iq_validation':2}:
        raise ValueError('Unsupported prospective stage call budget')
    counted=[a for a in attempts if a['tool']==tool and not a.get('context_correction')]
    if declared and tool=='sq.iqraw' and stage_id=='iq_validation':
        return sum(a.get('stage_id')==stage_id for a in counted),2
    return len(counted),config['max_calls_per_tool']


def resume_saved_work(agent,count,delegate):
    directory=agent.current();agent.p.require_no_uncertain_tasks(directory)
    pending=[a for a in agent.p.state(directory)['attempts'] if a['status']=='pending_review']
    if len(pending)>1:raise ValueError('One saved pending decision required')
    for item in pending:
        observation=agent.p.read(Path(directory)/item['path']/'observation.json')
        c=observation.get('acquisition_coverage',{})
        if (c.get('complete') is not True or c.get('saved_points')!=c.get('expected_points')
                or len(observation.get('cloud_points',[]))!=c.get('expected_points')):
            raise ValueError('Resume requires complete saved data; never automatically reacquire')
    # Reentry after model transport failure is decision-only. Correction setup
    # belongs to its original explicit execution intent and is never repeated.
    return delegate(count)


def compound_budget(plan,config,stage_id):
    base=config['max_points_per_experiment']
    if len(plan['points'])<=base:return base
    declared=config.get('compound_point_budgets',{})
    valid=(declared=={'drive_refinement':402} and stage_id=='drive_refinement'
        and plan.get('tool')=='sq.ramsey_df' and plan.get('scan',{}).get('delay_points')==33
        and len(plan['points'])==402)
    if valid:
        groups={g:[] for g in range(3)}
        for point in plan['points']:
            g=point.get('coordinates',{}).get('ramsey_probe_group')
            if type(g) is not int or g not in groups:valid=False;break
            groups[g].append(point)
        for group in groups.values():
            roles=Counter(point['role'] for point in group)
            signals=[point['coordinates'] for point in group if point['role']=='signal']
            delays={point.get('delay_us') for point in signals};phases={point.get('phase_rad') for point in signals}
            if (roles!=dict(reference_0=1,reference_1=1,signal=132) or len(delays)!=33 or len(phases)!=4
                    or len({(point.get('delay_us'),point.get('phase_rad')) for point in signals})!=132):valid=False
    if not valid:raise ValueError('Ramsey phase probe exceeds point budget; exact prospective 402-point contract required')
    return 402
