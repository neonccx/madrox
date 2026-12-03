"""Project skill loading and model-led experiment decisions."""
import hashlib
import json
from pathlib import Path
import copy

SKILL_RELATIVE=Path('qcal-agent/skills/calibration-provisional-retry/SKILL.md')


def load_skill(root,session=None,**selection):
    from .stage_skills import select_skills
    return select_skills(root,session,**selection)['text']


def retry_state(state,item):
    stage=item['stage_id']
    revision=state['route'].get('parameter_revision',0)
    steps={s['step_index']:s for s in state['completed_steps']}
    attempts=[a for a in state['attempts'] if a.get('stage_id')==stage and a['index']<item['index']
              and not a.get('context_correction')
              and a.get('status')=='reviewed' and a.get('parameter_revision',revision)==revision]
    # Count only failures since the most recent accepted stage; a later parameter
    # revision starts a new bounded attempt group when the stored attempt says so.
    failures=0
    for attempt in attempts:
        label=steps.get(attempt['index'],{})
        if label.get('calibration_success'):
            failures=0
        else:
            failures+=1
    return dict(stage_id=stage,prior_failed_attempts=failures,remaining_retries=max(0,1-failures),
                parameter_revision=revision,max_retries=1,scope='current_stage_parameter_revision',
                untried_s21_candidates_are_separate_evaluations=True,
                recommendation_only=True,mandatory=False,decision_authority='model')


def validate_skill_label(state,item,analysis,label,*,current_parameters=None,remaining_decisions=None,remaining_tool_calls=None):
    """Check decision legality; evidence quality and values belong to the model.

    Per-tool write permission is the only parameter gate here. Fit agreement,
    reliability layers and measured-option matching no longer reject a model
    proposal. Route compatibility, declared budgets, numeric limits and stage
    write rules are checked by LocalLabAgent. Retry advice must never replace
    the model's chosen action.
    """
    if analysis.get('acquisition_coverage',{}).get('complete') is False:
        raise ValueError('Incomplete acquisition requires explicit recovery')
    if (analysis.get('reference_context',{}).get('matched') is False
            and (label['calibration_success'] or label['calibrated_parameters'])):
        raise ValueError('Mismatched reference context cannot authorize success or parameter updates')
    if (item['stage_id']=='iq_validation'
            and analysis.get('acceptance',{}).get('passed') is False
            and label['calibration_success']):
        raise ValueError('本批独立IQ最终门限未过，不能改写为通过；可保留参数并报告待确认')
    if label['calibrated_parameters']:
        from .cloud_judgment import model_update_key_violations
        violations=model_update_key_violations(item['tool'],label['calibrated_parameters'])
        if violations:raise ValueError(violations)
    if label.get('next_action') in {'repeat_same','repeat_modified'}:
        # calibration-provisional-retry skill: at most one retry of a failed
        # stage. A third identical submission (same experiment, byte-identical
        # parameters) is enforced as a terminal target failure so the batch can
        # fail fast and move on to the next qubit.
        key=lambda params:json.dumps(params or {},sort_keys=True,ensure_ascii=False)
        proposal=(label.get('next_experiment'),key(label.get('next_experiment_parameters')))
        identical=sum(1 for step in state.get('completed_steps',[])
            if step.get('next_experiment')==proposal[0]
            and key(step.get('next_experiment_parameters'))==proposal[1])
        if identical>=2:
            raise ValueError('同一实验以完全相同参数已提交%d次仍无可用工作点，继续重复不会产生新信息；'
                '本目标按校准失败终止，批次转入下一目标（skill口径：同阶段最多重试1次，请改参数或换候选，'
                '无法前进时保持当前参数并给出明确失败理由）'%identical)


def downgrade_failed_iq_success(analysis,item,label):
    if (item.get('stage_id')!='iq_validation'
            or analysis.get('acceptance',{}).get('passed') is not False
            or not isinstance(label,dict)
            or label.get('calibration_success') is not True
            or label.get('next_action')!='continue'):
        return None
    result=copy.deepcopy(label)
    result['calibration_success']=False
    result['calibrated_parameters']={}
    result['calibration_reason']=(
        result.get('calibration_reason','').rstrip()
        +' Controller preserved the measured IQ failure and continued with the existing workpoint.')
    return result
