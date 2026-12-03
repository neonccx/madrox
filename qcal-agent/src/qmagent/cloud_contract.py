"""Physical-device decision schema shared by collection and serving.

The six answer fields match the simulator protocol, but physical amplitude and
scan names must not be validated against synthetic device bounds.
"""
import copy
import json
import math
from .full_route import CLOUD_TOOLS, CLOUD_SCAN_KEYS
from .training_contract import DECISION_SCHEMA, DECISION_TOOL_NAME, LABEL_KEYS, NEXT_ACTIONS

PARAMETERS = {'drive_frequency_hz', 'readout_frequency_hz', 'pi_amplitude',
              'pi_over_2_amplitude', 'readout_amplitude', 'z_bias', 't1_us', 't2_star_us', 't2_echo_us'}
INTEGER_FIELDS = {'frequency_points', 'zpa_points', 'amplitude_points', 'delay_points',
                  'max_depth', 'depth_points', 'circuits_per_depth', 'seed','reuse_source_step'}

# Exact SQ scan fields observed in the formal fine-tuning data. Fields that
# exist only in the online controller contract remain controller-owned.
TRAINING_SCAN_FIELDS = frozenset({
    'amplitude_max', 'amplitude_min', 'amplitude_points',
    'delay_max_us', 'delay_points', 'frequency_center_hz',
    'frequency_points', 'frequency_span_hz', 'programmed_detuning_mhz',
    'zpa_center', 'zpa_points', 'zpa_span',
})
CONTROLLER_OWNED_SCAN_FIELDS = frozenset(
    set().union(*CLOUD_SCAN_KEYS.values()) - TRAINING_SCAN_FIELDS
)


def model_scan_keys():
    return {
        tool: frozenset(keys) & TRAINING_SCAN_FIELDS
        for tool, keys in CLOUD_SCAN_KEYS.items()
    }


def normalize_served_cloud_label(label):
    if not isinstance(label, dict) or not isinstance(label.get('next_experiment_parameters'), dict):
        return label
    normalized = copy.deepcopy(label)
    for key in CONTROLLER_OWNED_SCAN_FIELDS:
        normalized['next_experiment_parameters'].pop(key, None)
    return normalized


def cloud_decision_tools():
    schema = copy.deepcopy(DECISION_SCHEMA)
    properties = schema['properties']
    properties['calibrated_parameters']['properties'] = {key: {'type': 'number'} for key in sorted(PARAMETERS)}
    properties['next_experiment']['enum'] = [*CLOUD_TOOLS, 'FINISH', 'ESCALATE_HARDWARE_REVIEW']
    scan_properties = {key: {'type': 'integer' if key in INTEGER_FIELDS else 'number'}
                       for keys in CLOUD_SCAN_KEYS.values() for key in sorted(keys)}
    scan_properties['amplitude_values'] = {'type': 'array', 'items': {'type': 'number'}}
    for key, spec in scan_properties.items():
        owners = sorted(tool for tool, keys in CLOUD_SCAN_KEYS.items() if key in keys)
        spec['description'] = 'Use only when next_experiment is ' + ', '.join(owners) + '; otherwise omit.'
    properties['next_experiment_parameters'] = {'type': 'object', 'properties': scan_properties, 'additionalProperties': False}
    return [{'type': 'function', 'function': {'name': DECISION_TOOL_NAME, 'parameters': schema, 'strict': False}}]


def served_cloud_decision_tools():
    """Exact four-field tool contract exported for the deployed calibration model."""
    tools = copy.deepcopy(cloud_decision_tools())
    function = tools[0]['function']
    function['description'] = 'Submit evidence review and the next actually executed calibration experiment.'
    schema = function['parameters']
    for key in ('calibration_reason', 'next_action'):
        schema['properties'].pop(key)
    schema['properties']['next_experiment']['enum'] = [
        *CLOUD_TOOLS,
        'ESCALATE_HARDWARE_REVIEW',
        'FINISH',
    ]
    scan_properties = schema['properties']['next_experiment_parameters']['properties']
    for key in CONTROLLER_OWNED_SCAN_FIELDS:
        scan_properties.pop(key, None)
    schema['required'] = [
        'calibrated_parameters', 'calibration_success',
        'next_experiment', 'next_experiment_parameters',
    ]
    return tools



def is_supported_cloud_tools(tools):
    """Accept the exact current schema or its pre-saved-spectrum revision only."""
    current=cloud_decision_tools()
    if tools==current:return True
    legacy=copy.deepcopy(current)
    legacy[0]['function']['parameters']['properties']['next_experiment_parameters']['properties'].pop('reuse_source_step')
    return tools==legacy


def validate_cloud_label(label, current_experiment):
    if not isinstance(label, dict) or set(label) != LABEL_KEYS:
        raise ValueError('决策必须包含全部六个协议字段')
    if type(label['calibration_success']) is not bool:
        raise ValueError('calibration_success必须为布尔值')
    if not isinstance(label['calibration_reason'], str) or not label['calibration_reason'].strip():
        raise ValueError('判断原因不能为空')
    action, tool = label['next_action'], label['next_experiment']
    if not isinstance(action, str) or action not in NEXT_ACTIONS or not isinstance(tool, str):
        raise ValueError('下一动作无效')
    updates, scan = label['calibrated_parameters'], label['next_experiment_parameters']
    if not isinstance(updates, dict) or not isinstance(scan, dict):
        raise ValueError('参数必须是对象')
    invalid_updates = set(updates) - PARAMETERS
    allowed_scan = CLOUD_SCAN_KEYS.get(tool, set())
    invalid_scan = set(scan) - allowed_scan
    if invalid_updates or invalid_scan:
        raise ValueError('未注册的物理参数或扫描字段: '
            f'next_experiment={tool}; invalid calibrated_parameters={sorted(invalid_updates)}; '
            f'invalid next_experiment_parameters={sorted(invalid_scan)}; '
            f'allowed scan keys={sorted(allowed_scan)}; '
            f'allowed calibrated_parameters={sorted(PARAMETERS)}. '
            'Remove inapplicable fields; use {} for default scan. No experiment was submitted.')
    if 'reuse_source_step' in scan and (set(scan)!={'reuse_source_step'} or type(scan['reuse_source_step']) is not int or scan['reuse_source_step']<1):
        raise ValueError('Saved-spectrum review requires only a positive integer reuse_source_step')
    for key, value in updates.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('参数必须为有限数值')
    for key, value in scan.items():
        if key == 'amplitude_values' and not isinstance(value, list):
            raise ValueError('amplitude_values必须是幅度数组')
        values = value if key == 'amplitude_values' and isinstance(value, list) else [value]
        if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError('扫描参数必须为有限数值或幅度列表')
        if key in INTEGER_FIELDS and type(value) is not int:
            raise ValueError('采点数量必须为整数')
    if action == 'finish':
        expected = 'FINISH'
    elif action in {'escalate_human', 'discard_record'}:
        expected = 'ESCALATE_HARDWARE_REVIEW'
    else:
        expected = tool if tool in CLOUD_TOOLS else None
    if expected is None or tool != expected:
        raise ValueError('动作与实验不一致')
    if action in {'repeat_same', 'repeat_modified'} and tool != current_experiment:
        raise ValueError('重测必须指向当前实验')
    # A failed IQ may re-test a measured candidate either as 'continue' or as
    # 'repeat_modified' (re-measure the same IQ with the new candidate value).
    cached_candidate_trial = (not label['calibration_success'] and action in ('continue','repeat_modified')
        and bool(updates) and set(updates)<={'drive_frequency_hz','readout_frequency_hz','z_bias','pi_amplitude','pi_over_2_amplitude'})
    if (not label['calibration_success'] or action == 'discard_record') and updates and not cached_candidate_trial:
        raise ValueError('失败或丢弃记录不能提交参数更新；唯一例外是失败IQ选择已有谱f10或恢复已测最好工作点，并新采IQ；执行器仍须核对实测来源')
    if tool not in CLOUD_TOOLS and scan:
        raise ValueError('终止动作不能带扫描参数')


def cloud_assistant_decision(label, current_experiment, call_id='call_calibration'):
    validate_cloud_label(label, current_experiment)
    return {'role': 'assistant', 'tool_calls': [{'id': call_id, 'type': 'function',
            'function': {'name': DECISION_TOOL_NAME, 'arguments': json.dumps(label, ensure_ascii=False, allow_nan=False)}}]}
