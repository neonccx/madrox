"""Single source of truth for the real-device single-qubit workflow.

Stages are not tools: initial IQ and validation IQ require different batches.
Execution coverage, provisional use and independent certification are distinct.
The synthetic backend deliberately retains its separate legacy contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy

WORKFLOW_VERSION = 'single-qubit-v1'
LOCAL_WORKFLOW_VERSION = 'single-qubit-v2'


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    tool: str
    description: str


ROUTE = (
    StageSpec('readout_search', 'sq.s21', '读出谐振搜索'),
    StageSpec('bias_map', 'sq.s21_zpa2d', '读出窗口ZPA二维扫描'),
    StageSpec('drive_search', 'sq.spectroscopy', '驱动能谱'),
    StageSpec('iq_initial', 'sq.iqraw', '初始名义0/1 IQ'),
    StageSpec('pi_calibration', 'sq.piamp', 'π幅度校准'),
    StageSpec('drive_refinement', 'sq.ramsey_df', 'Ramsey表征及有条件的频率精调'),
    StageSpec('readout_refinement', 'sq.s21_df', '双态读出频率精调'),
    StageSpec('iq_validation', 'sq.iqraw', '新批次独立IQ复测'),
    StageSpec('relaxation', 'sq.t1', 'T1表征'),
    StageSpec('echo_coherence', 'sq.t2_echo', 'Echo T2表征'),
)
OPTIONAL_TOOLS = ('sq.s21_power2d', 'sq.xeb')
ROUTE_V2 = (
    *ROUTE[:4],
    StageSpec('readout_refinement', 'sq.s21_df', '先优化双态读出频率'),
    StageSpec('pi_calibration', 'sq.piamp', 'π幅度校准'),
    StageSpec('pi_half_calibration', 'sq.piamp', '双π/2序列独立校准π/2幅度'),
    StageSpec('drive_refinement', 'sq.ramsey_df', '短时窗Ramsey有符号频率精调'),
    StageSpec('iq_validation', 'sq.iqraw', '最新参数下独立IQ'),
    StageSpec('relaxation', 'sq.t1', 'T1表征'),
    StageSpec('ramsey_coherence', 'sq.ramsey_df', '单独测量Ramsey T2*'),
    StageSpec('echo_coherence', 'sq.t2_echo', 'Echo T2表征'),
)
def new_local_route():
    """New sessions only; old v2 sessions retain their original route."""
    result=RouteState(LOCAL_WORKFLOW_VERSION)
    order=('readout_search','bias_map','drive_search','iq_initial',
           'pi_calibration','pi_half_calibration','drive_refinement','readout_refinement',
           'iq_validation','relaxation','ramsey_coherence','echo_coherence')
    by_id={stage.stage_id:stage for stage in result.route}
    result.route=tuple(by_id[key] for key in order)
    result.execution_order_reason='2026-10-26 operator preference: initial IQ, pi and pi/2, Ramsey frequency correction, then paired readout optimization and fresh independent IQ; avoid redundant scans'
    return result

EXTENSIONS = (
    dict(stage_id='readout_power', name='读出功率扫描 powershift', trigger='读出响应或IQ分离不足',
         backend_ready=False, reason='需接入ReadIn.power扫描及独立功率边界；不能套用示例dBm'),
    dict(stage_id='spectrum_bias', name='二维驱动能谱 spectrum2d', trigger='多个有效峰均无法形成可用IQ',
         backend_ready=False, reason='需明确驱动期间偏置映射与范围，不能将读出窗口ZPA当作持续偏置'),
    dict(stage_id='pulse_error_amplification', name='重复门优化幅度及DRAG alpha', trigger='Rabi/Ramsey已可用但制备或门误差仍明显',
         backend_ready=False, reason='需验证重复门序列、alpha单位与拟合，再启用'),
    dict(stage_id='timing_shape', name='TimingXYZ与PulseShape', trigger='频率、幅度和读出优化后仍有系统异常',
         backend_ready=False, reason='需接入时序/波形映射与硬件范围'),
    dict(stage_id='t1_bias', name='T1随偏置变化', trigger='需要比较多个工作点的寿命',
         backend_ready=False, reason='需明确偏置作用域；每个工作点重新验证制备和读出'),
    dict(stage_id='gate_benchmark', name='XEB或其他门基准', trigger='需要独立门质量验证',
         backend_ready=False, reason='本地序列及基准解释尚未验证，不能以IQ判别率代替门保真度'),
)
# Extensions have a separate versioned local contract, preserving the cloud and
# historical session schemas below. Availability does not certify device results.
EXTENSIONS=tuple(dict(item,backend_ready=True,reason='本地原生序列已接入；需要显式范围与测后判断，未宣称真机验收') for item in EXTENSIONS)
CLOUD_TOOLS = tuple(dict.fromkeys(stage.tool for stage in ROUTE)) + OPTIONAL_TOOLS
FREQUENCY_KEYS = {'frequency_center_hz', 'frequency_span_hz', 'frequency_points'}
CLOUD_SCAN_KEYS = {
    'sq.s21': FREQUENCY_KEYS, 'sq.s21_df': FREQUENCY_KEYS,
    'sq.s21_zpa2d': FREQUENCY_KEYS | {'zpa_center', 'zpa_span', 'zpa_points'},
    'sq.s21_power2d': FREQUENCY_KEYS | {'amplitude_values'},
    'sq.spectroscopy': FREQUENCY_KEYS | {'reuse_source_step'},
    'sq.iqraw': set(), 'sq.piamp': {'amplitude_min', 'amplitude_max', 'amplitude_points'},
    'sq.ramsey_df': {'delay_max_us', 'delay_points', 'programmed_detuning_mhz'},
    'sq.t1': {'delay_max_us', 'delay_points'}, 'sq.t2_echo': {'delay_max_us', 'delay_points'},
    'sq.xeb': {'max_depth', 'depth_points', 'circuits_per_depth', 'seed'},
}


def route_rejection_message(result, label, parameters_before, stage_id, tool):
    """Actionable route-order rejection: concrete old→new values plus the exact
    field edit. A bare conclusion without numbers left the served model
    repeating the same proposal five times."""
    required = result.context()['next_experiment']
    details = []
    updates = label.get('calibrated_parameters', {}) if isinstance(label, dict) else {}
    for key, value in sorted(updates.items()):
        before = parameters_before.get(key)
        if before == value:
            continue
        if isinstance(before, (int, float)) and isinstance(value, (int, float)):
            details.append('%s 由 %s 改为 %s（Δ=%s）' % (key, before, value, abs(value - before)))
        else:
            details.append('%s 由 %s 改为 %s' % (key, before, value))
    if stage_id == 'drive_refinement' and 'drive_frequency_hz' in updates:
        before = parameters_before.get('drive_frequency_hz')
        value = updates['drive_frequency_hz']
        if (isinstance(before, (int, float)) and isinstance(value, (int, float))
                and before != value and abs(value - before) >= 500000):
            details.append('drive_frequency_hz 校正量 %s Hz ≥ 500000 Hz 保留阈值，'
                           'pi_calibration 与 pi_half_calibration 均失效，π/π2 幅度须在新频率下重测'
                           % abs(value - before))
    stale = result.context()['stale_stage_ids']
    if stale:
        details.append('当前失效阶段：' + ','.join(stale))
    message = '下一实验跳过必做阶段；参数更新后应先执行' + required
    if details:
        message += '；' + '；'.join(details)
    message += ('；请将 next_experiment 的 %s 改成 %s，并把 next_experiment_parameters 改为 {}，'
                '其余字段保留后重新提交' % (tool, required))
    return message


class RouteState:
    """Serializable milestone ledger; no hardware, fit thresholds or model calls."""
    def __init__(self, version=WORKFLOW_VERSION):
        if version not in {WORKFLOW_VERSION, LOCAL_WORKFLOW_VERSION}:raise ValueError('未知路线版本')
        self.version=version
        self.route=ROUTE_V2 if version==LOCAL_WORKFLOW_VERSION else ROUTE
        self.stages = {}
        self.used_batches = []
        self.parameter_revision = 0

    @classmethod
    def from_dict(cls, value):
        if value.get('workflow_version') not in {WORKFLOW_VERSION, LOCAL_WORKFLOW_VERSION}:
            raise ValueError('旧会话不能自动转换为新路线；请新建会话')
        result = cls(value['workflow_version'])
        if 'execution_order' in value:
            order=value['execution_order']
            canonical=[stage.stage_id for stage in result.route]
            if (not isinstance(order,list) or len(order)!=len(canonical)
                    or set(order)!=set(canonical) or order[:4]!=canonical[:4]
                    or not isinstance(value.get('execution_order_reason'),str)
                    or not value['execution_order_reason'].strip()):
                raise ValueError('Explicit session order must preserve all stages and initial prerequisites')
            by_id={stage.stage_id:stage for stage in result.route}
            result.route=tuple(by_id[key] for key in order)
            result.execution_order_reason=value['execution_order_reason']
        result.stages = copy.deepcopy(value['stages'])
        result.used_batches = list(value['used_batches'])
        result.parameter_revision = value['parameter_revision']
        return result

    def to_dict(self):
        value={'workflow_version': self.version, 'stages': copy.deepcopy(self.stages),
                'used_batches': list(self.used_batches), 'parameter_revision': self.parameter_revision}
        if hasattr(self,'execution_order_reason'):
            value.update(execution_order=[stage.stage_id for stage in self.route],
                         execution_order_reason=self.execution_order_reason)
        return value

    def next_stage(self):
        return next((stage for stage in self.route if self.stages.get(stage.stage_id, {}).get('status')
                     not in {'usable', 'reported_unresolved'}), None)

    def stage_for(self, tool):
        """Resolve a tool only at the next stage or an explicit earlier rollback."""
        next_stage = self.next_stage()
        if next_stage and next_stage.tool == tool:
            return next_stage
        matches = [stage for stage in self.route if stage.tool == tool and stage.stage_id in self.stages
                   and (next_stage is None or self.route.index(stage)<self.route.index(next_stage))]
        if len(matches) == 1:
            return matches[0]
        if self.version==LOCAL_WORKFLOW_VERSION and tool=='sq.iqraw' and matches:
            # A diagnostic IQ after validation belongs to the latest IQ stage,
            # never to the original initial-IQ batch or its old parameter state.
            return matches[-1]
        raise ValueError('下一实验跳过必做阶段或阶段身份不明确；请按workflow.next_stage继续')

    def record_attempt(self, stage_id, batch_id, *, accepted, reused_measurement=False):
        stage = next((stage for stage in self.route if stage.stage_id == stage_id), None)
        if stage is None or self.stage_for(stage.tool).stage_id != stage_id:
            raise ValueError('不能跳过必做阶段')
        if reused_measurement:
            if stage_id!='drive_search' or batch_id not in self.used_batches:
                raise ValueError('Only an already recorded spectroscopy batch can be reviewed without acquisition')
        elif batch_id in self.used_batches:
            raise ValueError('同一采集批次不能重复计入阶段，IQ复测必须重新采集')
        if not reused_measurement:self.used_batches.append(batch_id)
        self.stages[stage_id] = {'status': 'usable' if accepted else 'reported_unresolved',
                                'batch_id': batch_id, 'parameter_revision': self.parameter_revision}

    def invalidate(self, changed_parameters, zpa_scope='readout_window'):
        changed = set(changed_parameters)
        if not changed:
            return
        self.parameter_revision += 1
        affected = set()
        if 'z_bias' in changed:
            affected.update(stage.stage_id for stage in self.route[2:] if zpa_scope != 'readout_window')
            affected.update({'readout_refinement', 'iq_initial', 'iq_validation', 'pi_calibration',
                             'drive_refinement', 'relaxation', 'echo_coherence'})
            if self.version==LOCAL_WORKFLOW_VERSION:affected.update({'pi_half_calibration','ramsey_coherence'})
        if changed & {'drive_frequency_hz', 'pi_amplitude', 'pi_over_2_amplitude'}:
            affected.update({'drive_refinement', 'readout_refinement', 'iq_validation', 'relaxation', 'echo_coherence'})
            if 'drive_frequency_hz' in changed:
                affected.add('pi_calibration')
            if self.version==LOCAL_WORKFLOW_VERSION:
                affected.update({'pi_half_calibration','ramsey_coherence'})
                # Readout optimization is a seed for gate tuning, not a loop.
                affected.discard('readout_refinement')
        if changed & {'readout_frequency_hz', 'readout_amplitude', 'readout_length_ns', 'integration_weights'}:
            affected.add('iq_validation')
            # Cloud population experiments carry their own fresh 0/1 reference.
            # Earlier estimates remain historical evidence, not a certificate at
            # the new readout setting. Do not create an endless pi/df/pi loop.
            for stage_id in {'iq_initial', 'pi_calibration', 'pi_half_calibration', 'drive_refinement', 'ramsey_coherence', 'relaxation', 'echo_coherence'} & self.stages.keys():
                self.stages[stage_id]['comparability'] = 'requires_review'
        for stage_id in affected & self.stages.keys():
            self.stages[stage_id]['status'] = 'stale'

    def context(self):
        stage = self.next_stage()
        result={'workflow_version': self.version,
                'parameter_revision': self.parameter_revision,
                'next_stage_id': stage.stage_id if stage else None,
                'next_experiment': stage.tool if stage else 'FINISH',
                'route': [vars(item) for item in self.route], 'optional_experiments': list(OPTIONAL_TOOLS),
                'completed_stage_ids': [key for key, value in self.stages.items() if value['status'] == 'usable'],
                'unresolved_stage_ids': [key for key, value in self.stages.items() if value['status'] == 'reported_unresolved'],
                'stale_stage_ids': [key for key, value in self.stages.items() if value['status'] == 'stale'],
                'comparability_review_stage_ids': [key for key, value in self.stages.items() if value.get('comparability') == 'requires_review'],
                'workflow_executed': stage is None, 'calibration_verified': False,
                'final_acceptance': {'enabled': False},
                'meaning': '阶段覆盖不等于物理校准成功；未解决项、暂用值、SPAM和偏置作用域必须保留'}
        if self.version==LOCAL_WORKFLOW_VERSION:
            result['conditional_extensions']=copy.deepcopy(list(EXTENSIONS))
        return result

    def after_review(self, stage_id, batch_id, label, parameters_before, *, zpa_scope='readout_window', reused_measurement=False, check_next_stage=True):
        """Validate a proposed transition on a copy, before any label is saved.

        check_next_stage=False lets the controller compute the required next
        experiment after a repeated route-order rejection without raising."""
        result = copy.deepcopy(self)
        action = label['next_action']
        if stage_id and action != 'discard_record':
            result.record_attempt(stage_id, batch_id, accepted=label['calibration_success'],reused_measurement=reused_measurement)
        changed = {key for key, value in label['calibrated_parameters'].items()
                   if parameters_before.get(key) != value}
        result.invalidate(changed, zpa_scope)
        if stage_id in {'iq_initial','iq_validation'} and not label['calibration_success'] and changed and label['next_experiment']=='sq.iqraw':
            # The failed IQ remains failed. Only the next cached spectral trial
            # is selected; no spectrum/initial-IQ gate is falsely accepted.
            if 'iq_initial' in result.stages:result.stages['iq_initial']['status']='stale'
        if self.version==LOCAL_WORKFLOW_VERSION and label['calibration_success']:
            if stage_id=='pi_half_calibration':
                result.stages[stage_id]['status']='usable'
            if stage_id=='drive_refinement' and 'drive_frequency_hz' in changed:
                correction=abs(label['calibrated_parameters']['drive_frequency_hz']-parameters_before['drive_frequency_hz'])
                if correction<500000 and self.stages.get('pi_half_calibration',{}).get('status')=='usable':
                    result.stages['pi_half_calibration']=copy.deepcopy(self.stages['pi_half_calibration'])
        if stage_id=='ramsey_coherence' and changed-{'t2_star_us'}:
            raise ValueError('T2*表征阶段不同时修频或改门参数；先回退频率校准')
        if (stage_id=='drive_refinement' and label['calibration_success'] and 'drive_frequency_hz' in changed):
            # A measured Ramsey correction completes this refinement. Small
            # corrections preserve the preceding Rabi calibration; downstream
            # readout/IQ/lifetimes still require acquisition at the new setting.
            result.stages[stage_id]['status']='usable'
            correction=abs(label['calibrated_parameters']['drive_frequency_hz']-parameters_before['drive_frequency_hz'])
            previous_pi=self.stages.get('pi_calibration',{})
            if correction<500000 and previous_pi.get('status')=='usable':
                result.stages['pi_calibration']=copy.deepcopy(previous_pi)
        if stage_id and action != 'discard_record':
            # Never restore a validation batch invalidated by new settings.
            # Acquisition revision stays unchanged; output revision is separate.
            result.stages[stage_id]['output_parameter_revision'] = result.parameter_revision
            if action in {'repeat_same', 'repeat_modified', 'escalate_human'}:
                result.stages[stage_id]['status'] = 'stale'
        tool = label['next_experiment']
        if action == 'finish' and result.next_stage() is not None:
            raise ValueError('必做阶段尚未覆盖或已过期，不能FINISH')
        if check_next_stage and tool in CLOUD_TOOLS and tool not in OPTIONAL_TOOLS:
            try:
                result.stage_for(tool)
            except ValueError as exc:
                raise ValueError(route_rejection_message(result, label, parameters_before, stage_id, tool)) from exc
        return result
