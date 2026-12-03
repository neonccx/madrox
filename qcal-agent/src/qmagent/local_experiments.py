"""Local UI experiments, including variants sharing a stable training tool."""
from .full_route import EXTENSIONS

CORE_EXPERIMENTS=(
    ('s21','sq.s21',None,'读出谐振响应'),
    ('zpa2d','sq.s21_zpa2d',None,'读出窗口ZPA二维扫描'),
    ('spectroscopy','sq.spectroscopy',None,'驱动能谱'),
    ('iqraw','sq.iqraw',None,'新批IQ点云与判别'),
    ('s21_df','sq.s21_df',None,'双态读出频率优化'),
    ('piamp','sq.piamp',None,'π幅度校准'),
    ('pi_half','sq.piamp','pi_half_calibration','独立π/2幅度：两个同相PiHalf'),
    ('ramsey','sq.ramsey_df',None,'Ramsey频率校正'),
    ('t1','sq.t1',None,'T1弛豫'),
    ('t2star','sq.ramsey_df','ramsey_coherence','单独Ramsey T2*表征'),
    ('echo','sq.t2_echo',None,'Echo T2表征'),
)
STAGE_REQUESTS={alias:(tool,stage) for token,tool,stage,_ in CORE_EXPERIMENTS if stage
                for alias in (token,('pihalf' if token=='pi_half' else 'ramsey_t2'))}
DEFERRED_ALIASES={
    'powershift':'readout_power','power2d':'readout_power','s21_power2d':'readout_power',
    'spectrum2d':'spectrum_bias','opt_pipulse':'pulse_error_amplification',
    'timingxyz':'timing_shape','pulse_shape':'timing_shape','t1_2d':'t1_bias','xeb':'gate_benchmark',
}

def deferred_experiment(name):
    from .local_extensions import name as extension_name
    if extension_name(name):return None
    key=DEFERRED_ALIASES.get(name.removeprefix('sq.'))
    return next((dict(item) for item in EXTENSIONS if item['stage_id']==key),None)

def experiment_catalog(workflow):
    stages={s['stage_id'] for s in workflow['route']}
    rows=[dict(command=token,tool=tool,stage_id=stage,description=description,
               backend_ready=True,session_supported=stage is None or stage in stages,
               status='已接入' if stage is None or stage in stages else '已接入；当前旧session无此独立阶段')
          for token,tool,stage,description in CORE_EXPERIMENTS]
    for token in ('powershift','spectrum2d','opt_pipulse','timingxyz','pulse_shape','t1_2d','xeb'):
        from .local_extensions import NAMES
        stage=DEFERRED_ALIASES[token]
        rows.append(dict(command=token,tool='local.'+token,stage_id=stage,description=NAMES[token],
                         backend_ready=True,session_supported=True,status='已接入·条件扩展',
                         reason='显式扫描范围；独立扩展记录，不迁移旧路线'))
    return rows
