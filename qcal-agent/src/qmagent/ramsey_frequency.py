"""Signed frequency inference from measured drive and phase-ramp contrasts."""
import math

def infer_convention(probes):
    """Three fits: baseline, changed phase ramp, changed drive at that ramp."""
    if len(probes)!=3:raise ValueError('Three Ramsey probes required')
    a,b,c=probes
    for p in probes:
        if not all(math.isfinite(p[k]) for k in ('drive_hz','program_mhz','rotation_mhz','error_mhz','r2')):
            raise ValueError('Non-finite Ramsey evidence')
        if not 0<p['error_mhz']<=.06 or p['r2']<.75:
            raise ValueError('Ramsey rotation uncertainty or contrast inadequate')
    if abs(a['drive_hz']-b['drive_hz'])>1 or abs(b['program_mhz']-c['program_mhz'])>1e-12:
        raise ValueError('Contrasts must isolate program and drive changes')
    dp=b['program_mhz']-a['program_mhz'];df=(c['drive_hz']-b['drive_hz'])/1e6
    if abs(dp)<.2 or abs(df)<.1:raise ValueError('Frequency contrasts too small')
    sp=(b['rotation_mhz']-a['rotation_mhz'])/dp
    sf=(c['rotation_mhz']-b['rotation_mhz'])/df
    ep=math.hypot(a['error_mhz'],b['error_mhz'])/abs(dp)
    ef=math.hypot(b['error_mhz'],c['error_mhz'])/abs(df)
    if any(abs(s)<3*e or abs(abs(s)-1)>.30 for s,e in [(sp,ep),(sf,ef)]):
        raise ValueError('Measured frequency slopes do not identify unit signed convention')
    sd=1 if sf>0 else -1;sr=1 if sp>0 else -1
    estimates=[p['drive_hz']-(p['rotation_mhz']-sr*p['program_mhz'])/sd*1e6 for p in probes]
    weights=[1/(p['error_mhz']*1e6)**2 for p in probes]
    centre=sum(f*w for f,w in zip(estimates,weights))/sum(weights)
    error=math.sqrt(1/sum(weights))
    if max(abs(f-centre) for f in estimates)>max(5*max(p['error_mhz'] for p in probes)*1e6,50000):
        raise ValueError('Probe centres disagree; possible drift or wrong model')
    return dict(validated=True,drive_slope_sign=sd,program_slope_sign=sr,
        measured_drive_slope=sf,measured_program_slope=sp,
        drive_slope_standard_error=ef,program_slope_standard_error=ep,
        drive_frequency_hz=centre,frequency_standard_error_hz=error,
        per_probe_frequency_hz=estimates,
        meaning='Local frequency/phase convention measured in this batch; systematic errors excluded')


def apply_convention(result,drive_hz,program_mhz,convention):
    fit=result['fit_result'];r=fit['observed_rotation_mhz'];error=fit['rotation_standard_error_mhz']
    sf=convention['drive_slope_sign'];sp=convention['program_slope_sign']
    valid=bool(sf in (-1,1) and sp in (-1,1) and result.get('response_detected')
        and result.get('quality',{}).get('fit_r2',0)>=.75 and math.isfinite(error) and 0<error<=.06)
    if not valid:return
    correction=-(r-sp*program_mhz)/sf*1e6
    fit.update(drive_frequency_hz=drive_hz+correction,frequency_correction_hz=correction,
               frequency_standard_error_hz=error*1e6)
    result['frequency_refinement']=dict(validated=True,drive_slope_sign=sf,program_slope_sign=sp,
        evidence=convention.get('evidence','three measured Ramsey contrasts'),
        frequency_standard_error_hz=error*1e6)
    result['quality']['reason']='使用本session已测的驱动/程序相位方向，频率误差与衰减覆盖分别判断'
