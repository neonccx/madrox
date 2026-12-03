"""Deterministic phase/population analysis. Nominal preparation is not ground truth."""
import math
import numpy as np


def joint_population(iq,qubits,discriminators,window=-1):
    if not qubits or len(set(qubits))!=len(qubits):raise ValueError("distinct qubits required")
    bits=[];shape=None
    for q in qubits:
        x=np.asarray(iq[q],dtype=float)
        if x.ndim!=3 or x.shape[2]!=2 or not len(x) or not np.isfinite(x).all():raise ValueError("malformed joint IQ")
        if shape is None:shape=x.shape
        if x.shape!=shape:raise ValueError("joint shot/window count mismatch")
        d=discriminators[q];c0=np.asarray(d["center0"],float);c1=np.asarray(d["center1"],float)
        threshold=float(d["threshold"])
        if c0.shape!=(2,) or c1.shape!=(2,) or not np.isfinite([*c0,*c1,threshold]).all() or not 0<threshold<1:
            raise ValueError("invalid discriminator")
        delta=c0-c1;norm=float(delta@delta)
        if norm<=0 or not np.isfinite(norm):raise ValueError("invalid discriminator")
        u=(x[:,window,:]-c1)@delta/norm
        bits.append((u<float(d["threshold"])).astype(int))
    labels=["".join(str(b[i]) for b in bits) for i in range(shape[0])]
    keys=[format(i,"0"+str(len(qubits))+"b") for i in range(2**len(qubits))]
    return dict(qubit_order=list(qubits),shots=shape[0],window=window,
        counts={k:labels.count(k) for k in keys},probabilities={k:labels.count(k)/shape[0] for k in keys},
        shot_alignment="same native task, sequence index and shot index; independent readout validation pending")


def fit_phase(phases,probabilities,shots=None):
    x=np.asarray(phases,float);y=np.asarray(probabilities,float)
    if x.ndim!=1 or y.ndim!=1 or len(x)<4 or x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("at least four finite phase observations required")
    if np.any((y<0)|(y>1)):raise ValueError("probabilities must be in [0,1]")
    if shots is not None and (isinstance(shots,bool) or not isinstance(shots,(int,float)) or not math.isfinite(shots) or shots<=0):raise ValueError("shots must be positive")
    A=np.column_stack((np.ones(len(x)),np.cos(x),np.sin(x)))
    if np.linalg.matrix_rank(A)<3:raise ValueError("phase axes not identifiable")
    coef=np.linalg.lstsq(A,y,rcond=None)[0];pred=A@coef
    amp=float(np.hypot(coef[1],coef[2]));phase=float(np.arctan2(-coef[2],coef[1]))
    resid=float(np.sqrt(np.mean((pred-y)**2)))
    dof=max(1,len(x)-3);cov=np.linalg.pinv(A.T@A)*float(np.sum((pred-y)**2)/dof)
    if shots is not None:
        noise=float(np.mean(np.clip(pred,0,1)*(1-np.clip(pred,0,1)))/shots)
        cov=np.linalg.pinv(A.T@A)*max(noise,float(np.sum((pred-y)**2)/dof))
    grad=np.array([0.,coef[2],-coef[1]])/max(amp**2,1e-24)
    se=float(np.sqrt(max(0,grad@cov@grad)))
    return dict(phase_rad=phase,phase_se_rad=se,offset=float(coef[0]),visibility=2*amp,rmse=resid,
        identifiable=bool(amp>3*float(np.sqrt(max(cov[1,1],cov[2,2],0))) and amp>.02),
        model="offset+amplitude*cos(analysis_phase+phase)")


def wrap_phase(x):return float((x+np.pi)%(2*np.pi)-np.pi)


def conditional_phase(control0,control1):
    ok=bool(control0["identifiable"] and control1["identifiable"])
    phi=wrap_phase(control0["phase_rad"]-control1["phase_rad"])
    return dict(conditional_phase_rad=phi,phase_se_rad=float(np.hypot(control0["phase_se_rad"],control1["phase_se_rad"])),
        distance_to_pi_rad=abs(wrap_phase(phi-np.pi)),identifiable=ok,status="characterized" if ok else "needs_review",
        gate_verified=False,note="Conditioned phase alone does not establish low leakage or gate fidelity.")


def marginals(joint):
    return {q:float(sum(p for bits,p in joint['probabilities'].items() if bits[i]=='1'))
            for i,q in enumerate(joint['qubit_order'])}

def summarize(plan,records,directory=None):
    """Summarize nominal preparations; no assignment inversion or fidelity inflation."""
    if plan['experiment'].startswith('pair.'):
        from .cz_analysis import summarize as summarize_cz
        return summarize_cz(plan,records,directory)
    experiment=plan['experiment'];qs=plan['qubits'];rows=[]
    for point,record in zip(plan['points'],records):
        rows.append(dict(**point['coordinates'],**record['analysis']))
    out=dict(experiment=experiment,completed_points=len(records),expected_points=len(plan['points']),
        complete=len(records)==len(plan['points']),gate_verified=False,rows=rows,
        readout_correction_applied=False,leakage_measured=False,
        caveats=['Nominal preparation and binary discrimination include SPAM error.',
                 'Joint shot alignment follows native task/sequence/shot index; external timing validation pending.',
                 'Population return or phase near pi is not a gate fidelity measurement.'])
    signals=[r for r in rows if r['role']=='signal']
    def fit(group,target,axis='analysis_phase_rad'):
        return fit_phase([r[axis] for r in group],[r['marginals'][target] for r in group],plan['shots'])
    try:
        if experiment=='phase.verify':
            fits=[]
            for beta in sorted({r['analysis_phase_rad'] for r in signals}):
                f=fit([r for r in signals if r['analysis_phase_rad']==beta],qs[0],'angle_rad')
                f.update(analysis_phase_rad=beta,expected_fringe_phase_rad=-beta,
                         phase_error_rad=wrap_phase(f['phase_rad']+beta))
                fits.append(f)
            out['quadrature_fits']=fits
            if len(fits)==2:
                separation=wrap_phase(fits[1]['phase_rad']-fits[0]['phase_rad'])
                out['phase_axis_check']=dict(measured_separation_rad=separation,expected_separation_rad=-math.pi/2,
                    separation_error_rad=wrap_phase(separation+math.pi/2),
                    separation_se_rad=float(np.hypot(fits[0]['phase_se_rad'],fits[1]['phase_se_rad'])),
                    common_offset_rad=wrap_phase(fits[0]['phase_error_rad']+wrap_phase(fits[1]['phase_error_rad']-fits[0]['phase_error_rad'])/2),
                    phase_compensation_applied=False,gate_fidelity_measured=False)
        elif experiment=='pair.cz_phase':
            fs=[fit([r for r in signals if r['control_state']==i],qs[1]) for i in (0,1)]
            out.update(branch_fits=fs,conditional_phase=conditional_phase(*fs))
        elif experiment=='pair.cz_local_phase':
            out['local_phase']={}
            for q in qs:
                fs=[fit([r for r in signals if r['target']==q and r['cz_enabled']==enabled],q) for enabled in (False,True)]
                delta=wrap_phase(fs[0]['phase_rad']-fs[1]['phase_rad'])
                out['local_phase'][q]=dict(local_z_phase_rad=delta,correction_rz_rad=-delta,
                    phase_se_rad=float(np.hypot(fs[0]['phase_se_rad'],fs[1]['phase_se_rad'])),
                    identifiable=all(f['identifiable'] for f in fs),branch_fits=fs)
        elif experiment=='pair.zz':
            out['conditional_phase_vs_delay']=[]
            for t in sorted({r['delay_ns'] for r in signals}):
                fs=[fit([r for r in signals if r['control_state']==i and r['delay_ns']==t],qs[1]) for i in (0,1)]
                out['conditional_phase_vs_delay'].append(dict(delay_ns=t,**conditional_phase(*fs)))
            out['zz_rate_status']='phase samples only; unwrap ambiguity and timing range require review before a ZZ rate claim'
        elif experiment=='pair.cz_echo':
            out['echo_fits']=[dict(cycles=m,fringe_fit=fit([r for r in signals if r['cycles']==m],qs[1]))
                              for m in sorted({r['cycles'] for r in signals})]
            out['echo_phase_status']='fringe phases; cycle/phase alias must be resolved against conditional phase'
    except (ValueError,KeyError) as exc:
        out['analysis_status']='needs_review';out['analysis_error']=str(exc)
    return out
