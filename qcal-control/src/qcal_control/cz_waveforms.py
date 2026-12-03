"""Xu Eq.3-15 mapped to the SDK RippleRect; all times ns.

The public duration is total support, including three kernel widths on either
side. The native rectangle duration is therefore duration - 6*w, not duration.
"""
import math

NATIVE_CZ_REVISION='cz-native-support-v3'


def ripple_spec(pulse,start_ns=0.):
    from .gates import finite, bounded
    w=pulse.get('waveform')
    if not isinstance(w,dict) or set(w)!={'kind','r1','r2','gaussian_fwhm_ns'} or w['kind']!='xu_ripple_rect':
        raise ValueError('waveform requires xu_ripple_rect, r1, r2 and gaussian_fwhm_ns')
    r1=finite(w['r1'],'r1');r2=finite(w['r2'],'r2');width=finite(w['gaussian_fwhm_ns'],'gaussian_fwhm_ns')
    duration=finite(pulse['duration_ns'],'duration_ns');grid=finite(pulse['time_grid_ns'],'time_grid_ns')
    if width<=0 or duration<=6*width or grid<=0 or not math.isclose(width/grid,round(width/grid),rel_tol=0,abs_tol=1e-8):
        raise ValueError('ripple support needs duration > 6*w and w on the hardware time grid')
    # sin(pi*u) is in [0,1]; the pre-convolution envelope is quadratic in it.
    samples=[0.,1.]
    if r2 and 0<-r1/(4*r2)<1:samples.append(-r1/(4*r2))
    values=[0.]+[float(pulse['amplitude'])*(1-r1-2*r2+r1*s+2*r2*s*s) for s in samples]
    lo,hi=min(values),max(values)
    # A normalized positive Gaussian cannot exceed this analytic interval.
    bounded(lo,pulse['amplitude_limits'],'ripple physical minimum')
    bounded(hi,pulse['amplitude_limits'],'ripple physical maximum')
    return dict(kind='xu_ripple_rect',start_ns=finite(start_ns)+3*width,
        interaction_ns=duration-6*width,gaussian_fwhm_ns=width,
        amplitude=finite(pulse['amplitude']),ripples=[0.,r1,0.,r2],
        support_start_ns=float(start_ns),end_ns=float(start_ns)+duration,peak_bounds=[lo,hi])


def append_native(seq,device,spec):
    """Same native Z channel path as sq_operation.z_gate; no extra timing shift."""
    from sequencer.sequence import sq_operation
    env=sq_operation.evc.RippleRect(spec['start_ns'],spec['interaction_ns'],spec['amplitude'],
        spec['gaussian_fwhm_ns'],*spec['ripples'])
    seq.append((device['__name__'],'z'),env)
    if not math.isclose(env.start(),spec['support_start_ns'],abs_tol=1e-7) or not math.isclose(env.end(),spec['end_ns'],abs_tol=1e-7):
        raise ValueError('SDK ripple support differs from validated pulse')
    return spec['end_ns']
