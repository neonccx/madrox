"""Two-frame references compiled into one native sequence and one ADC result."""
from copy import deepcopy
import math
from .parallel_sq import compile_parallel_points,_controls,ParallelCompatibilityError
from .backend_lqcs import _native_supports,_protect_native_readout


def compile_reference_pairs(entries,wiring,*,frame_interval_ns=80000.):
    if not 30000<=frame_interval_ns<=1000000:raise ValueError('Explicit bounded inter-reference reset interval required')
    if not all(len(e.get('reference_pair',[]))==2 for e in entries):raise ValueError('Two reference points per target required')
    for e in entries:
        a,b=e['reference_pair']
        if (a['role'],b['role'])!=('reference_0','reference_1') or a['patches']!=b['patches']:
            raise ParallelCompatibilityError('Reference pair must use identical physical patches')
    _,reg,diag=compile_parallel_points(entries,wiring)
    from sequencer.sequence import Sequence
    from .lab.common import add_readout_sequence
    devices={d['__name__']:dict(d) for d in reg};qubits=[e['qubit'] for e in entries]
    seq=Sequence();frames=[];start_offset=0.
    for frame in range(2):
        points=[e['reference_pair'][frame] for e in entries]
        duration=max(_controls(pt,reg[e['qubit']])[1] for pt,e in zip(points,entries))
        groups=[]
        for point,e in zip(points,entries):
            q=e['qubit'];local_end=_controls(point,reg[q])[1]
            native,_=_controls(point,reg[q],start_offset+duration-local_end)
            groups.append(dict(qubit=q,supports=_native_supports(native,devices)))
            for channel,envelope in native.channels.items():seq.append(channel,envelope.build())
        append=lambda native,registry,start:add_readout_sequence(native,registry,qubits,start)
        read_start,read_end,contract=_protect_native_readout(seq,reg,devices,
            dict(duration_ns=start_offset+duration),groups,append)
        frames.append(dict(window_index=frame,role='reference_'+str(frame),readout_start_ns=read_start,
            readout_end_ns=read_end,readout_support_contract=contract))
        if frame==0:
            actual_end=max(s['end_ns'] for s in contract['readout_supports'])
            # Preserve at least the standalone native 20 us post-read padding,
            # with an explicit 80 us reference interval; no reset proof claimed.
            start_offset=math.ceil(max(frame_interval_ns,read_end+20000.,actual_end+20000.)/8.)*8.
    diag.update(native_readout_windows_per_target=2,reference_frames=frames,
        reference_context_matched=True,reference_context_scope='same sequence/Registry/cohort/readout carrier; physical stability not certified',
        reference_frame_interval_ns=frame_interval_ns,readout_start_ns=frames[0]['readout_start_ns'],
        readout_end_ns=frames[-1]['readout_end_ns'])
    return seq,reg,diag
