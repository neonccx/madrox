"""Native gate CLI: doctor/prepare/preview/run/analyze, separate from the model CLI."""
import argparse
from pathlib import Path
import json
import sys
from .backend_lqcs import LQCSBackend
from .gates import CZPulse
from . import plans
from .storage import RunStore, read_json, write_json


def _json(value):
    if value.startswith('@'):return read_json(Path(value[1:]))
    return json.loads(value)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    sub=parser.add_subparsers(dest='command',required=True)
    d=sub.add_parser('doctor');d.add_argument('--discover',action='store_true');d.add_argument('--compile-pair',nargs=3,metavar=('Q0','Q1','COUPLER'))
    sub.add_parser('list')
    p=sub.add_parser('prepare');p.add_argument('experiment',choices=plans.EXPERIMENTS);p.add_argument('--qubits',nargs='+',required=True)
    p.add_argument('--scan',default='{}',help='JSON or @file');p.add_argument('--shots',type=int,default=256);p.add_argument('--profile')
    for name in ('preview','run','analyze','status','stop'):
        s=sub.add_parser(name);s.add_argument('--session',type=Path,required=True)
    args=parser.parse_args(argv);root=args.root.resolve()
    interface=read_json(root/'configs/lq-interface.json')
    profiles_path=root/'configs/cz-profiles.json'
    interface['cz_profiles']=read_json(profiles_path)['profiles']
    from .plans import PREREQUISITE_EXPERIMENTS as probe_experiments
    from .cz_prerequisite_plans import load_profiles
    load_profiles(root,interface)
    backend=LQCSBackend(root,interface)
    if args.command=='list':
        out=dict(experiments=list(plans.EXPERIMENTS),cz_acquisition_enabled=interface['allow_cz_acquisition'],
                 profiles=list(interface['cz_profiles']),units=dict(phase='rad',time='ns',amplitude='platform amplitude'))
    elif args.command=='doctor':
        out=backend.connect()
        if args.discover:
            topology=backend.discover();write_json(root/'configs/lq-topology.json',topology)
            out['topology']=dict(transmons=sum(d['type']=='transmon' for d in topology['devices'].values()),
                **topology['counts'],path=str(root/'configs/lq-topology.json'))
        if args.compile_pair:
            a,b,c=args.compile_pair;devices,wiring=backend.snapshot((a,b),c)
            pulse=dict(qubits=[a,b],coupler=c,amplitude=0.,duration_ns=40.,edge_ns=2.,
                amplitude_limits=[0.,0.],duration_limits_ns=[40.,40.],time_grid_ns=1.,
                qubit_z={},local_phase_rad={},phase_compensation_verified=False)
            plan=plans.build('pair.cz_phase',[a,b],{'phases_rad':[0.,1.5707963267948966,3.141592653589793,4.71238898038469]},devices,256,pulse)
            previews=[backend.compile_point(p,devices,wiring,[a,b],c)[2] for p in plan['points']]
            write_json(root/'reports/verification/native-gate-compile.json',dict(qubits=[a,b],coupler=c,points=previews,
                zero_amplitude_diagnostic=True,hardware_submitted=False,gate_verified=False))
            out['compile']=dict(points=len(previews),hardware_submitted=False,zero_amplitude_diagnostic=True)
    elif args.command=='prepare':
        probe=args.experiment in probe_experiments
        if probe:raise ValueError('physical prerequisites require cz_workflow prepare with explicit workflow context and probe --profile')
        profile=interface['cz_profiles'].get(args.profile) if args.profile else None
        if args.profile and not profile:raise ValueError('unknown CZ profile')
        if profile and not profile.get('enabled'):raise ValueError('CZ profile requires explicit safe pulse limits before preparation')
        pulse=profile['pulse'] if profile else None
        coupler=CZPulse.from_dict(pulse).coupler if pulse else None
        devices,wiring=backend.snapshot(args.qubits,coupler)
        plan=plans.build(args.experiment,args.qubits,_json(args.scan),devices,args.shots,pulse)
        if profile:plan['profile_name']=args.profile
        store=RunStore.create(root/'data/gate-calibrations',plan,devices,wiring)
        write_json(store.path/'interface.json',interface)
        out=dict(session=str(store.path),expected_points=plan['expected_points'],total_shots=plan['total_shots'],status='prepared')
    else:
        directory=args.session.resolve()
        if not directory.is_relative_to(root/'data/gate-calibrations'):raise ValueError('gate session must be under project data/gate-calibrations')
        store=RunStore(directory)
        if args.command=='status':out=store.verify()
        elif args.command=='stop':(directory/'STOP_REQUESTED').touch();out=dict(stop_requested=True,session=str(directory))
        elif args.command=='analyze':
            from .runner import analyze_run
            out=analyze_run(directory)
        elif args.command=='run':
            from .runner import execute
            out=execute(directory,backend,root,progress=lambda message:print(message,flush=True))
        else:
            store.verify();plan=read_json(directory/'plan.json');snap=read_json(directory/'snapshot.json');plans.validate(plan,snap['devices'])
            backend.connect();previews=[backend.compile_point(p,snap['devices'],snap['wiring'],plan['qubits'],plan.get('coupler') or plan.get('context_coupler') or (plan['cz']['coupler'] if plan.get('cz') else None))[2] for p in plan['points']]
            out=dict(compiled_points=len(previews),hardware_submitted=False,points=previews)
            write_json(directory/'preview.json',out)
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)
