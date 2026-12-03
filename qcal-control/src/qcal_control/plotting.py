"""Small standalone scientific figures for native gate sessions."""
import numpy as np


def render(plan,records,destination,directory):
    if plan['experiment'].startswith('pair.'):
        from .cz_plotting import render as render_cz
        return render_cz(plan,records,destination,directory)
    import os,tempfile
    from pathlib import Path
    os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"qcal-matplotlib"))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    qs=plan['qubits'];fig,axes=plt.subplots(1,len(qs)+1,figsize=(5*(len(qs)+1),4),squeeze=False)
    axes=axes[0];refs=[]
    for point,record in zip(plan['points'],records):
        if point['coordinates']['role']!='reference':continue
        with np.load(directory/record['raw'],allow_pickle=False) as raw:
            for ax,q in zip(axes,qs):
                z=raw[q][:,-1,:];ax.scatter(z[:,0],z[:,1],s=5,alpha=.35,label=point['coordinates']['prepared_bits'])
        refs.append(record)
    for ax,q in zip(axes,qs):ax.set(title=q+' nominal preparation IQ',xlabel='I',ylabel='Q');ax.legend();ax.axis('equal')
    if plan['experiment']=='phase.verify':
        from .analysis import summarize
        analysis=summarize(plan,records)
        signals=[(p['coordinates'],r['analysis']) for p,r in zip(plan['points'],records)
                 if p['coordinates']['role']=='signal' and 'marginals' in r['analysis']]
        for beta in sorted({c['analysis_phase_rad'] for c,r in signals}):
            group=sorted((c['angle_rad'],r['marginals'][qs[0]]) for c,r in signals if c['analysis_phase_rad']==beta)
            x=np.array([v[0] for v in group]);y=np.array([v[1] for v in group])
            line,=axes[-1].plot(np.degrees(x),y,'o',label=f'Analysis axis {np.degrees(beta):.0f} deg')
            fit=next((f for f in analysis.get('quadrature_fits',[]) if f['analysis_phase_rad']==beta),None)
            if fit:
                grid=np.linspace(0,2*np.pi,300)
                axes[-1].plot(np.degrees(grid),fit['offset']+.5*fit['visibility']*np.cos(grid+fit['phase_rad']),color=line.get_color())
        axes[-1].set(title='Virtual-Z phase response (measured)',xlabel='Virtual-Z angle (deg)',
                     ylabel='Nominal P(1)',ylim=(-.05,1.05))
    else:
        for q in qs:
            values=[r['analysis'].get('marginals',{}).get(q,float('nan')) for r in records]
            axes[-1].plot(range(len(values)),values,'.-',label=q)
        axes[-1].set(title=plan['experiment'],xlabel='Point index (references first)',ylabel='Nominal P(1)',ylim=(-.05,1.05))
    axes[-1].legend()
    fig.tight_layout();fig.savefig(destination,dpi=160);plt.close(fig)
