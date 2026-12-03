"""Small headless plots for the explicitly labeled simulator workspace."""
import numpy as np


def plot_simulation(observation,path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    tool=observation['tool'];m=observation['measurement']
    if tool=='sq.iqraw':
        from .iq_report import render_iq_report
        render_iq_report(m,path.parent,policy='interactive',status='diagnostic',synthetic=True)
        import shutil
        shutil.copyfile(path.parent/'iq_report.png',path);return
    i,q=np.asarray(m['i']),np.asarray(m['q'])
    sweep=observation.get('sweep',{})
    figure=Figure(figsize=(10,5),layout='constrained');axis=figure.subplots()
    if i.ndim==2:
        x=sweep['frequency_values_hz'];y=sweep.get('zpa_values',sweep.get('power_values_dbm'))
        image=axis.pcolormesh(np.asarray(x)/1e9,y,np.hypot(i,q),shading='auto');figure.colorbar(image,ax=axis,label='Magnitude')
        axis.set(xlabel='Frequency (GHz)',ylabel='Sweep amplitude')
    else:
        x=sweep.get('values',list(range(len(i))));axis.plot(x,i,label='I');axis.plot(x,q,label='Q');axis.legend()
        axis.set(xlabel=sweep.get('unit','point'),ylabel='Response')
    axis.set_title(tool+' · SIMULATED DATA')
    FigureCanvasAgg(figure).print_png(str(path))
