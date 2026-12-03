"""Render completed saved SQ attempts outside the calibration process."""
import json
from pathlib import Path
import threading


def _read(path, default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return default


def render_missing(root, *, renderer=None):
    root=Path(root).resolve();data=root/'data';rendered=0
    pointer=_read(root/'runtime/current_batch.json') or _read(root/'current_batch.json',{})
    if not pointer.get('batch'):return 0
    batch=Path(pointer['batch']).resolve()
    if not batch.is_relative_to(data):return 0
    for entry in _read(batch/'batch.json',{}).get('qubits',[]):
        if not entry.get('session'):continue
        session=Path(entry['session']).resolve()
        if not session.is_relative_to(data):continue
        for attempt in _read(session/'session.json',{}).get('attempts',[]):
            folder=(session/attempt['path']).resolve()
            if not folder.is_relative_to(session/'attempts'):continue
            destination=folder/'plot.png';observation=folder/'observation.json';analysis=folder/'analysis.json'
            if destination.exists() or not observation.exists() or not analysis.exists():continue
            stamp=[observation.stat().st_mtime_ns,analysis.stat().st_mtime_ns]
            if _read(folder/'plot_error.json',{}).get('source_stamp')==stamp:continue
            try:
                obs=_read(observation);result=_read(analysis)
                if not obs or result is None or not obs.get('acquisition_coverage',{}).get('complete'):continue
                if renderer is None:
                    from qmagent.lab_pipeline import plot
                    renderer=plot
                temporary=folder/'.plot.rendering.png'
                renderer(obs,result,temporary)
                temporary.replace(destination)
                (folder/'plot_error.json').unlink(missing_ok=True)
                rendered+=1
            except Exception as exc:
                (folder/'plot_error.json').write_text(json.dumps(dict(error_type=type(exc).__name__,source_stamp=stamp)),encoding='utf-8')
    return rendered


def start_background_plots(root, interval=2.):
    """The web process owns this worker; acquisition never joins or waits for it."""
    stop=threading.Event()
    def run():
        while not stop.is_set():
            try:render_missing(root)
            except Exception:pass  # A partial metadata update must not stop later plots.
            stop.wait(interval)
    worker=threading.Thread(target=run,name='saved-measurement-plots',daemon=True)
    worker.start()
    return stop
