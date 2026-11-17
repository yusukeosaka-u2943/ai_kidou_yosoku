"""Validation-only local loss/FD diagnostics; no weights are updated."""
import argparse
from pathlib import Path
import time
import numpy as np

from .config import load_config
from .io import load_episode, read_json, write_json
from .native import open_session
from .features import history_window
from .position_loss import central_difference


def diagnose(config, output, *, case_count=3, points=8, deltas=(.001,.01,.1,1.,10.),
             widths=(.05,.1,.2), checkpoint=None):
    if not config['space_weather']['confirmed']:
        raise ValueError('confirm the space-weather definition before physical diagnostics')
    if case_count < 1 or points < 1 or not deltas or not widths:
        raise ValueError('positive case/sample counts and nonempty delta/h grids required')
    output=Path(output)
    if output.exists():raise FileExistsError('choose a new diagnostic output directory')
    output.mkdir(parents=True)
    predictor=None
    if checkpoint:
        from .ml import PolicyPredictor
        predictor=PolicyPredictor(checkpoint)
    cases=[c for c in read_json(Path(config['output_dir'])/'cases.json')['cases'] if c['split']=='validation'][:case_count]
    rows=[];distances=[];calls=0;started=time.perf_counter()
    for case in cases:
        episode=load_episode(Path(config['output_dir'])/'generations/000'/case['id']/'episode.npz')
        with open_session(config,case,output/'work') as sim:
            for t in np.unique(np.linspace(0,config['duration_sec']-1,points,dtype=int)):
                state=episode['states'][t].copy();target=episode['reference'][t+1,:3].copy()
                S=float(predictor(history_window(episode['features'],int(t),60))) if predictor else 1.
                def evaluate(scale):
                    nonlocal calls
                    calls+=1
                    result=sim.propagate(float(t),float(t+1),state.copy(),float(scale))
                    return float(np.linalg.norm(result[:3]-target))
                distances.append(evaluate(S))
                for delta in deltas:
                    for h in widths:
                        row=dict(case_id=case['id'],split='validation',t_TCG=int(t),S=S,
                                 delta_m=delta,h=h)
                        try:
                            value,gradient,audit=central_difference(evaluate,S,h,delta,check=True,
                                rtol=config['position_loss']['stability_rtol'],
                                atol=config['position_loss']['stability_atol'])
                            row.update(audit,status='stable')
                        except (ValueError,RuntimeError,FloatingPointError,TimeoutError,OSError) as exc:
                            row.update(status='failed',error=str(exc),diagnostics=getattr(exc,'diagnostics',None))
                        rows.append(row)
    if not distances:raise ValueError('no validation contexts available')
    elapsed=time.perf_counter()-started
    from .pipeline import collection_config
    from .io import fingerprint
    result=dict(collection_identity=fingerprint(collection_config(config)),schema=config['schema'],backend=config['backend'],validation_only=True,
        weights_updated=False,delta_and_h_are_candidates=True,checkpoint=str(checkpoint) if checkpoint else None,
        S_source='current checkpoint prediction' if predictor else 'diagnostic S=1 anchor, not a trained model',
        distance_statistics_m={str(q):float(np.quantile(distances,q)) for q in [0,.5,.9,.95,.99,1]},
        samples=rows,native_calls=calls,wall_seconds=elapsed,
        measured_seconds_per_request=elapsed/calls,
        caveat='mock timings are never a real-Fortran/CUDA performance result')
    write_json(output/'diagnostics.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--cases',type=int,default=3)
    p.add_argument('--points',type=int,default=8)
    p.add_argument('--deltas',type=float,nargs='+',default=[.001,.01,.1,1.,10.])
    p.add_argument('--widths',type=float,nargs='+',default=[.05,.1,.2])
    a=p.parse_args()
    result=diagnose(load_config(a.config),a.output,case_count=a.cases,points=a.points,
                    deltas=a.deltas,widths=a.widths,checkpoint=a.checkpoint)
    print(result['distance_statistics_m'])


if __name__=='__main__':main()
