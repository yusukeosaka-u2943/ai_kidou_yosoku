"""Offline validation of saved fifty-second episodes and position metrics.

This module never opens native sessions, executes a policy, or runs a job.
Candidate dense trajectories are not stored by the bounded-memory teacher, so
verification checks recorded numerical minima and labels without claiming to
recompute absent candidate trajectories.
"""
import argparse
from pathlib import Path

import numpy as np

from . import SCHEMA
from .features import history_window
from .io import decode_teacher_status, fingerprint, iter_records, load_episode, read_json, write_json, sha256
from .metrics import metric_values


def _check_score(score, episode):
    expected = metric_values(episode["states"], episode["reference"], episode["times"])
    keys = ["rmse_3d_m", "max_3d_m", "sum_squared_3d_m2"] + [f"rmse_{axis}_m" for axis in "XYZRTN"]
    for part in (None, "startup", "full_history"):
        a, b = (score, expected) if part is None else (score[part], expected[part])
        if a["n_points"] != b["n_points"]:
            raise ValueError("saved position metric count differs from dense arrays")
        for key in keys:
            if a[key] is None or b[key] is None:
                if a[key] is not b[key]:
                    raise ValueError("saved empty metric differs")
            else:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-15)


def verify_episode(path,*,store=None):
    """Read a single saved episode and validate its causal control/history grid."""
    episode = load_episode(path,store=store)
    if episode.get("data_role") == "evaluation" and any(key.startswith("teacher_") for key in episode):
        raise ValueError("evaluation trace contains teacher data")
    for index in range(len(episode["feature_times"])):
        history = history_window(episode["features"], index, points=60)
        n = int(episode["history_valid_points"][index])
        if history.shape != (60, 19) or not np.array_equal(history[-n:], episode["features"][max(0, index-59):index+1]):
            raise ValueError("saved history rows differ")
        if 60-n and not np.array_equal(history[:60-n], np.repeat(episode["features"][:1], 60-n, axis=0)):
            raise ValueError("history startup padding is not repeat-initial")
    return episode


def _verify_teacher_records(path,episode,*,details=False):
    if episode['split']!='train' or episode.get('data_role','collection')!='collection':
        if Path(path).exists():raise ValueError('nontrain/evaluation has forbidden teacher audit')
        return dict(records=0,full_numeric_checks=0,omitted_candidate_details=0) if details else 0
    if not Path(path).is_file():raise ValueError('train collection candidate audit is missing; not independently verified')
    count=full=omitted=0
    for index,record in enumerate(iter_records([path])):
        if index>=len(episode['decision_times']):raise ValueError('teacher audit exceeds committed episode')
        t=int(episode['decision_times'][index])
        if (record.get('case_id')!=episode['case_id'] or record.get('split')!='train'
                or record.get('generation')!=episode['generation'] or record.get('t_TCG')!=t
                or record.get('history_row_index')!=index):raise ValueError('teacher audit identity/grid differs')
        if record['history_fingerprint']!=fingerprint(history_window(episode['features'],index,60)):raise ValueError('teacher causal history differs')
        np.testing.assert_array_equal(record['initial_state_si'],episode['states'][t])
        if record['applied_S']!=episode['applied_S'][index]:raise ValueError('actual and teacher actions were confused')
        descriptor=record.get('reference_descriptor')
        if (not descriptor or descriptor.get('artifact_id')!=episode['reference_descriptor']['artifact_id']
                or descriptor.get('sha256')!=episode['reference_descriptor']['sha256']):raise ValueError('teacher NRL origin differs')
        if record.get('physical_resource_identity')!=episode['native_identity']:raise ValueError('teacher physical resource identity differs')
        if not record.get('algorithm'):raise ValueError('teacher reproduction algorithm/settings missing')
        mode=record.get('record_mode')
        if mode=='full':
            candidates=record.get('candidates')
            if not isinstance(candidates,list):raise ValueError('full audit lacks candidates')
            good=[row for row in candidates if not row['failed']]
            if good:
                minimum=min(row['objective'] for row in good)
                np.testing.assert_allclose(record['selected_objective'],minimum,rtol=1e-12,atol=0.)
                chosen=[row for row in good if row['S']==record['selected_S']]
                if not chosen:raise ValueError('selected S was not an evaluated successful candidate')
                np.testing.assert_allclose(chosen[0]['objective'],minimum,rtol=1e-12,atol=0.)
            full+=1
        elif mode=='audit':
            if ('candidates' in record or not record.get('candidate_details_omitted')
                    or not record.get('candidate_details_sha256') or 'attempted_S' not in record):
                raise ValueError('compact audit did not explicitly declare omitted candidate details')
            omitted+=1
        else:raise ValueError('teacher audit record mode missing/unknown')
        if episode['teacher_valid'][index]:
            if record['teacher_S']!=episode['teacher_S'][index] or record['selected_S']!=episode['teacher_S'][index]:raise ValueError('teacher label differs')
        elif record.get('teacher_S') is not None:raise ValueError('invalid teacher cannot have a fabricated label')
        if decode_teacher_status(episode['teacher_status'][index])['status']!=record['status']:raise ValueError('teacher status differs')
        count+=1
    if count!=len(episode['decision_times']):raise ValueError('teacher audit does not cover committed decisions')
    return dict(records=count,full_numeric_checks=full,omitted_candidate_details=omitted) if details else count


def verify(directory,output=None):
    """Resolve saved immutable IDs only; no native/teacher/model execution."""
    directory=Path(directory).resolve()
    if not directory.is_dir():raise FileNotFoundError(directory)
    configuration=read_json(directory/'config.resolved.json')
    if configuration.get('schema')!=SCHEMA:raise ValueError('old/missing saved-run schema')
    from .cases import CaseStore,validate_case_store
    from .storage import EpisodeCatalog
    store=validate_case_store(configuration,CaseStore(directory/'cases.sqlite3'))
    catalog=EpisodeCatalog(directory)
    expected=configuration['random']['split_counts']
    generations=catalog.generations()
    counts={g:{s:0 for s in expected} for g in generations};counts.setdefault(0,{s:0 for s in expected})
    episodes=trajectories=records=full=omitted=0
    for record in catalog.iter_refs(maximum_generation=max(generations,default=0)):
        episode=verify_episode(record['path'],store=catalog.artifacts)
        if not episode['complete'] or store.get(episode['case_id'])!=episode['case']:raise ValueError('episode differs from fixed case plan')
        if episode.get('artifact_id')!=record['artifact_id']:raise ValueError('episode/catalog ID differs')
        counts[episode['generation']][episode['split']]+=1
        if episode['split']=='train':
            audit=record.get('teacher_audit')
            if not audit:raise ValueError('train catalog lacks teacher audit')
            from .io import validate_teacher_audit
            validate_teacher_audit(episode,audit,catalog.artifacts)
            result=_verify_teacher_records(catalog.artifacts.resolve(audit['artifact_id'],audit['sha256']),episode,details=True)
            records+=result['records'];full+=result['full_numeric_checks'];omitted+=result['omitted_candidate_details']
        elif record.get('teacher_audit'):raise ValueError('nontrain catalog contains forbidden teacher audit')
        episodes+=1
    if not episodes:raise ValueError('no completed saved episodes; nothing verified')
    for path in (directory/'evaluation').glob('*/*/*/metrics.json'):
        for score in read_json(path).values():
            artifact_id=score.get('source_episode_artifact_id')
            if artifact_id is None:
                if score.get('complete'):raise ValueError('complete metric lacks immutable trajectory ID')
                continue
            episode=verify_episode(catalog.artifacts.resolve(artifact_id),store=catalog.artifacts)
            _check_score(score,episode);trajectories+=1
    complete=counts[0]==expected
    for generation,values in counts.items():
        if generation:complete=complete and values==dict(train=expected['train'],validation=0,test=0)
        for split,n in values.items():complete=complete and catalog.count(split=split,generation=generation)==n
    result=dict(verified=bool(complete),status='complete' if complete else 'incomplete',episode_count=episodes,
        expected_initial_counts=expected,verified_counts_by_generation=counts,candidate_record_count=records,
        full_numeric_candidate_checks=full,omitted_candidate_detail_records=omitted,evaluated_trajectory_count=trajectories,
        verified_scope='saved artifact IDs, shared NRL, catalog, case grid and recorded metrics; no physical recomputation',
        candidate_trajectory_recomputed=False,limitation='candidate dense trajectories were never stored; audit mode explicitly omits per-candidate details')
    if output is not None:write_json(output,result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(verify(args.directory, output=args.output))
