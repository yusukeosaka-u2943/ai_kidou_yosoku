"""Pure numeric-payload estimates. No drawing, benchmark, arrays or jobs."""
GIB=2**30


def estimate(config,candidate_record_bytes=None):
    n=config['duration_sec'];k=n//50;counts=dict(config['random']['split_counts'])
    total=sum(counts.values());train=counts['train'];budget=config['search']['candidate_budget']
    rounds=int(config.get('dagger',{}).get('rounds',1))
    # Exact legacy numeric-array inventory, retaining all existing dtypes/grids.
    reference=(n+1)*6*8
    numeric=2*reference+(k+1)*19*8+(n+1)*8+(k+1)*8+2*k*8+2*(k+1)*8
    response=k*(budget*8*2+8+(budget-1))
    teacher=k*(8+1+1)+response
    compact=numeric-reference
    initial_legacy=total*numeric+train*k*(8+1+1)
    initial_compact=total*compact+train*teacher
    added_legacy=train*(numeric+k*(8+1+1))*rounds
    added_compact=train*(compact+teacher)*rounds
    common=total*reference
    old_total=2*(initial_legacy+added_legacy)+common
    compact_total=common+initial_compact+added_compact
    # Pack journal payload retains one copy of each case's initial+new samples.
    # Its framing/JSON/checksum/RNG bytes are extra, not silently called zero.
    initial_episode_journals=initial_compact
    nrl_journals=common
    added_episode_journals=added_compact
    before_cleanup=compact_total+initial_episode_journals+nrl_journals+added_episode_journals
    categories={'nrl_common':common,'initial_episode':initial_compact,'dagger_episode':added_compact,
        'generation_checkpoint_after_cleanup':0,'generation_checkpoint_before_cleanup_numeric':initial_episode_journals+nrl_journals+added_episode_journals}
    out=dict(case_counts=counts,total_cases=total,decisions_per_case=k,
        train_labels_per_generation=train*k,all_initial_dense_endpoints=2*total*n,
        max_teacher_candidate_endpoints_per_generation=train*k*budget*50,
        dagger_actual_endpoints_per_generation=train*n,dagger_NRL_reused=True,
        validation_endpoints_per_epoch=counts['validation']*n,
        evaluation_policy_endpoints_all_splits=total*n,training_batch_Fortran_propagations=0,
        bytes_per_case_numeric_arrays=numeric,bytes_per_case_compact_numeric_arrays=compact,
        bytes_per_case_reference_numeric_arrays=reference,bytes_per_train_case_teacher_numeric_arrays=teacher,bytes_per_train_case_position_response_arrays=response,position_response_target_schema='position-mse-pchip-v1',
        initial_episode_numeric_bytes=initial_legacy,initial_episode_numeric_GiB=initial_legacy/GIB,
        initial_reference_numeric_bytes=common,
        initial_episode_plus_checkpoint_plus_reference_numeric_GiB=(2*initial_legacy+common)/GIB,
        dagger_rounds=rounds,train_block_cases=2000,train_blocks=(train+1999)//2000,
        design_basis='uncompressed numeric payload only, not measured production disk bytes',
        design_bytes_by_kind=categories,design_GiB_by_kind={k:v/GIB for k,v in categories.items()},
        legacy_with_complete_checkpoints_bytes=old_total,legacy_with_complete_checkpoints_GiB=old_total/GIB,
        shared_reference_after_cleanup_bytes=compact_total,shared_reference_after_cleanup_GiB=compact_total/GIB,
        shared_reference_before_cleanup_numeric_bytes=before_cleanup,shared_reference_before_cleanup_numeric_GiB=before_cleanup/GIB,
        production_compressed_bytes_measured=False,fit_within_80GiB_certified=False,
        notes=['All numeric dtypes and1Hz/50s timestamps are unchanged; reference float64 states are shared once per case.',
            'Original537/188GiB figures describe the prior v2 layout. New v3 response-target arrays are included above; all values are raw estimates, not production measurements.',
            'Teacher audit/status JSON, provenance, pack framing/index/RNG, SQLite, filesystem allocation, models and native temporary outputs are additional and unmeasured.',
            'Completed journals are retained until explicit validated cleanup; before-cleanup numeric duplicates are shown separately.',
            'Candidate dense trajectories were never stored; no reduction of nonexistent candidate arrays is claimed.',
            'No compression ratio or real runtime is assumed. Tiny artificial fixture compression is not a production forecast.'])
    if candidate_record_bytes is not None:
        if isinstance(candidate_record_bytes,bool) or not isinstance(candidate_record_bytes,(int,float)) or candidate_record_bytes<=0:raise ValueError('candidate record estimate must be positive')
        import math
        if not math.isfinite(candidate_record_bytes):raise ValueError('candidate record estimate must be finite')
        out['candidate_audit_bytes_uncompressed_estimate_per_train_generation']=train*k*budget*candidate_record_bytes
        out['candidate_audit_estimate_is_user_assumption']=True
    return out
