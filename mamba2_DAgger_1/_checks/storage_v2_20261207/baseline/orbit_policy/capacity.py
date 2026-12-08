"""Pure count/storage formulae; no drawing, benchmark or native execution."""

def estimate(config, candidate_record_bytes=None):
    n=config['duration_sec']; k=n//50; counts=config['random']['split_counts']
    total=sum(counts.values()); train=counts['train']; budget=config['search']['candidate_budget']
    # Numeric arrays only: dense DTM+NRL, feature rows, grids, applied S and counts.
    numeric=2*(n+1)*6*8+(k+1)*19*8+(n+1)*8+(k+1)*8+2*k*8+2*(k+1)*8
    teacher_arrays=k*(8+1+1)
    initial_numeric=total*numeric+train*teacher_arrays
    reference_file=total*(n+1)*6*8
    out=dict(case_counts=counts,total_cases=total,decisions_per_case=k,
        train_labels_per_generation=train*k,all_initial_dense_endpoints=2*total*n,
        max_teacher_candidate_endpoints_per_generation=train*k*budget*50,
        dagger_actual_endpoints_per_generation=train*n,dagger_NRL_reused=True,
        validation_endpoints_per_epoch=counts['validation']*n,
        evaluation_policy_endpoints_all_splits=total*n,
        training_batch_Fortran_propagations=0,bytes_per_case_numeric_arrays=numeric,
        initial_episode_numeric_bytes=initial_numeric,
        initial_episode_numeric_GiB=initial_numeric/2**30,
        initial_reference_numeric_bytes=reference_file,
        initial_episode_plus_checkpoint_plus_reference_numeric_GiB=(2*initial_numeric+reference_file)/2**30,
        notes=['Numeric arrays before NPZ compression only; not a disk-space requirement.',
               'Teacher status JSON, candidate audits, manifests, SQLite, feature audits, failure logs, models and filesystem overhead are additional.',
               'Completed checkpoint.npz and reference.npz are retained; no automatic old-result deletion.',
               'Teacher objective caches are bounded by candidate budget; no dense candidate trajectories retained on disk.',
               'Native input symlinks reference shared read-only resources; private work is released after session close.',
               'Wall time requires measured per-endpoint and per-trial overhead; no real benchmark was run.'])
    if candidate_record_bytes is not None:
        if candidate_record_bytes<=0:raise ValueError('candidate record estimate must be positive')
        out['candidate_audit_bytes_uncompressed_estimate_per_train_generation']=train*k*budget*candidate_record_bytes
    return out
