"""Explicit blockwise stages. Only inspect/help are read-only by default."""
import argparse,json
from pathlib import Path

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inspect','plan','collect','train','dagger','evaluate','run-block','run-all','final-evaluate'))
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--generation',type=int,help='train only: 0=initial,1=post_dagger; dagger requires1')
    parser.add_argument('--phase',choices=('initial','post_dagger'),help='current-block learning phase')
    parser.add_argument('--block',help='explicit current block, e.g. train-00000; old blocks never enter this block Dataset')
    parser.add_argument('--execute',action='store_true',help='explicitly start real work; not used by review checks')
    args=parser.parse_args(argv)
    from .config import load_config
    c=load_config(args.config)
    if args.command=='inspect':
        from .config import require_training_choices
        try:require_training_choices(c);loss_ready=True
        except ValueError:loss_ready=False
        print(json.dumps(dict(schema=c['schema'],split_counts=c['random']['split_counts'],total_cases=sum(c['random']['split_counts'].values()),
            duration_sec=c['duration_sec'],control_interval_sec=50,feature_interval_sec=50,history_shape=[60,19],history_oldest_offset_sec=2950,
            decisions=c['duration_sec']//50,first_decision_sec=0,last_decision_sec=c['duration_sec']-50,position_sample_interval_sec=1,
            teacher_scope='current train block collection only',loss_mode=c['loss']['mode'],training_loss_choice_confirmed=loss_ready,
            loss_parameter_status=c['loss'].get('parameter_status','not_marked'),storage_schema=c['storage']['schema'],
            train_storage_blocks=(c['random']['split_counts']['train']+1999)//2000,block_cases=2000,archive_roots=c['storage']['archive_roots'],
            blockwise=c['blockwise'],training_data_scope='current block gen0 for initial; current block gen0+1 for post_dagger; no past block replay',
            normalization_scope='first block initial train frozen',final_cumulative_training=False,
            teacher_algorithm=c['search']['algorithm'],propagation_protocol='constant-S-sampled-reset-v2',primary_storage_root=c['storage']['primary_root'],
            alpha_formula=c['loss']['alpha_formula'],alpha_e0_m=c['loss']['alpha_e0_m'],
            loss_normalization=dict(s_scale=c['loss']['s_scale'],position_scale_m=c['loss']['position_scale_m']),
            output_dir=c['output_dir'],note='read-only inspection; no case draw or job started'),indent=2))
        return
    if not args.execute:parser.error('this stage starts real work; --execute is required')
    if args.command in ('train','dagger','run-block','collect') and not args.block:parser.error('this v4 command requires --block; no cumulative/global stage is allowed')
    if args.command not in ('train','dagger') and (args.generation is not None or args.phase is not None):parser.error('--generation/--phase apply only to train/dagger')
    if args.command not in ('train','dagger','run-block','collect') and args.block is not None:parser.error('--block is not accepted by this command')
    from . import pipeline,blockwise
    if args.command=='train':
        if args.generation not in (None,0,1):parser.error('train generation must be0 or1')
        phase=args.phase or ('initial' if args.generation in (None,0) else 'post_dagger')
        if args.generation is not None and args.phase is not None and (0 if phase=='initial' else 1)!=args.generation:parser.error('phase and generation disagree')
        result=blockwise.train_block(c,args.block,phase)
    elif args.command=='dagger':
        if args.generation not in (None,1) or args.phase is not None:parser.error('dagger collects sameblock generation1 only; no phase option')
        result=blockwise.collect_dagger_block(c,args.block)
    elif args.command=='run-block':result=blockwise.run_block(c,args.block)
    elif args.command=='run-all':result=blockwise.run_all(c)
    elif args.command in ('evaluate','final-evaluate'):result=blockwise.evaluate_final(c)
    elif args.command=='collect':result=pipeline.collect(c,args.block)
    else:result=pipeline.plan(c)
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':main()
