"""Explicit stages for teacher50 DAgger. No run-all or hidden case drawing."""
import argparse,json
from pathlib import Path

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inspect','plan','collect','train','dagger','evaluate'))
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--generation',type=int)
    parser.add_argument('--execute',action='store_true',help='explicitly start this real stage; never used by code-review checks')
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
            teacher_scope='train collection only',loss_mode=c['loss']['mode'],training_loss_choice_confirmed=loss_ready,loss_parameter_status=c['loss'].get('parameter_status','not_marked'),
            output_dir=c['output_dir'],note='read-only inspection; no case draw or job started'),indent=2))
        return
    if not args.execute:parser.error('this stage starts real work; --execute is required')
    from . import pipeline
    if args.command=='train':pipeline.train(c,0 if args.generation is None else args.generation)
    elif args.command=='dagger':pipeline.dagger(c,1 if args.generation is None else args.generation)
    elif args.command=='evaluate':pipeline.evaluate(c,args.generation)
    else:getattr(pipeline,args.command)(c)

if __name__=='__main__':main()
