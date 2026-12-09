"""Pure configuration; user selected weighted teacher regression A; scales are explicit."""
from copy import deepcopy
from datetime import datetime,timezone
import math
from pathlib import Path
from . import SCHEMA
from .central_drag import FORCE_FLAGS,verify_force_flags
from .contracts import PROJECT_ROOT,REFERENCE_ROOT,RAID_ROOT,RAID_NAMESPACE,ensure_output_path
from .io import read_json
PROFILE='central_drag_teacher50_v1'
DEFAULTS={
 'schema':SCHEMA,'experiment_profile':PROFILE,'backend':'fortran','smoke_test':False,
 'duration_sec':6000,'warmup_sec':0,'update_interval_sec':50,'feature_interval_sec':50,
 'position_sample_interval_sec':1,'history_points':60,'history_startup':'repeat_initial_v1',
 'initial_scale':1.0,'rho_ref':1e-12,'output_dir':str(RAID_NAMESPACE/'runs/production_200000_100_100_blockwise'),
 'native':{'repo':'../source','data_dir':str(REFERENCE_ROOT/'runtime_data'),
  'template':'../input/template_central_drag.inp','executable':str(RAID_NAMESPACE/'build/native50/build/my_program'),
  'brief_executable':str(RAID_NAMESPACE/'build/native50/build/brief'),'build_manifest':str(RAID_NAMESPACE/'build/native50/build_manifest.json'),
  'timeout_sec':180,'sampled_propagation':True,'required_force_flags':FORCE_FLAGS.copy()},
 'space_weather':{'policy':'dtm_observed_interp_ap_interp_daily_Ap','confirmed':True,'information_regime':'historical_reanalysis'},
 'random':{'period_start':'2015-03-01T00:00:00+00:00','period_end':'2026-03-01T00:00:00+00:00',
  'earth_radius_km':6378.137,'orbit_seed':20261105,'epoch_seed':20261106,'split_seed':20261107,
  'case_id_prefix':'case50_','split_counts':{'train':200000,'validation':100,'test':100},
  'elements':{'a_km':[6778.137,6978.137],'rishin_e':[0.,.015],'i_rad':[0.,math.pi],
   'LargeOmega_rad':[0.,2*math.pi],'small_omega_rad':[0.,2*math.pi],'heikin_M0_rad':[0.,2*math.pi]}},
 'case_store':{'batch_size':1000},'collection_resource_identity':None,
 'storage':{'primary_root':str(RAID_ROOT),'expected_mount':'/mnt/raid5data','require_raid':True,'run_id':'production_200000_100_100_blockwise','schema':'orbit-artifacts-shared-nrl-v2','block_cases':2000,'archive_roots':{},
  'cache_cases':2,'prefetch_blocks':0,'teacher_record_mode':'full','completed_checkpoint_policy':'manual',
  'reserve_bytes':1073741824,'capacity_basis':'uncompressed_design','admission':'require_sufficient'},
 'search':{'algorithm':'brent_unbounded_v1','candidate_budget':41,'initial_step':1.0,'expansion_factor':2.0,'max_expansions':8,
  'scale_tol':1e-3,'cost_rtol':1e-6,'cost_atol':0.,'flat_rtol':1e-10,'flat_atol':0.,
  'min_local_evaluations':3,'horizon_sec':50,'sample_interval_sec':1},
 'loss':{'mode': 'mixed_position_teacher_surrogate_v1', 'parameter_status': 'provisional_user_confirmed_2026_12_08', 's_loss': 'mse', 's_scale': 1.0, 'position_scale_m': 1000.0, 'alpha_e0_m': 1000.0, 'alpha_formula': 'e2_over_e2_plus_e0sq_detached', 'position_loss': 'interval_mean_squared_distance', 'position_surrogate': 'pchip_search_response_v1', 'surrogate_out_of_support': 'error', 'response_schema': 'position-mse-pchip-v1', 'reject_failed_teacher': True, 'allow_budget_limited_teacher': True},
 'model':{'kinds':['mamba2'],'backend':'official','device':'cuda','d_model':32,'layers':2,'expand':2,
  'headdim':16,'d_state':16,'d_conv':4,'learning_rate':1e-3,'weight_decay':1e-4,'batch_size':64,
  'epochs':100,'patience':10,'min_delta':0.,'seed':42,'threads':1,'activation':'silu','loss':'mixed_position_teacher','resume_training':True},
 'execution':{'case_workers':64,'checkpoint_every_sec':50,'max_abs_scale':None,'resume':True},
 'blockwise':{'enabled': True, 'block_cases': 2000, 'carry_optimizer': True, 'normalization': 'first_block_initial_train_frozen', 'replay_previous_blocks': False, 'final_cumulative_training': False, 'handoff': 'previous_block_post_dagger_best', 'dagger_scope': 'current_block_only', 'evaluation_policy': 'last_block_post_dagger_best'},
 'dagger':{'rounds':1,'policy_kind':'mamba2','adoption':'train_only_on_policy_states'},
 'evaluation':{'include_training':True,'methods':['uncorrected_dtm','mamba2'],'sample_interval_sec':1,
  'validation_metric':'position_rmse_3d_m','save_validation_traces':False}
}

def merge(base,patch):
    for key,value in patch.items():
        if isinstance(value,dict) and isinstance(base.get(key),dict):merge(base[key],value)
        else:base[key]=deepcopy(value)
    return base

def _known(patch,default,prefix=''):
    for key,value in patch.items():
        if key not in default:raise ValueError('unknown/retired configuration: '+prefix+key)
        if isinstance(value,dict) and isinstance(default[key],dict) and prefix+key!='storage.archive_roots':_known(value,default[key],prefix+key+'.')

def _int(value,name,minimum=1):
    if isinstance(value,bool) or not isinstance(value,int) or value<minimum:raise ValueError(name+' must be an integer >= '+str(minimum))

def _finite(value,name,minimum=None,strict=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError(name+' must be finite')
    if minimum is not None and (value<=minimum if strict else value<minimum):raise ValueError(name+' outside allowed numerical range')

def _date(value):
    d=datetime.fromisoformat(value.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('UTC timezone is required')
    return d.astimezone(timezone.utc)

def validate(c):
    if c.get('schema')!=SCHEMA or c.get('experiment_profile')!=PROFILE:raise ValueError('old/incompatible 50-second schema/profile')
    if c['backend'] not in ('fortran','mock') or not isinstance(c['smoke_test'],bool):raise ValueError('invalid backend/smoke fixture flag')
    if c['backend']=='mock' and not c['smoke_test']:raise ValueError('mock restricted to artificial unit fixtures')
    _int(c['duration_sec'],'duration_sec',50)
    if c['duration_sec']%50 or c['update_interval_sec']!=50 or c['feature_interval_sec']!=50 or c['position_sample_interval_sec']!=1:
        raise ValueError('6000s experiment uses 50s controls/features and 1s position samples')
    if c['history_points']!=60 or c['history_startup']!='repeat_initial_v1' or c['warmup_sec']!=0:raise ValueError('source repeat-initial60 history without warmup required')
    if c['initial_scale']!=1.:raise ValueError('initial collection must remain S=1')
    _finite(c['rho_ref'],'rho_ref',0,True)
    ensure_output_path(c['output_dir'])
    for key in ('repo','template','executable','brief_executable','build_manifest'):ensure_output_path(c['native'][key])
    data=Path(c['native']['data_dir']).resolve()
    if not data.is_relative_to(PROJECT_ROOT) and data!=(REFERENCE_ROOT/'runtime_data').resolve():raise ValueError('data must be local or read-only reference runtime_data')
    if c['native']['required_force_flags']!=FORCE_FLAGS:raise ValueError('source physical switches changed')
    if c['backend']=='fortran':verify_force_flags(Path(c['native']['template']).read_text(encoding='utf-8-sig'))
    _finite(c['native']['timeout_sec'],'native.timeout_sec',0,True)
    r=c['random'];start,end=_date(r['period_start']),_date(r['period_end'])
    if (end-start).total_seconds()<=c['duration_sec']+1:raise ValueError('full UTC initialization envelope must fit')
    if not isinstance(r['split_counts'],dict) or set(r['split_counts'])!={'train','validation','test'}:raise ValueError('explicit split counts mapping required')
    for key,value in r['split_counts'].items():_int(value,'split_counts.'+key)
    for key in ('orbit_seed','epoch_seed','split_seed'):_int(r[key],key,0)
    if not isinstance(r['case_id_prefix'],str) or not r['case_id_prefix'] or not r['case_id_prefix'].replace('_','').replace('-','').isalnum():raise ValueError('unsafe case ID prefix')
    if r['elements']!=DEFAULTS['random']['elements'] or r['earth_radius_km']!=6378.137:raise ValueError('source six independent uniform orbit ranges must be preserved')
    if not c['smoke_test']:
        if c['duration_sec']!=6000 or r['split_counts']!=DEFAULTS['random']['split_counts']:raise ValueError('production requires 200000/100/100 cases each6000seconds')
        if (start,end)!=(_date(DEFAULTS['random']['period_start']),_date(DEFAULTS['random']['period_end'])):raise ValueError('production UTC period changed')
    s=c['search']
    if s.get('algorithm')!='brent_unbounded_v1':raise ValueError('new schema requires unrestricted bracketed Brent search')
    if c['backend']=='fortran' and c['native'].get('sampled_propagation') is not True:raise ValueError('new Fortran schema requires real sampled BLOCK protocol; no persecond fallback')
    if 'bounds' in s:raise ValueError('teacher search has no fixed allowable S bounds')
    for key in ('candidate_budget','max_expansions','min_local_evaluations'):_int(s[key],'search.'+key)
    for key in ('initial_step','scale_tol'):_finite(s[key],key,0,True)
    _finite(s['expansion_factor'],'expansion_factor',1,True)
    for key in ('cost_rtol','cost_atol','flat_rtol','flat_atol'):_finite(s[key],key,0)
    if s['horizon_sec']!=50 or s['sample_interval_sec']!=1:raise ValueError('teacher cost uses all50 one-second endpoints')
    if s['candidate_budget']<5:raise ValueError('teacher budget must permit initial signed probes')
    m=c['model']
    if m['kinds']!=['mamba2'] or m['backend'] not in ('official','reference') or m['loss']!='mixed_position_teacher':raise ValueError('Mamba-2 signed absolute teacher regression only')
    for key in ('d_model','layers','expand','headdim','d_state','d_conv'):
        if m[key]!=DEFAULTS['model'][key]:raise ValueError('source Mamba-2 architecture changed')
    for key in ('batch_size','epochs','patience','threads'):_int(m[key],key)
    for key in ('learning_rate',):_finite(m[key],key,0,True)
    for key in ('weight_decay','min_delta'):_finite(m[key],key,0)
    _int(m['seed'],'model.seed',0)
    for key in ('case_workers','checkpoint_every_sec'):_int(c['execution'][key],key)
    if c['execution']['checkpoint_every_sec']%50:raise ValueError('checkpoint must be on a 50-second boundary')
    if c['execution']['max_abs_scale'] is not None:raise ValueError('S must not have a fixed sign/lower/upper restriction')
    _int(c['case_store']['batch_size'],'case_store.batch_size');_int(c['dagger']['rounds'],'dagger.rounds',0)
    if c['dagger']['policy_kind']!='mamba2' or c['dagger']['adoption']!='train_only_on_policy_states':raise ValueError('additional collection must use train-only fixed best policy')
    if c['evaluation']['methods']!=['uncorrected_dtm','mamba2'] or c['evaluation']['sample_interval_sec']!=1 or c['evaluation']['validation_metric']!='position_rmse_3d_m':raise ValueError('validation/evaluation must be teacher-free dense position metrics')
    if c['space_weather']!=DEFAULTS['space_weather']:raise ValueError('source weather/reanalysis definitions changed')
    st=c['storage']
    if st['primary_root']!=str(RAID_ROOT) or st['expected_mount']!='/mnt/raid5data':raise ValueError('explicit user RAID root and mount must remain selected')
    if not isinstance(st['require_raid'],bool) or (not c['smoke_test'] and not st['require_raid']):raise ValueError('production requires mounted RAID storage')
    if not c['smoke_test'] and (not Path(c['output_dir']).is_relative_to(RAID_NAMESPACE/'runs') or st['archive_roots']):raise ValueError('production writes directly to new RAID run namespace without archive stage')
    if not isinstance(st['run_id'],str) or not st['run_id'].replace('_','').replace('-','').isalnum():raise ValueError('unsafe RAID run_id')
    if st['schema']!='orbit-artifacts-shared-nrl-v2' or st['block_cases']!=2000:raise ValueError('shared NRL storage v2 and 2000-case blocks required')
    _int(st['cache_cases'],'storage.cache_cases');_int(st['prefetch_blocks'],'storage.prefetch_blocks',0)
    if st['prefetch_blocks']!=0:raise ValueError('this implementation uses demand-only reads; prefetch_blocks must be0')
    _int(st['reserve_bytes'],'storage.reserve_bytes',0)
    if st['teacher_record_mode'] not in ('full','audit') or st['completed_checkpoint_policy']!='manual':raise ValueError('explicit teacher audit mode and manual generated-checkpoint cleanup required')
    if st['capacity_basis']!='uncompressed_design' or st['admission']!='require_sufficient':raise ValueError('capacity admission must not assume an unmeasured compression ratio')
    if not isinstance(st['archive_roots'],dict):raise ValueError('archive_roots must be an explicit mapping')
    ref=REFERENCE_ROOT.resolve()
    work=Path(c['output_dir']).resolve()
    for key,value in st['archive_roots'].items():
        if not isinstance(key,str) or not key or not key.replace('_','').replace('-','').isalnum() or key=='work':raise ValueError('invalid archive root name')
        if not isinstance(value,str) or not value:raise ValueError('archive destination must be explicitly supplied')
        destination=Path(value).resolve()
        if destination==Path(destination.anchor) or destination==PROJECT_ROOT or PROJECT_ROOT.is_relative_to(destination) or destination.is_relative_to(ref) or ref.is_relative_to(destination):raise ValueError('archive root overlaps protected reference/project')
        if destination.is_relative_to(work) or work.is_relative_to(destination):raise ValueError('work/archive roots cannot overlap')
    if c['blockwise']!=DEFAULTS['blockwise']:raise ValueError('v4 requires current-block-only training, no replay or final cumulative fit, frozen first-block scaler and fixed handoff')
    loss=c['loss']
    if loss['mode']!='mixed_position_teacher_surrogate_v1':raise ValueError('new schema requires mixed position/teacher response loss')
    if loss['s_loss']!='mse' or loss['position_loss']!='interval_mean_squared_distance':raise ValueError('normalized squared S and mean50 squared3D position loss required')
    if loss['alpha_formula']!='e2_over_e2_plus_e0sq_detached' or loss['alpha_e0_m']!=1000.:raise ValueError('alpha must use detached prestate error with e0=1000m')
    if loss['position_surrogate']!='pchip_search_response_v1' or loss['surrogate_out_of_support']!='error' or loss['response_schema']!='position-mse-pchip-v1':raise ValueError('explicit PCHIP response and fail-outside-support contract required')
    for key in ('s_scale','position_scale_m'):_finite(loss[key],key,0,True)
    for key in ('reject_failed_teacher','allow_budget_limited_teacher'):
        if not isinstance(loss[key],bool):raise ValueError(key+' must be boolean')
    return c

def require_training_choices(c):
    from .losses import require_loss_configuration
    return require_loss_configuration(c)

def load_config(path):
    path=Path(path).resolve();patch=read_json(path);_known(patch,DEFAULTS)
    c=merge(deepcopy(DEFAULTS),patch);c['config_path']=str(path)
    c['output_dir']=str((path.parent/c['output_dir']).resolve())
    for key in ('repo','data_dir','template','executable','brief_executable','build_manifest'):c['native'][key]=str((path.parent/c['native'][key]).resolve())
    c['storage']['archive_roots']={k:str((path.parent/Path(v)).resolve()) for k,v in c['storage']['archive_roots'].items()}
    return validate(c)
