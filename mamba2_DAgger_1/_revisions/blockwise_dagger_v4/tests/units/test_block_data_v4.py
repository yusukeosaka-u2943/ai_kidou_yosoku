"""Small inert-metadata block boundaries only. No trajectory or training flow."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import importlib
import pytest
from orbit_policy import SCHEMA,STORAGE_SCHEMA
from orbit_policy.block_data import BlockCatalogView,ensure_block_complete


@pytest.fixture(autouse=True)
def no_computation(monkeypatch):
    def fail(*a,**k):raise AssertionError('FORBIDDEN computation/stage in block-data helper')
    for module,names in [('collection',['collect_case','collect_cases','generate_reference','generate_episode']),
                         ('ml',['_fit','train_policies','_make_policy']),('search',['scalar_search','teacher_step']),
                         ('teacher',['label_interval']),('evaluation',['evaluate','validate_policy']),('rollout',['policy_rollout'])]:
        obj=importlib.import_module('orbit_policy.'+module)
        for name in names:monkeypatch.setattr(obj,name,fail)


def row(case_id,block='train-00000',generation=0,split='train',status='complete'):
    return dict(schema=SCHEMA,storage_schema=STORAGE_SCHEMA,case_id=case_id,split=split,
        generation=generation,status=status,block_id=block,t_TCG=100,rows=3,intervals=2,dense_rows=101,
        artifact_id=f'artifact-{case_id}-{generation}',sha256='a'*64,identity=f'id-{case_id}-{generation}',
        native_identity='inert-physics',reference_descriptor=dict(artifact_id='inert-reference-'+case_id),
        path='/inert/'+case_id+str(generation))


class Catalog:
    def __init__(self,rows):
        self.rows=deepcopy(rows);self.run_root=self.root=Path('/inert');self.artifacts=SimpleNamespace()
        self.queries=[];self.loaded=[];self.unscoped_lookups=0
    def iter_refs(self,split=None,maximum_generation=0,block_id=None):
        self.queries.append((split,maximum_generation,block_id))
        for record in self.rows:
            if record['status']=='complete' and record['generation']<=maximum_generation and (split is None or record['split']==split) and (block_id is None or record['block_id']==block_id):yield deepcopy(record)
    def load(self,record):
        self.loaded.append(deepcopy(record));return {k:deepcopy(record[k]) for k in ['case_id','split','generation','block_id']}
    def lookup(self,*a,**k):
        self.unscoped_lookups+=1;raise AssertionError('unscoped underlying lookup is forbidden')
    def count(self,split=None,generation=None,status='complete',block_id=None):
        return sum(r['status']==status and (split is None or r['split']==split) and (generation is None or r['generation']==generation) and (block_id is None or r['block_id']==block_id) for r in self.rows)


def catalog():
    return Catalog([row('old'),row('old',generation=1),row('new','train-00001'),row('new','train-00001',generation=1),
                    row('val','validation-00000',split='validation'),row('test','test-00000',split='test')])


def test_initial_view_selects_only_currentblock_gen0_by_SQL():
    c=catalog();v=BlockCatalogView(c,'train-00001',0)
    refs=list(v.iter_refs(split='train',maximum_generation=0))
    assert [(r['case_id'],r['generation']) for r in refs]==[('new',0)]
    assert c.queries==[('train',0,'train-00001')] and not c.loaded
    assert v.block_id=='train-00001' and v.maximum_generation==0 and v.is_block_catalog_view


def test_post_view_selects_currentblock_initial_and_DAgger_only():
    c=catalog();v=BlockCatalogView(c,'train-00001',1)
    assert [(r['case_id'],r['generation']) for r in v.iter_refs('train')]==[('new',0),('new',1)]
    assert v.count(split='train')==2 and v.count(split='train',generation=1)==1
    assert [(r['case_id'],r['generation']) for r in v.iter_refs('train',0)]==[('new',0)]


@pytest.mark.parametrize('action',[lambda v:v.iter_refs('train',1),lambda v:v.iter_refs('train',0,'train-00000'),lambda v:v.count('train',generation=1),lambda v:v.lookup('new',1)])
def test_initial_scope_cannot_be_broadened(action):
    c=catalog();v=BlockCatalogView(c,'train-00001',0)
    with pytest.raises(ValueError):
        result=action(v)
        if hasattr(result,'__next__'):list(result)
    assert not c.loaded


def test_oldblock_load_is_refused_before_underlying_array_IO():
    c=catalog();v=BlockCatalogView(c,'train-00001',1)
    with pytest.raises(ValueError,match='another train block'):v.load(row('old'))
    assert c.loaded==[] and not c.unscoped_lookups


def test_forged_block_field_on_old_artifact_is_refused_before_IO():
    c=catalog();v=BlockCatalogView(c,'train-00001',1)
    forged=row('old');forged['block_id']='train-00001'
    with pytest.raises(ValueError,match='canonical'):v.load(forged)
    assert c.loaded==[]
    assert all(q[2]=='train-00001' for q in c.queries if q[0]=='train')


def test_forged_artifact_on_current_case_is_refused_before_IO():
    c=catalog();v=BlockCatalogView(c,'train-00001',1)
    good=next(v.iter_refs('train'));good['artifact_id']='artifact-old-0'
    with pytest.raises(ValueError,match='canonical'):v.load(good)
    assert not c.loaded


def test_validation_baseline_lookup_and_read_are_available_without_train_replay():
    c=catalog();v=BlockCatalogView(c,'train-00001',0)
    ref=v.lookup('val',0);assert ref['split']=='validation'
    assert v.load(ref)['split']=='validation'
    assert not c.unscoped_lookups and not any(q[0]=='test' for q in c.queries)
    assert all(q[2]=='train-00001' for q in c.queries if q[0]=='train')
    assert v.lookup('old',0) is None
    assert not any(r['case_id']=='old' for r in c.loaded)


def test_identity_is_location_independent_and_training_default_excludes_test():
    c=catalog();v=BlockCatalogView(c,'train-00001',1)
    first=v.data_identity(maximum_generation=0,split='train')
    other=Catalog(c.rows)
    for r in other.rows:
        r['path']='/moved/'+r['case_id']
        if r['split']=='test':r['sha256']='b'*64
    w=BlockCatalogView(other,'train-00001',0)
    assert first==w.data_identity() and first!=v.data_identity(maximum_generation=1)
    assert not any(q[0]=='test' for q in c.queries)


def test_source_metadata_change_or_duplicate_is_not_silently_accepted():
    c=catalog();v=BlockCatalogView(c,'train-00001',0);list(v.iter_refs('train'))
    next(r for r in c.rows if r['case_id']=='new' and r['generation']==0)['sha256']='b'*64
    with pytest.raises(ValueError,match='metadata changed'):list(v.iter_refs('train'))
    c=Catalog([row('new','train-00001')]*2)
    with pytest.raises(ValueError,match='duplicate'):list(BlockCatalogView(c,'train-00001',0).iter_refs('train'))


def test_malicious_base_iterator_which_ignores_SQLfilter_fails_closed():
    c=catalog()
    c.iter_refs=lambda **kwargs:iter([row('old')])
    with pytest.raises(ValueError,match='another train block'):list(BlockCatalogView(c,'train-00001',0).iter_refs('train'))
    assert not c.loaded


def store():
    cases=[dict(id='new',case_id='new',split='train',block_id='train-00001',split_index=2000,patch=dict(epoch='artificial'))]
    return SimpleNamespace(contract=dict(duration_sec=100),complete=True,iter_block=lambda block:iter(deepcopy(cases)))


def test_block_completion_requires_exact_currentblock_generations_and_full_timegrid():
    c=catalog();s=store()
    assert ensure_block_complete(s,c,'train-00001',0)['episode_count']==1
    result=ensure_block_complete(s,c,'train-00001',1)
    assert result['case_count']==1 and result['episode_count']==2 and result['generations']==[0,1]
    assert c.loaded==[]


@pytest.mark.parametrize('change',[lambda c:c.rows.pop(3),lambda c:c.rows.append(row('extra','train-00001')),lambda c:c.rows[2].update(rows=2),lambda c:c.rows[2].update(dense_rows=100),lambda c:c.rows[2].update(t_TCG=50),lambda c:c.rows[2].update(sha256='bad')])
def test_missing_extra_or_bad_length_identity_block_stops(change):
    c=catalog();change(c)
    with pytest.raises(ValueError):ensure_block_complete(store(),c,'train-00001',1)
    assert not c.loaded


def test_unfinished_extra_record_is_not_marked_ready():
    c=catalog();c.rows.append(row('unexpected','train-00001',status='running'))
    with pytest.raises(ValueError,match='unfinished'):ensure_block_complete(store(),c,'train-00001',1)


def test_new_case_data_never_mutates_or_removes_prior_catalog_records():
    c=catalog();saved=deepcopy(c.rows);v=BlockCatalogView(c,'train-00001',1)
    for ref in v.iter_refs('train'):v.load(ref)
    assert c.rows==saved and [r['case_id'] for r in c.loaded]==['new','new']


def test_invalid_schema_or_case_plan_split_is_rejected():
    c=catalog();c.rows[2]['schema']='old-v3'
    with pytest.raises(ValueError,match='incompatible'):list(BlockCatalogView(c,'train-00001',0).iter_refs('train'))
    s=store();s.complete=False
    with pytest.raises(ValueError,match='incomplete'):ensure_block_complete(s,c,'train-00001',0)


def test_repeated_validation_lookup_does_not_rescan_or_rehash_train_metadata():
    c=catalog();c.rows.append(row('val2','validation-00000',split='validation'))
    v=BlockCatalogView(c,'train-00001',1)
    list(v.iter_refs('train'))
    assert v.lookup('val',0)['case_id']=='val'
    queries=list(c.queries)
    assert v.lookup('val2',0)['case_id']=='val2'
    assert c.queries==queries
    assert [q for q in c.queries if q[0]=='train']==[('train',1,'train-00001')]
    assert not c.loaded and not any(q[0]=='test' for q in c.queries)
