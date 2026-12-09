"""Tiny SQLite/registry fixtures only. No native, collection or training stage.

The shared autouse guards reject all real process/native/pipeline entry. Each
fixture lives in pytest's explicit temporary root; real run databases are never
opened by these tests. The only concurrency is short metadata writes.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import threading
import time

import pytest

from orbit_policy import sqlite_access as access
from orbit_policy.artifacts import ArtifactStore
from orbit_policy.storage import EpisodeCatalog


def test_64_parallel_progress_writers_and_artifact_registration(tmp_path):
    catalog=EpisodeCatalog(tmp_path/'parallel',create=True)
    barrier=threading.Barrier(64)
    def worker(index):
        barrier.wait(timeout=15)
        case=f'fixture_{index:03d}'
        for t in (0,50,100,150):
            catalog.set_progress(case,'validation',0,'running',t,block_id='validation-00000')
        path=catalog.root/(case+'.txt');path.write_text('isolated metadata fixture '+case)
        catalog.artifacts.register_file(path,'unit-fixture',metadata={'logical_key':case},block_id='validation-00000')
    with ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(worker,range(64)))
    assert catalog.count(status='running')==64
    assert all(catalog.lookup(f'fixture_{i:03d}')['t_TCG']==150 for i in range(64))
    assert len(list(catalog.artifacts.iter_artifacts('validation-00000')))==64
    for path in (catalog.path,catalog.artifacts.path):
        with access.database_connection(path) as db:
            assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'


def test_short_transactions_do_not_overlap_across_instances(tmp_path):
    path=tmp_path/'serial.sqlite3'
    with access.database_connection(path,write=True) as db:db.execute('CREATE TABLE t(i INTEGER PRIMARY KEY)')
    barrier=threading.Barrier(16);active=0;peak=0;guard=threading.Lock()
    def worker(index):
        nonlocal active,peak
        barrier.wait(timeout=10)
        with access.database_connection(path,write=True) as db:
            with guard:active+=1;peak=max(peak,active)
            try:
                time.sleep(.001)
                db.execute('INSERT INTO t VALUES(?)',(index,))
            finally:
                with guard:active-=1
    with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(worker,range(16)))
    assert peak==1
    with access.database_connection(path) as db:assert db.execute('SELECT count(*) FROM t').fetchone()[0]==16


def _initialized(path):
    with access.database_connection(path,write=True) as db:
        db.execute('CREATE TABLE t(i INTEGER PRIMARY KEY)')
        db.execute('INSERT INTO t VALUES(1)');db.execute('INSERT INTO t VALUES(2)')


def test_external_writer_lock_is_retried_and_then_succeeds(tmp_path,monkeypatch):
    path=tmp_path/'external.sqlite3';_initialized(path)
    external=sqlite3.connect(path,isolation_level=None,timeout=.01)
    external.execute('BEGIN IMMEDIATE');external.execute('INSERT INTO t VALUES(3)')
    busy=threading.Event();sleep=access._sleep
    def observe(seconds):busy.set();sleep(seconds)
    monkeypatch.setattr(access,'_sleep',observe)
    def writer():
        with access.database_connection(path,write=True,lock_wait_seconds=3) as db:db.execute('INSERT INTO t VALUES(4)')
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(writer)
        try:
            assert busy.wait(2),'retry was not exercised'
            external.commit();future.result(timeout=4)
        finally:external.close()
    with access.database_connection(path) as db:assert [r[0] for r in db.execute('SELECT i FROM t ORDER BY i')]==[1,2,3,4]


def test_commit_busy_is_retried_without_losing_transaction(tmp_path,monkeypatch):
    path=tmp_path/'commit.sqlite3';_initialized(path)
    external=sqlite3.connect(path,isolation_level=None,timeout=.01)
    cursor=external.execute('SELECT i FROM t ORDER BY i');assert cursor.fetchone()==(1,)
    busy=threading.Event();sleep=access._sleep
    def observe(seconds):busy.set();sleep(seconds)
    monkeypatch.setattr(access,'_sleep',observe)
    def writer():
        with access.database_connection(path,write=True,lock_wait_seconds=3) as db:db.execute('INSERT INTO t VALUES(3)')
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(writer)
        try:
            assert busy.wait(2),'commit retry was not exercised'
            cursor.close();external.close();future.result(timeout=4)
        finally:
            try:cursor.close();external.close()
            except sqlite3.Error:pass
    with access.database_connection(path) as db:assert db.execute('SELECT count(*) FROM t').fetchone()[0]==3


def test_persistent_lock_has_bounded_explicit_failure_and_preserves_rows(tmp_path):
    path=tmp_path/'timeout.sqlite3';_initialized(path)
    external=sqlite3.connect(path,isolation_level=None,timeout=.01);external.execute('BEGIN IMMEDIATE')
    entered=False
    try:
        with pytest.raises(access.LockWaitExpired,match='lock wait exceeded') as caught:
            with access.database_connection(path,write=True,lock_wait_seconds=.06) as db:
                entered=True;db.execute('INSERT INTO t VALUES(3)')
        assert isinstance(caught.value.__cause__,sqlite3.OperationalError) and not entered
    finally:external.rollback();external.close()
    with access.database_connection(path) as db:assert db.execute('SELECT count(*) FROM t').fetchone()[0]==2


def test_non_lock_errors_are_not_retried_and_transaction_rolls_back(tmp_path,monkeypatch):
    path=tmp_path/'rollback.sqlite3';_initialized(path)
    monkeypatch.setattr(access,'_sleep',lambda *_:pytest.fail('non-lock failure must not be retried'))
    with pytest.raises(sqlite3.OperationalError,match='no such table'):
        with access.database_connection(path,write=True) as db:
            db.execute('INSERT INTO t VALUES(3)');db.execute('INSERT INTO missing VALUES(1)')
    with access.database_connection(path) as db:assert db.execute('SELECT count(*) FROM t').fetchone()[0]==2
    with pytest.raises(sqlite3.IntegrityError):
        with access.database_connection(path,write=True) as db:db.execute('INSERT INTO t VALUES(1)')


def test_reader_is_query_only_and_missing_file_is_not_created(tmp_path):
    missing=tmp_path/'missing.sqlite3'
    with pytest.raises(FileNotFoundError):
        with access.database_connection(missing):pytest.fail('unexpected DB')
    assert not missing.exists()
    path=tmp_path/'readonly.sqlite3';_initialized(path)
    with access.database_connection(path) as db:
        with pytest.raises(sqlite3.OperationalError,match='readonly'):db.execute('INSERT INTO t VALUES(3)')


def test_existing_failed_progress_survives_reopen_and_can_resume(tmp_path):
    root=tmp_path/'resume';catalog=EpisodeCatalog(root,create=True)
    catalog.set_progress('fixture','validation',0,'failed',50,error='original fixture interruption',block_id='validation-00000')
    before=catalog.lookup('fixture')
    reopened=EpisodeCatalog(root,create=True)
    assert reopened.lookup('fixture')==before
    reopened.set_progress('fixture','validation',0,'running',100)
    assert reopened.lookup('fixture')['t_TCG']==100 and reopened.lookup('fixture')['block_id']=='validation-00000'


def test_artifact_iterator_releases_DB_before_yielding(tmp_path,monkeypatch):
    monkeypatch.setattr(access,'PAGE_ROWS',1);monkeypatch.setattr(access,'LOCK_WAIT_SECONDS',.5)
    root=tmp_path/'iterator';root.mkdir();store=ArtifactStore(root,create=True)
    paths=[]
    for i in range(3):
        path=root/(str(i)+'.txt');path.write_text(str(i));paths.append(path)
        store.register_file(path,'unit',metadata={'logical_key':str(i)},block_id='train-00000')
    iterator=store.iter_artifacts();first=next(iterator)
    def same_artifact_writer():
        return store.register_file(paths[2],'unit',metadata={'logical_key':'2'},block_id='train-00000')
    with ThreadPoolExecutor(max_workers=1) as pool:pool.submit(same_artifact_writer).result(timeout=3)
    all_rows=[first,*iterator]
    assert len({r['artifact_id'] for r in all_rows})==3


def test_episode_iterator_paging_order_filters_and_no_duplicates(tmp_path,monkeypatch):
    monkeypatch.setattr(access,'PAGE_ROWS',2);monkeypatch.setattr(access,'LOCK_WAIT_SECONDS',.5)
    catalog=EpisodeCatalog(tmp_path/'pages',create=True)
    # Artificial catalog rows only: deliberately bypass physical completion in
    # this iterator unit, with _record reduced to JSON decoding below.
    fixtures=[(None,0,'a','train'),('train-00000',0,'c','train'),('train-00000',1,'c','train'),
              ('train-00001',0,'b','train'),('validation-00000',0,'v','validation')]
    with catalog._connection(True) as db:
        for block,generation,case,split in fixtures:
            payload=json.dumps(dict(case_id=case,generation=generation,block_id=block))
            db.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?)',(case,generation,split,'complete',6000,payload,block))
    monkeypatch.setattr(catalog,'_record',lambda row:json.loads(row['payload']))
    iterator=catalog.iter_refs(maximum_generation=1);first=next(iterator)
    def writer():catalog.set_progress('progress-only','train',0,'running',50,block_id='train-00000')
    with ThreadPoolExecutor(max_workers=1) as pool:pool.submit(writer).result(timeout=3)
    rows=[first,*iterator]
    assert [(r['block_id'],r['generation'],r['case_id']) for r in rows]==[(b,g,c) for b,g,c,_ in fixtures]
    selected=list(catalog.iter_refs(split='train',maximum_generation=1,block_id='train-00000'))
    assert [(x['case_id'],x['generation']) for x in selected]==[('c',0),('c',1)]


def test_lock_queue_wait_is_bounded(tmp_path):
    path=tmp_path/'queue.sqlite3';_initialized(path)
    access._GATE.acquire()
    def waiter():
        with access.database_connection(path,write=True,lock_wait_seconds=.03):pytest.fail('queue entered')
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(access.LockWaitExpired,match='queue wait exceeded'):pool.submit(waiter).result(timeout=2)
    finally:access._GATE.release()
