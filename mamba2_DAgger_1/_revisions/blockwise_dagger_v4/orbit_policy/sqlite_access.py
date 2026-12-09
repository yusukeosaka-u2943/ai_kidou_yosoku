"""Short serialized SQLite transactions; physics and file IO stay outside.

Keep the existing journal format. A process-wide gate covers each short DB
transaction; BEGIN IMMEDIATE acquires the write reservation before any SELECT.
SQLite BUSY/LOCKED is retried with bounded backoff, including at COMMIT. Other
errors propagate, and failed transactions are rolled back, never marked done.
"""
from contextlib import contextmanager
import logging
import math
from pathlib import Path
import sqlite3
import threading
import time

LOCK_WAIT_SECONDS=120.0
BUSY_SLICE_SECONDS=0.1
PAGE_ROWS=256
_GATE=threading.RLock()
_sleep=time.sleep
_log=logging.getLogger(__name__)


def _is_lock_error(error):
    code=getattr(error,'sqlite_errorcode',None)
    if code is not None:
        return code & 0xff in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED)
    text=str(error).lower()
    return text in ('database is locked','database table is locked','database schema is locked') or text.startswith('database table is locked:')


class LockWaitExpired(sqlite3.OperationalError):
    """Persistent contention remains an explicit failure, not fake completion."""


class RetryingConnection(sqlite3.Connection):
    lock_wait_seconds=LOCK_WAIT_SECONDS
    database_path='<database>'

    def _retry(self,operation,label):
        started=time.monotonic();delay=.01;attempt=0
        while True:
            try:return operation()
            except sqlite3.OperationalError as error:
                if not _is_lock_error(error):raise
                elapsed=time.monotonic()-started
                remaining=self.lock_wait_seconds-elapsed
                if remaining<=0:
                    raise LockWaitExpired(f'SQLite lock wait exceeded {self.lock_wait_seconds:g}s during {label}: {self.database_path}') from error
                if attempt==0:
                    _log.warning('Waiting for SQLite lock during %s: %s',label,self.database_path)
                _sleep(min(delay,remaining));delay=min(delay*2,.25);attempt+=1

    def execute(self,sql,parameters=(),/):
        execute=super().execute
        return self._retry(lambda:execute(sql,parameters),'statement')

    def commit(self):
        commit=super().commit
        return self._retry(commit,'commit')


@contextmanager
def database_connection(path,write=False,*,lock_wait_seconds=None):
    """One connection per transaction, closed before releasing the shared gate.

    Caller must not yield external work while retaining a cursor/connection.
    Paginated iterators close their DB scope before yielding each page's rows.
    """
    path=Path(path).resolve()
    wait=LOCK_WAIT_SECONDS if lock_wait_seconds is None else lock_wait_seconds
    if isinstance(wait,bool) or not isinstance(wait,(int,float)) or not math.isfinite(wait) or wait<=0:
        raise ValueError('positive finite SQLite lock wait required')
    if write:
        from .contracts import ensure_output_path
        path=ensure_output_path(path)
    elif not path.is_file():raise FileNotFoundError(path)
    if not _GATE.acquire(timeout=float(wait)):
        raise LockWaitExpired(f'SQLite access queue wait exceeded {wait:g}s: {path}')
    db=None
    try:
        options=dict(timeout=min(BUSY_SLICE_SECONDS,float(wait)),isolation_level=None,factory=RetryingConnection)
        if write or str(path).startswith('\\'):
            db=sqlite3.connect(str(path),**options)
        else:db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,**options)
        db.database_path=str(path);db.lock_wait_seconds=float(wait);db.row_factory=sqlite3.Row
        if write:
            db.execute('BEGIN IMMEDIATE')
        else:db.execute('PRAGMA query_only=ON')
        yield db
        if write:db.commit()
    except BaseException as error:
        if db is not None and db.in_transaction:
            try:db.rollback()
            except sqlite3.Error as rollback_error:error.add_note('SQLite rollback failed: '+str(rollback_error))
        raise
    finally:
        try:
            if db is not None:db.close()
        finally:_GATE.release()
