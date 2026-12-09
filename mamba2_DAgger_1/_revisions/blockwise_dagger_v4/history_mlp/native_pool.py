"""A failed candidate process can be restarted without resetting orbit state."""
import time
from .simulator import FortranSimulator
from .parallel import check_cancelled


class NativeSession:
    def __init__(self, config, case, work, model="DTM2020"):
        self.args = (config, case, work)
        self.model = model
        self.sim = None
        self.calls = 0
        self.request_seconds = 0.
        self.starts = 0
        self.manifests = []
        self._open()
        self.initial_state = self.sim.initial_state.copy()
        self.epoch_utc = self.sim.epoch_utc
        self.total_seconds = self.sim.total_seconds

    def _open(self):
        self.sim = FortranSimulator(*self.args, model=self.model)
        self.starts += 1
        self.manifests.append(self.sim.manifest)

    def request(self, t0, t1, state, S):
        check_cancelled()
        if self.sim is None:
            self._open()
        start = time.perf_counter()
        self.calls += 1
        try:
            result = self.sim._request(t0, t1, state, S)
            self.last_audit = self.sim.last_audit
            return result
        except (ValueError, RuntimeError, TimeoutError, OSError):
            self.sim.close()
            self.sim = None
            raise
        finally:
            self.request_seconds += time.perf_counter()-start

    def propagate(self, t0, t1, state, S):
        return self.request(t0,t1,state,S)[0]

    def density(self, t, state):
        return self.request(t,t,state,1.)[1]

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
