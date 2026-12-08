"""Software integration fixture ONLY. Not a physical orbit/space-weather model."""
import math
import numpy as np


class MockSession:
    def __init__(self, config, case, work, model="DTM2020"):
        self.config, self.case, self.model = config, case, model
        self.initial_state = np.array([6.8e6, 0., 1.e4, 0., 7500., 0.])
        self.total_seconds = config["duration_sec"]
        self.epoch_utc = case["patch"]["utc_start"]
        self.calls = 0
        self.request_seconds = 0.
        self.last_audit = {}
        self.manifests = [dict(backend="analytic_mock_TEST_ONLY", case_id=case["id"],
                               schema="position-fixture-v3", model=model)]

    def propagate(self,t0,t1,state,S):
        if not np.isfinite(S):
            raise ValueError("invalid mock S")
        self.calls += 1
        dt=t1-t0
        coefficient = 1.3 if self.model.lower().startswith("nrl") else S
        acceleration=np.array([-0.01 + .001*coefficient, 0., 0.])
        state=np.asarray(state,dtype=float)
        result=np.r_[state[:3]+dt*state[3:]+.5*dt*dt*acceleration,
                     state[3:]+dt*acceleration]
        self.last_audit=dict(t=t1,raw_density=1e-12,effective_density=S*1e-12,applied_S=S)
        return result

    def density(self,t,state):
        return 1e-12

    def feature_observation(self,t,state):
        if self.model.lower().startswith("nrl"):
            raise ValueError("DTM state only")
        longitude=math.degrees(math.atan2(state[1],state[0]))
        return dict(t=t,raw_density=1e-12,atmosphere=[(t/3600+longitude/15)%24,120.,4.,5.],
                    audit=dict(backend="mock_TEST_ONLY"))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
