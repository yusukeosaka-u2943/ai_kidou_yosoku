"""Control-grid rows and dense position samples are deliberately distinct."""
from dataclasses import dataclass
import numpy as np
CONTROL_INTERVAL_SEC=50
HISTORY_POINTS=60

@dataclass(frozen=True)
class Grid:
    duration_sec:int=6000
    interval_sec:int=50
    def __post_init__(self):
        if isinstance(self.duration_sec,bool) or not isinstance(self.duration_sec,int) or self.duration_sec<50 or self.duration_sec%50:
            raise ValueError("duration must be a positive multiple of 50 TCG seconds")
        if self.interval_sec!=50:raise ValueError("absolute S is held for 50 TCG seconds")
    @property
    def interval_count(self):return self.duration_sec//50
    @property
    def decision_times(self):return np.arange(0,self.duration_sec,50,dtype=np.int64)
    @property
    def feature_times(self):return np.arange(0,self.duration_sec+1,50,dtype=np.int64)
    @property
    def sample_times(self):return np.arange(self.duration_sec+1,dtype=np.int64)

def history_counts(row,points=60):
    if isinstance(row,bool) or int(row)!=row or row<0 or points!=60:raise ValueError("history row index must be nonnegative, points=60")
    valid=min(int(row)+1,points)
    return valid,points-valid

def history_metadata(row,points=60):
    valid,padded=history_counts(row,points)
    return dict(first_TCG=max(0,int(row)-points+1)*50,last_TCG=int(row)*50,
                valid_points=valid,padded_points=padded,interval_sec=50,startup="repeat_initial_v1")

def governing_decision_row(endpoint):
    if isinstance(endpoint,bool) or int(endpoint)!=endpoint or endpoint<1:raise ValueError("positive integer sample endpoint required")
    return (int(endpoint)-1)//50
