"""Train-only labels from independent fifty-second candidate trials.

No collection or evaluation entry point lives here: validation/test collection
never imports or calls this module. Candidate endpoints are diagnostics only.
"""
import math

from .search import teacher_step


def label_interval(config, case, sim, t, state, previous_S, reference_at, *, history=None):
    if case.get("split") != "train":
        raise ValueError("teacher search is forbidden for validation/test")
    label, _, record = teacher_step(sim, t, state.copy(), previous_S, reference_at,
                                    config["search"], history=history,
                                    end_time=int(config["duration_sec"]))
    valid = bool(record["valid"] and record["identifiable"] and math.isfinite(label))
    return {"teacher_S": float(label) if valid else float("nan"),
            "teacher_valid": valid, "teacher_identifiable": bool(record["identifiable"]),
            "record": record}
