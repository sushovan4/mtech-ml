"""Four failure predictors from a vendor, for Session 1 of the Lance College AI/ML Workshop.

Treat this file as closed. Tonight you judge the boxes only by what they predict: give one a
table of machine runs (columns torque_Nm, tool_wear_min, line) and it returns one label per
run, 1 = will fail, 0 = will not. You may read this file afterward.
"""

from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_COLS = ["torque_Nm", "tool_wear_min", "line"]


def _check(runs):
    missing = [c for c in _COLS if c not in runs.columns]
    if missing:
        raise ValueError(f"the box needs the columns {_COLS}; missing {missing}")


def box_A(runs):
    """Predict failures (1) or not (0) for a table of runs."""
    _check(runs)
    return np.zeros(len(runs), dtype=int)


_vendor = pd.read_csv(_HERE / "vendor-runs.csv")
_memory = _vendor[["torque_Nm", "tool_wear_min"]].to_numpy() / [10, 25]
_answers = _vendor["failed"].to_numpy()


def box_B(runs):
    """Predict failures (1) or not (0) for a table of runs."""
    _check(runs)
    x = runs[["torque_Nm", "tool_wear_min"]].to_numpy() / [10, 25]
    nearest = np.array([((_memory - row) ** 2).sum(1).argmin() for row in x])
    return _answers[nearest]


def box_C(runs):
    """Predict failures (1) or not (0) for a table of runs."""
    _check(runs)
    return ((runs["line"] == 2) & (runs["tool_wear_min"] > 130)).astype(int).to_numpy()


def box_D(runs):
    """Predict failures (1) or not (0) for a table of runs."""
    _check(runs)
    return ((runs["tool_wear_min"] > 190) | (runs["torque_Nm"] > 62)).astype(int).to_numpy()


# How the boxes work, for after the session:
#   A  never predicts a failure.
#   B  memorized the vendor's 2,000 runs and answers with the label of the most similar one.
#   C  learned the line: worn tools (over 130 min) on line 2 fail. True in month 1 only.
#   D  very worn tools (over 190 min) or very high torque (over 62 N m) fail.
