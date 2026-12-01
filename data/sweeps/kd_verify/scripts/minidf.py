"""Tiny pandas stand-in (env pandas is broken: missing pytz)."""
import csv
import numpy as np

def _conv(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v

class Col(np.ndarray):
    def mean(self, *a, **k): return float(np.nanmean(np.asarray(self, float))) if len(self) else float("nan")
    def min(self, *a, **k): return float(np.nanmin(np.asarray(self, float)))
    def max(self, *a, **k): return float(np.nanmax(np.asarray(self, float)))
    def isin(self, vals): return np.isin(np.asarray(self), list(vals))
    @property
    def iloc(self): return np.asarray(self)

class Row(dict):
    __getattr__ = dict.__getitem__

class DF:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getattr__(self, k):
        if k == "rows": raise AttributeError
        return np.array([r.get(k, float("nan")) for r in self.rows], dtype=object).view(Col)
    def __getitem__(self, mask): return DF([r for r, m in zip(self.rows, mask) if m])
    def sort_values(self, k): return DF(sorted(self.rows, key=lambda r: r[k]))
    def iterrows(self): return ((i, Row(r)) for i, r in enumerate(self.rows))

def read_csv(p):
    with open(p) as fh:
        return DF([{k: _conv(v) for k, v in r.items()} for r in csv.DictReader(fh)])
