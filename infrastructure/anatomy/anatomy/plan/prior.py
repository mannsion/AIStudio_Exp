"""The ANSUR II young (ages 18-25) joint Gaussian of body measures for one sex (plans/human/derived/ansur_cov.json, made by
tools/ansur/derive.py): conditioning on known measures, Mahalanobis distance and percentile of a body, whitened residuals.

Lengths are millimetres, mass kilograms (the columns are the ANSUR public file's, lower case)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .schema import Plan, PlanError


@dataclass(frozen=True)
class Prior:
    sex: str
    columns: tuple[str, ...]
    mean: np.ndarray  # (k,)
    cov: np.ndarray  # (k, k)
    n: int

    def index(self, column: str) -> int:
        try:
            return self.columns.index(column)
        except ValueError:
            raise KeyError(f"The {self.sex} prior has no column {column!r}.") from None

    def sd(self, column: str) -> float:
        i = self.index(column)
        return float(np.sqrt(self.cov[i, i]))

    def condition(self, known: Mapping[str, float]) -> "Prior":
        """The Gaussian of the remaining columns given the known ones (Schur complement); known columns not in the prior are ignored."""
        ks = [c for c in self.columns if c in known]
        if not ks:
            return self
        ki = [self.index(c) for c in ks]
        ri = [i for i in range(len(self.columns)) if i not in ki]
        s_kk = self.cov[np.ix_(ki, ki)]
        s_rk = self.cov[np.ix_(ri, ki)]
        dx = np.array([known[c] for c in ks], dtype=float) - self.mean[ki]
        gain = np.linalg.solve(s_kk, s_rk.T).T  # S_rk S_kk^-1
        mean = self.mean[ri] + gain @ dx
        cov = self.cov[np.ix_(ri, ri)] - gain @ s_rk.T
        cov = (cov + cov.T) / 2
        return Prior(self.sex, tuple(self.columns[i] for i in ri), mean, cov, self.n)

    def mahalanobis(self, values: Mapping[str, float]) -> tuple[float, int]:
        """(squared distance, dimensions used) over the columns present in values."""
        cols = [c for c in self.columns if c in values]
        if not cols:
            return 0.0, 0
        z = self.whiten(values, cols)
        return float(z @ z), len(cols)

    def percentile(self, d2: float, dims: int) -> float:
        """The chi-square CDF of d2 with dims degrees of freedom, times 100: how much of the young population lies closer."""
        if dims <= 0:
            return 0.0
        from scipy.stats import chi2
        return float(chi2.cdf(d2, dims) * 100.0)

    def whiten(self, values: Mapping[str, float], columns: Sequence[str]) -> np.ndarray:
        """L^-1 (x - mu) over `columns`, L the Cholesky factor of their covariance: residuals whose squared sum is the Mahalanobis distance."""
        idx = [self.index(c) for c in columns]
        x = np.array([values[c] for c in columns], dtype=float) - self.mean[idx]
        chol = np.linalg.cholesky(self.cov[np.ix_(idx, idx)])
        return np.linalg.solve(chol, x)


@lru_cache(maxsize=None)
def _load(path: str, sex: str) -> Prior:
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PlanError(f"The ANSUR covariance file {p} is missing (make it with tools/ansur/derive.py).") from None
    except ValueError as e:
        raise PlanError(f"The ANSUR covariance file {p} is not valid JSON: {e}") from None
    try:
        s = doc["sexes"][sex]
        mean, cov = np.array(s["mean"], dtype=float), np.array(s["cov"], dtype=float)
        columns = tuple(s["columns"])
        n = int(s["n"])
    except (KeyError, TypeError, ValueError) as e:
        raise PlanError(f"The ANSUR covariance file {p} has no usable sex {sex!r}: {e!r}") from None
    if cov.shape != (len(columns), len(columns)) or mean.shape != (len(columns),):
        raise PlanError(f"The ANSUR covariance file {p} has mismatched shapes for sex {sex!r}.")
    return Prior(sex, columns, mean, cov, n)


def load_prior(plan: Plan, sex: str) -> Prior:
    """The prior for `sex` ("F" or "M"), read once per file and sex."""
    return _load(str(plan.folder / "derived" / "ansur_cov.json"), sex)
