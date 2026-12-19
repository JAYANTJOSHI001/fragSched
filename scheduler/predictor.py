"""
scheduler/predictor.py
──────────────────────
Online cost and error predictor bootstrapped from cheap HF-level probes.

Key ideas:
  - Run HF first on every fragment (mandatory, cheapest ~20% of MP2 cost).
  - Use (n_heavy, n_basis, hf_wall_time) to predict:
      cost_mp2       = predicted wall time for MP2 in seconds
      cost_mp2_pair  = predicted wall time for MP2+pair
      error_hf       = |E_hf - E_mp2| / n_heavy   (normalised error if we stop at HF)
      error_mp2      = |E_mp2 - E_mp2_pair| / n_heavy
  - Start with physics-based power-law prior:
      cost_mp2 ≈ k * n_basis^5   (MP2 formal scaling)
      error_hf ≈ c * n_heavy^0.5  (empirical)
  - Update via online Ridge regression as real tasks complete.

Predictor quality determines scheduler quality — this is where
the 'learning' contribution lives.
"""

from __future__ import annotations
import math
import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class CostErrorEstimate:
    fidelity:        str
    predicted_cost_s:  float   # wall time in seconds
    predicted_error_ha: float  # energy error vs next fidelity level
    confidence:      float    # 0-1, based on training set size


@dataclass
class PredictorState:
    """Serialisable predictor state for checkpoint/restore."""
    history:         list = field(default_factory=list)
    n_trained:       int = 0


class FidelityPredictor:
    """
    Predicts cost and error for MP2 and MP2+pair fidelity levels
    from HF-level probes. Updated online as tasks complete.

    Feature vector for each fragment (after HF completes):
      [n_heavy, n_basis, log(n_basis), hf_wall_time_s, log(hf_wall_time_s)]

    Targets (one model per target):
      mp2_cost_s, mp2_pair_cost_s, hf_error_ha, mp2_error_ha
    """

    # Physics-based prior constants (calibrated on STO-3G runs,
    # will be overridden quickly by real 6-31G* data)
    _PRIOR = {
        "mp2_cost_s":      lambda nb: 0.001 * nb**2.5,   # conservative
        "mp2_pair_cost_s": lambda nb: 0.002 * nb**2.5,
        "hf_error_ha":     lambda nh: 0.05 * nh**0.3,
        "mp2_error_ha":    lambda nh: 0.005 * nh**0.3,
    }

    def __init__(self, min_train: int = 5, alpha: float = 1.0):
        """
        min_train: minimum completed tasks before ML model replaces prior.
        alpha: Ridge regularisation strength.
        """
        self.min_train = min_train
        self.alpha     = alpha
        self.history   = []          # list of completed task dicts
        self._models   = {}          # target_name -> (Ridge, StandardScaler)

    # ── Public API ────────────────────────────────────────────────────────

    def predict(self,
                n_heavy: int,
                n_basis: int,
                hf_wall_time_s: float,
                ) -> dict[str, CostErrorEstimate]:
        """
        Return cost and error predictions for mp2 and mp2_pair,
        given a fragment that has already completed HF.
        """
        n_trained = sum(1 for h in self.history if h.get("fidelity") in ("mp2", "mp2_pair"))
        use_ml    = n_trained >= self.min_train

        estimates = {}

        if use_ml:
            feats = self._features(n_heavy, n_basis, hf_wall_time_s)
            conf  = min(1.0, n_trained / 20.0)

            for fidelity, cost_key, err_key in [
                ("mp2",      "mp2_cost_s",      "hf_error_ha"),
                ("mp2_pair", "mp2_pair_cost_s", "mp2_error_ha"),
            ]:
                cost  = self._ml_predict(cost_key, feats)
                error = self._ml_predict(err_key,  feats)
                estimates[fidelity] = CostErrorEstimate(
                    fidelity=fidelity,
                    predicted_cost_s=max(1.0, cost),
                    predicted_error_ha=max(0.0, error),
                    confidence=conf,
                )
        else:
            # Prior-based predictions
            for fidelity, cost_key, err_key, size_arg in [
                ("mp2",      "mp2_cost_s",      "hf_error_ha",  n_basis),
                ("mp2_pair", "mp2_pair_cost_s", "mp2_error_ha", n_basis),
            ]:
                cost_fn  = self._PRIOR[cost_key]
                error_fn = self._PRIOR[err_key]
                estimates[fidelity] = CostErrorEstimate(
                    fidelity=fidelity,
                    predicted_cost_s=max(1.0, cost_fn(n_basis)),
                    predicted_error_ha=max(0.0, error_fn(n_heavy)),
                    confidence=0.1,  # low confidence = prior
                )

        return estimates

    def update(self, task_result) -> None:
        """
        Update predictor with a completed task.
        task_result: TaskResult from chemistry/tasks.py.
        """
        if not task_result.success:
            return

        record = {
            "fidelity":        task_result.fidelity,
            "n_heavy":         task_result.n_heavy_atoms,
            "n_basis":         task_result.n_basis,
            "wall_time_s":     task_result.wall_time_s,
            "hf_energy_ha":    task_result.hf_energy_ha,
            "energy_ha":       task_result.energy_ha,
            "mp2_corr_ha":     task_result.mp2_corr_ha,
        }
        self.history.append(record)
        self._refit()

    def marginal_value(self,
                       n_heavy: int,
                       n_basis: int,
                       hf_wall_time_s: float,
                       current_fidelity: str = "hf",
                       ) -> dict[str, float]:
        """
        Compute marginal error reduction per unit cost for upgrading
        from current_fidelity to each higher fidelity.

        Returns {fidelity: (error_reduction_ha / additional_cost_s)}
        Higher = better return on investment.
        """
        estimates  = self.predict(n_heavy, n_basis, hf_wall_time_s)
        hf_cost_s  = hf_wall_time_s

        values = {}
        for fidelity, est in estimates.items():
            additional_cost = max(0.1, est.predicted_cost_s - hf_cost_s)
            values[fidelity] = est.predicted_error_ha / additional_cost
        return values

    # ── Internal ──────────────────────────────────────────────────────────

    def _features(self, n_heavy, n_basis, hf_wall_time_s) -> np.ndarray:
        return np.array([
            n_heavy,
            n_basis,
            math.log(max(1, n_basis)),
            hf_wall_time_s,
            math.log(max(0.001, hf_wall_time_s)),
            n_basis ** 2,            # captures quadratic scaling
        ]).reshape(1, -1)

    def _refit(self) -> None:
        """Refit all Ridge models from history."""
        records = [h for h in self.history if h.get("fidelity") in ("mp2", "mp2_pair")]
        if len(records) < self.min_train:
            return

        # Build feature matrix
        X = np.array([
            self._features(h["n_heavy"], h["n_basis"], h["wall_time_s"] * 0.2)[0]
            for h in records
        ])

        # Build target vectors
        target_defs = {
            "mp2_cost_s": lambda h: h["wall_time_s"] if h["fidelity"] == "mp2" else None,
            "mp2_pair_cost_s": lambda h: h["wall_time_s"] if h["fidelity"] == "mp2_pair" else None,
            "hf_error_ha": lambda h: (abs(h["hf_energy_ha"] - h["energy_ha"]) / max(1, h["n_heavy"])
                                       if h["fidelity"] in ("mp2", "mp2_pair") else None),
            "mp2_error_ha": lambda h: (abs(h["mp2_corr_ha"]) / max(1, h["n_heavy"])
                                        if h["fidelity"] == "mp2_pair" and h["mp2_corr_ha"] else None),
        }

        for name, fn in target_defs.items():
            ys    = []
            xs    = []
            for i, h in enumerate(records):
                val = fn(h)
                if val is not None:
                    ys.append(val)
                    xs.append(X[i])
            if len(ys) < 3:
                continue
            Xt   = np.array(xs)
            yt   = np.array(ys)
            scaler = StandardScaler()
            Xts    = scaler.fit_transform(Xt)
            model  = Ridge(alpha=self.alpha)
            model.fit(Xts, yt)
            self._models[name] = (model, scaler)

    def _ml_predict(self, target_name: str, feats: np.ndarray) -> float:
        if target_name not in self._models:
            return 0.0
        model, scaler = self._models[target_name]
        return float(model.predict(scaler.transform(feats))[0])

    def state(self) -> PredictorState:
        return PredictorState(history=self.history,
                               n_trained=len(self.history))

    def load_state(self, state: PredictorState) -> None:
        self.history = state.history
        self._refit()
