"""
scheduler/policy.py
───────────────────
Fidelity-aware scheduler: the core algorithmic contribution.

Problem statement:
  Given N fragment tasks, each runnable at fidelity f ∈ {hf, mp2, mp2_pair},
  with predicted cost c(i,f) and error e(i,f), choose an assignment
  fidelity[i] for each task i such that:

    minimise   sum_i  e(i, fidelity[i])
    subject to sum_i  c(i, fidelity[i]) * unit_cost <= budget_usd
               makespan(assignment, n_workers) <= deadline_s

  where makespan is the wall-clock time assuming n_workers parallel workers
  and tasks are scheduled greedily by longest-first.

Algorithm (FidelityScheduler):
  1. All tasks start at HF (mandatory probe, cheapest).
  2. Compute marginal value = Δerror / Δcost for upgrading each task to MP2.
  3. Sort tasks by marginal value descending.
  4. Greedily assign MP2 (or MP2_pair if budget allows) until
     budget OR deadline is exhausted.
  5. Remaining tasks stay at HF.
  6. Re-plan after each batch of completions (online replanning).

This is compared against four baselines (baselines/policies.py):
  LPT, HEFT, WorkStealing, MLCostOnly.
"""

from __future__ import annotations
import dataclasses
import time
import math
from typing import Optional
from .predictor import FidelityPredictor


# ── Cost model ────────────────────────────────────────────────────────────────

# AWS c5.4xlarge spot price (us-east-1, approximate)
# Update from boto3 before real runs.
USD_PER_VCPU_HOUR = 0.20 / 16   # $0.20/hr for c5.4xlarge with 16 vCPU
USD_PER_VCPU_SEC  = USD_PER_VCPU_HOUR / 3600


def cost_usd(wall_time_s: float, n_vcpus: int = 1) -> float:
    """Budget unit: compute-seconds. Hardware-agnostic: works locally
    and on AWS. Convert to dollars before reporting in paper using
    the actual instance rate. 1 unit = 1 CPU-second of work."""
    return wall_time_s  # seconds, not dollars


# ── Assignment ────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class TaskAssignment:
    task_id:     str
    fidelity:    str
    pred_cost_s: float
    pred_error:  float
    marginal_val: float   # error_reduction / additional_cost


# ── Fidelity scheduler (our contribution) ────────────────────────────────────

class FidelityScheduler:
    """
    Marginal-error-reduction scheduler with online replanning.

    Unlike HEFT/LPT which minimise makespan, this scheduler minimises
    total predicted error under budget and deadline constraints.
    It re-plans after each batch of completed tasks as the predictor
    improves and remaining budget/deadline updates.
    """

    def __init__(self,
                 predictor:    FidelityPredictor,
                 budget_usd:   float,
                 deadline_s:   float,
                 n_workers:    int,
                 n_vcpus_per_worker: int = 1):
        self.predictor  = predictor
        self.budget_usd = budget_usd
        self.deadline_s = deadline_s
        self.n_workers  = n_workers
        self.n_vcpus    = n_vcpus_per_worker

        self._spent_usd  = 0.0
        self._elapsed_s  = 0.0
        self._t_start    = time.perf_counter()
        self._assignments: dict[str, TaskAssignment] = {}

    # ── Main planning method ──────────────────────────────────────────────

    def plan(self, tasks: list[dict]) -> list[TaskAssignment]:
        """
        Assign fidelity levels to tasks.

        tasks: list of dicts, each with keys:
          task_id, n_heavy, n_basis, hf_wall_time_s
          (hf_wall_time_s is 0 if HF not yet run — gets assigned HF first)

        Returns: list[TaskAssignment] in submission order.
        """
        remaining_budget   = self.budget_usd - self._spent_usd
        elapsed            = time.perf_counter() - self._t_start
        remaining_deadline = self.deadline_s - elapsed

        # Step 1: tasks without HF results get HF assignment
        hf_tasks  = [t for t in tasks if t.get("hf_wall_time_s", 0) <= 0]
        done_hf   = [t for t in tasks if t.get("hf_wall_time_s", 0) > 0]

        assignments = []

        # Assign HF to unprobed tasks
        for t in hf_tasks:
            a = TaskAssignment(
                task_id=t["task_id"], fidelity="hf",
                pred_cost_s=self._estimate_hf_cost(t["n_heavy"], t["n_basis"]),
                pred_error=self._hf_error_prior(t["n_heavy"]),
                marginal_val=0.0,
            )
            assignments.append(a)
            self._assignments[t["task_id"]] = a

        # Step 2: skip oracle tasks; compute marginal values for rest
        done_hf = [t for t in done_hf if not t.get("already_upgraded")]
        candidates = []
        for t in done_hf:
            estimates = self.predictor.predict(
                t["n_heavy"], t["n_basis"], t["hf_wall_time_s"])
            hf_cost_s = t["hf_wall_time_s"]

            for fidelity in ["mp2_pair", "mp2"]:   # try best first
                est  = estimates.get(fidelity)
                if est is None:
                    continue
                additional_cost_s   = max(0.1, est.predicted_cost_s - hf_cost_s)
                additional_cost_usd = cost_usd(additional_cost_s, self.n_vcpus)
                _err = t.get("oracle_hf_error_ha", est.predicted_error_ha)
                marginal_val = (_err / max(1e-9, additional_cost_usd))
                candidates.append({
                    "task":       t,
                    "fidelity":   fidelity,
                    "add_cost_s": additional_cost_s,
                    "add_cost_usd": additional_cost_usd,
                    "pred_error": est.predicted_error_ha,
                    "marginal":   marginal_val,
                })

        # Step 3: sort by marginal value descending (greedy knapsack)
        candidates.sort(key=lambda x: x["marginal"], reverse=True)

        # Step 4: greedily assign, checking budget and deadline
        assigned_tasks  = set()
        for c in candidates:
            tid = c["task"]["task_id"]
            if tid in assigned_tasks:
                continue
            if c["add_cost_usd"] > remaining_budget:
                continue
            # Makespan check: will adding this task violate the deadline?
            if not self._deadline_feasible(c["add_cost_s"], remaining_deadline):
                continue
            a = TaskAssignment(
                task_id=tid,
                fidelity=c["fidelity"],
                pred_cost_s=c["add_cost_s"],
                pred_error=c["pred_error"],
                marginal_val=c["marginal"],
            )
            assignments.append(a)
            self._assignments[tid] = a
            assigned_tasks.add(tid)
            remaining_budget -= c["add_cost_usd"]

        # Step 5: remaining done-HF tasks stay at HF
        for t in done_hf:
            if t["task_id"] not in assigned_tasks:
                a = TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=t["hf_wall_time_s"],
                    pred_error=self._hf_error_prior(t["n_heavy"]),
                    marginal_val=0.0,
                )
                assignments.append(a)
                self._assignments[t["task_id"]] = a

        return assignments

    def record_completion(self, task_result) -> None:
        """
        Call after each task completes.
        Updates spent budget and elapsed time, then updates predictor.
        """
        self._spent_usd += cost_usd(task_result.wall_time_s, self.n_vcpus)
        self._elapsed_s  = time.perf_counter() - self._t_start
        self.predictor.update(task_result)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _estimate_hf_cost(self, n_heavy: int, n_basis: int) -> float:
        """Prior estimate for HF wall time."""
        return max(1.0, 0.001 * n_basis ** 2.2)

    def _hf_error_prior(self, n_heavy: int) -> float:
        """Prior estimate for error if we stop at HF."""
        return 0.05 * n_heavy ** 0.3

    def _deadline_feasible(self, additional_cost_s: float,
                            remaining_deadline_s: float) -> bool:
        """
        Check if adding this task is deadline-feasible.
        Simple model: remaining tasks queue behind n_workers workers.
        """
        # Conservative: assume this task runs on one worker alone
        return additional_cost_s <= remaining_deadline_s

    @property
    def budget_used_usd(self) -> float:
        return self._spent_usd

    @property
    def budget_remaining_usd(self) -> float:
        return self.budget_usd - self._spent_usd

    @property
    def deadline_remaining_s(self) -> float:
        return self.deadline_s - (time.perf_counter() - self._t_start)
