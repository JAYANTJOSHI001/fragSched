"""
baselines/policies.py
─────────────────────
Four baseline scheduling policies, all running on the same Ray layer.
Each implements a .plan(tasks) -> list[TaskAssignment] interface
identical to FidelityScheduler, so comparison is apples-to-apples.

1. LPT       — Longest Processing Time. Assigns HF to all, sorts by
               estimated cost descending. Standard makespan baseline.
               No fidelity awareness.

2. HEFT      — Heterogeneous Earliest Finish Time. Assigns HF to all,
               schedules by upward rank on the task DAG (here: no deps,
               so reduces to LPT). Included because it is the standard
               DAG scheduling comparison.

3. WorkStealing — All tasks at HF, submitted to a FIFO queue.
               Workers steal from the queue when idle. No fidelity
               awareness, no makespan optimisation.

4. MLCostOnly — Like our scheduler but uses only the cost predictor,
               not the error predictor. Assigns MP2 to tasks predicted
               cheapest first (maximises task count under budget) rather
               than tasks with highest error reduction. This isolates the
               value of the error model.
"""

from __future__ import annotations
import dataclasses
from scheduler.policy import TaskAssignment, FidelityPredictor, cost_usd


# ── 1. LPT ────────────────────────────────────────────────────────────────────

class LPT_Scheduler:
    """
    Longest Processing Time with budget-aware fidelity.
    Upgrades tasks to MP2 cheapest-first (maximises task count upgraded)
    ignoring error reduction. Contrast with FidelityScheduler which
    upgrades highest-error-reduction tasks first.
    """
    def __init__(self, budget_usd: float = 0.001, n_vcpus: int = 1):
        self.budget_usd = budget_usd
        self.n_vcpus    = n_vcpus
        self._spent     = 0.0

    def plan(self, tasks: list[dict]) -> list[TaskAssignment]:
        remaining  = self.budget_usd - self._spent
        # Sort cheapest first (LPT inverted for upgrade selection)
        candidates = sorted(
            [t for t in tasks if t.get("hf_wall_time_s", 0) > 0],
            key=lambda x: x.get("n_basis", 0))  # cheapest first
        assignments   = []
        upgraded      = set()
        for t in candidates:
            mp2_cost_s   = max(1.0, 0.004 * t.get("n_basis", 20) ** 2.2)
            mp2_cost_usd = mp2_cost_s  # compute-seconds
            if mp2_cost_usd <= remaining:
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="mp2",
                    pred_cost_s=mp2_cost_s, pred_error=0.0, marginal_val=0.0))
                upgraded.add(t["task_id"])
                remaining -= mp2_cost_usd
        # Rest get HF
        for t in tasks:
            if t["task_id"] not in upgraded:
                cost_s = max(1.0, 0.001 * t.get("n_basis", 20) ** 2.2)
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=cost_s,
                    pred_error=0.05 * t.get("n_heavy", 10) ** 0.3,
                    marginal_val=0.0))
        return assignments

    def record_completion(self, task_result) -> None:
        self._spent += task_result.wall_time_s  # compute-seconds


# ── 2. HEFT ───────────────────────────────────────────────────────────────────

class HEFT_Scheduler:
    """
    HEFT with budget-aware fidelity.
    Upgrades tasks to MP2 in longest-processing-time order (most expensive first)
    under the upgrade budget. This is the classic HEFT heuristic applied to
    fidelity selection: schedule the longest tasks at higher fidelity first.
    Contrast: FidelityScheduler selects by error reduction, not task length.
    """
    def __init__(self, n_workers: int = 4, budget_usd: float = 0.001,
                 n_vcpus: int = 1):
        self.n_workers  = n_workers
        self.budget_usd = budget_usd
        self.n_vcpus    = n_vcpus
        self._spent     = 0.0

    def plan(self, tasks: list[dict]) -> list[TaskAssignment]:
        remaining  = self.budget_usd - self._spent
        # Sort most expensive first (HEFT upward rank)
        candidates = sorted(
            [t for t in tasks if t.get("hf_wall_time_s", 0) > 0],
            key=lambda x: x.get("n_basis", 0), reverse=True)
        assignments = []
        upgraded    = set()
        for t in candidates:
            mp2_cost_s   = max(1.0, 0.004 * t.get("n_basis", 20) ** 2.2)
            mp2_cost_usd = mp2_cost_s  # compute-seconds
            if mp2_cost_usd <= remaining:
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="mp2",
                    pred_cost_s=mp2_cost_s, pred_error=0.0, marginal_val=0.0))
                upgraded.add(t["task_id"])
                remaining -= mp2_cost_usd
        for t in tasks:
            if t["task_id"] not in upgraded:
                cost_s = max(1.0, 0.001 * t.get("n_basis", 20) ** 2.2)
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=cost_s,
                    pred_error=0.05 * t.get("n_heavy", 10) ** 0.3,
                    marginal_val=0.0))
        return assignments

    def record_completion(self, task_result) -> None:
        self._spent += task_result.wall_time_s  # compute-seconds


# ── 3. Work Stealing ──────────────────────────────────────────────────────────

class WorkStealing_Scheduler:
    """
    Work-stealing with random fidelity assignment under budget.
    Randomly selects tasks for MP2 upgrade until budget is consumed.
    No error-awareness, no cost-awareness — purely random upgrade selection.
    This is the null model for fidelity scheduling: if random beats LPT/HEFT,
    task ordering does not matter; if FidelityScheduler beats random, the
    error model is the differentiator.
    """
    def __init__(self, budget_usd: float = 0.001, n_vcpus: int = 1,
                 seed: int = 42):
        self.budget_usd = budget_usd
        self.n_vcpus    = n_vcpus
        self._spent     = 0.0
        import random
        self._rng = random.Random(seed)

    def plan(self, tasks: list[dict]) -> list[TaskAssignment]:
        remaining  = self.budget_usd - self._spent
        candidates = [t for t in tasks if t.get("hf_wall_time_s", 0) > 0]
        self._rng.shuffle(candidates)
        assignments = []
        upgraded    = set()
        for t in candidates:
            mp2_cost_s   = max(1.0, 0.004 * t.get("n_basis", 20) ** 2.2)
            mp2_cost_usd = mp2_cost_s  # compute-seconds
            if mp2_cost_usd <= remaining:
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="mp2",
                    pred_cost_s=mp2_cost_s, pred_error=0.0, marginal_val=0.0))
                upgraded.add(t["task_id"])
                remaining -= mp2_cost_usd
        for t in tasks:
            if t["task_id"] not in upgraded:
                cost_s = max(1.0, 0.001 * t.get("n_basis", 20) ** 2.2)
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=cost_s,
                    pred_error=0.05 * t.get("n_heavy", 10) ** 0.3,
                    marginal_val=0.0))
        return assignments

    def record_completion(self, task_result) -> None:
        self._spent += task_result.wall_time_s  # compute-seconds


# ── 4. ML-Cost-Only ───────────────────────────────────────────────────────────

class MLCostOnly_Scheduler:
    """
    ML cost model only — no error model.
    Assigns MP2 to the tasks predicted cheapest first (maximises task count
    under budget), ignoring which tasks have the largest error reduction.

    This isolates the value of the error model in our scheduler.
    If MLCostOnly ≈ FidelityScheduler, the error model adds little.
    If FidelityScheduler >> MLCostOnly, the error model is the key component.
    """
    def __init__(self,
                 predictor:   FidelityPredictor,
                 budget_usd:  float,
                 n_vcpus:     int = 1):
        self.predictor  = predictor
        self.budget_usd = budget_usd
        self.n_vcpus    = n_vcpus
        self._spent_usd = 0.0

    def plan(self, tasks: list[dict]) -> list[TaskAssignment]:
        remaining = self.budget_usd - self._spent_usd
        assignments = []

        # Predict costs for all tasks with HF done
        costed = []
        for t in tasks:
            if t.get("hf_wall_time_s", 0) <= 0:
                # No HF yet — assign HF
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=max(1.0, 0.001 * t.get("n_basis",20)**2.2),
                    pred_error=0.05*t.get("n_heavy",10)**0.3, marginal_val=0.0))
                continue
            ests = self.predictor.predict(t["n_heavy"], t["n_basis"],
                                           t["hf_wall_time_s"])
            mp2_est = ests.get("mp2")
            if mp2_est:
                additional_s    = max(0.1, mp2_est.predicted_cost_s - t["hf_wall_time_s"])
                additional_usd  = cost_usd(additional_s, self.n_vcpus)
                costed.append((t, additional_usd, mp2_est.predicted_cost_s))

        # Sort cheapest first (maximise tasks upgraded under budget)
        costed.sort(key=lambda x: x[1])
        upgraded = set()
        for t, add_usd, cost_s in costed:
            if add_usd <= remaining:
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="mp2",
                    pred_cost_s=cost_s, pred_error=0.0, marginal_val=0.0))
                upgraded.add(t["task_id"])
                remaining -= add_usd

        # Remaining get HF
        for t in tasks:
            if t["task_id"] not in upgraded and t.get("hf_wall_time_s", 0) > 0:
                assignments.append(TaskAssignment(
                    task_id=t["task_id"], fidelity="hf",
                    pred_cost_s=t["hf_wall_time_s"],
                    pred_error=0.0, marginal_val=0.0))

        return assignments

    def record_completion(self, task_result) -> None:
        self._spent_usd += cost_usd(task_result.wall_time_s, self.n_vcpus)
        self.predictor.update(task_result)
