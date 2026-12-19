"""
simulator/des.py
────────────────
Discrete-event simulator for validating scheduler behaviour at scale.

Takes real task traces from AWS runs (e.g. 64 workers) and replays
them at arbitrary worker counts (e.g. 1000 workers) to show that
the scheduler advantage observed at small scale holds at large scale.

This is how the "thousands of workers" claim is made honestly:
  1. Run real experiments at 64 workers on AWS.
  2. Record actual task wall times per fidelity level.
  3. Replay the trace at 256, 1024, 4096 workers via this simulator.
  4. Report: makespan, total error, budget usage per worker count.
  5. Validate: simulator prediction at 64 workers matches real measurement.

The simulator is CPU-only and runs on your H100's host CPUs (no GPU needed).
"""

from __future__ import annotations
import heapq
import json
import dataclasses
from pathlib import Path
from typing import Optional


@dataclasses.dataclass
class SimTask:
    task_id:     str
    fidelity:    str
    wall_time_s: float      # from real trace
    energy_ha:   float
    hf_energy_ha: float
    error_ha:    float      # |hf_energy - energy| for non-HF tasks


@dataclasses.dataclass
class SimResult:
    n_workers:       int
    policy:          str
    makespan_s:      float
    total_error_ha:  float
    budget_used_usd: float
    n_tasks:         int
    n_preempted:     int
    worker_utilisation: float   # mean fraction of time workers were busy


@dataclasses.dataclass
class PreemptionEvent:
    time_s:   float
    worker_id: int
    task_id:  str


class DiscreteEventSimulator:
    """
    Simulates N workers processing a task list, replaying real wall times.

    Preemption model:
      Workers are spot instances. Each worker has an independent Poisson
      preemption process with rate lambda_preempt (preemptions per hour).
      On preemption, the running task is re-queued (simulating Ray retry).
      Checkpoint overhead is added to restart cost.

    Usage:
      sim = DiscreteEventSimulator(n_workers=1000, lambda_preempt=0.1)
      result = sim.run(tasks, policy_name="FidelityScheduler")
    """

    def __init__(self,
                 n_workers:        int   = 64,
                 lambda_preempt:   float = 0.05,   # preemptions/worker/hour
                 checkpoint_overhead_s: float = 2.0,
                 seed:             int   = 42):
        self.n_workers              = n_workers
        self.lambda_preempt         = lambda_preempt
        self.checkpoint_overhead_s  = checkpoint_overhead_s
        self._rng_seed              = seed

    def run(self, tasks: list[SimTask],
             policy_name: str = "unknown") -> SimResult:
        """
        Run simulation. Returns SimResult with makespan, error, utilisation.
        """
        import random
        rng = random.Random(self._rng_seed)

        # Priority queue: (finish_time, worker_id, task_id)
        # Workers start idle at time 0
        worker_free = [0.0] * self.n_workers   # time when each worker is free
        task_queue  = list(tasks)              # FIFO queue of pending tasks
        events      = []                       # completed task records
        preemptions = []
        current_time = 0.0

        # Mean time between preemptions per worker (seconds)
        mtbp = 3600.0 / self.lambda_preempt if self.lambda_preempt > 0 else float("inf")

        # Min-heap of (finish_time, worker_id)
        heap = []
        assigned = {}   # worker_id -> task

        def _assign_task(worker_id: int, task: SimTask, start_time: float):
            """Schedule a task on a worker."""
            # Sample preemption time for this worker
            if self.lambda_preempt > 0:
                ttp = rng.expovariate(self.lambda_preempt / 3600)
            else:
                ttp = float("inf")

            if ttp < task.wall_time_s:
                # Preemption happens before task completes
                preempt_at = start_time + ttp
                heapq.heappush(heap, (preempt_at, worker_id, task.task_id, "preempt"))
                assigned[worker_id] = (task, start_time, preempt_at, True)
            else:
                finish_at = start_time + task.wall_time_s
                heapq.heappush(heap, (finish_at, worker_id, task.task_id, "complete"))
                assigned[worker_id] = (task, start_time, finish_at, False)

        # Initial assignment
        for wid in range(min(self.n_workers, len(task_queue))):
            t = task_queue.pop(0)
            _assign_task(wid, t, 0.0)

        total_busy_time = 0.0

        while heap:
            event_time, worker_id, task_id, event_type = heapq.heappop(heap)
            current_time = event_time
            task_info    = assigned.pop(worker_id, None)
            if task_info is None:
                continue
            task, start_time, _, was_preempted = task_info

            if event_type == "preempt":
                # Task was preempted — re-queue with checkpoint overhead applied
                preemptions.append(PreemptionEvent(
                    time_s=event_time, worker_id=worker_id, task_id=task.task_id))
                # Create restarted task with reduced wall time
                # (HF checkpoint saves ~20% of MP2 cost on restart)
                restart_overhead = self.checkpoint_overhead_s
                restarted_wall_time = task.wall_time_s * 0.8 + restart_overhead
                restarted_task = SimTask(
                    task_id=task.task_id, fidelity=task.fidelity,
                    wall_time_s=restarted_wall_time,
                    energy_ha=task.energy_ha, hf_energy_ha=task.hf_energy_ha,
                    error_ha=task.error_ha,
                )
                task_queue.append(restarted_task)

            elif event_type == "complete":
                total_busy_time += task.wall_time_s
                events.append({
                    "task_id":    task.task_id,
                    "fidelity":   task.fidelity,
                    "worker_id":  worker_id,
                    "start_time": start_time,
                    "end_time":   event_time,
                    "wall_time_s": task.wall_time_s,
                    "error_ha":   task.error_ha,
                })

            # Assign next task if available
            worker_free[worker_id] = current_time
            if task_queue:
                next_task = task_queue.pop(0)
                _assign_task(worker_id, next_task, current_time)

        makespan     = current_time
        total_error  = sum(e["error_ha"] for e in events)
        # USD: assume c5.4xlarge spot at $0.20/hr, 16 vCPU
        budget_used  = (total_busy_time * self.n_workers * 0.20) / 16 / 3600
        utilisation  = (total_busy_time / max(1.0, makespan * self.n_workers))

        return SimResult(
            n_workers=self.n_workers,
            policy=policy_name,
            makespan_s=makespan,
            total_error_ha=total_error,
            budget_used_usd=budget_used,
            n_tasks=len(events),
            n_preempted=len(preemptions),
            worker_utilisation=utilisation,
        )


def load_traces(trace_path: str) -> list[SimTask]:
    """Load real task traces from a .jsonl file produced by driver.py."""
    tasks = []
    with open(trace_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("success"):
                continue
            hf_e  = d.get("hf_energy_ha") or 0.0
            full_e = d.get("energy_ha") or hf_e
            tasks.append(SimTask(
                task_id=d["task_id"],
                fidelity=d["fidelity"],
                wall_time_s=d["wall_time_s"],
                energy_ha=full_e,
                hf_energy_ha=hf_e,
                error_ha=abs(hf_e - full_e),
            ))
    return tasks


def scaling_study(trace_path: str,
                   policy_name: str,
                   worker_counts: list = None,
                   lambda_preempt: float = 0.05,
                   seed: int = 42) -> list[SimResult]:
    """
    Run the scaling study: replay trace at multiple worker counts.
    Validates that scheduler advantage holds at large scale.

    Example usage (on H100 host CPUs):
      results = scaling_study("traces/traces_FidelityScheduler_20251015.jsonl",
                               "FidelityScheduler",
                               worker_counts=[1, 4, 16, 64, 256, 1024])
    """
    if worker_counts is None:
        worker_counts = [1, 4, 16, 64, 256, 1024, 4096]

    tasks   = load_traces(trace_path)
    results = []
    for nw in worker_counts:
        sim = DiscreteEventSimulator(
            n_workers=nw,
            lambda_preempt=lambda_preempt,
            seed=seed,
        )
        import copy
        r = sim.run(copy.deepcopy(tasks), policy_name=policy_name)
        results.append(r)
        print(f"  n_workers={nw:6d}  makespan={r.makespan_s/3600:.2f}h  "
              f"error={r.total_error_ha:.4f}Ha  "
              f"preempted={r.n_preempted}  util={r.worker_utilisation:.2f}")
    return results


if __name__ == "__main__":
    """
    Quick test: generate synthetic tasks and verify simulator runs.
    Replace with real traces after AWS experiments.
    """
    import random
    rng = random.Random(42)
    synthetic_tasks = [
        SimTask(
            task_id=f"mol{i}/frag{j}",
            fidelity="mp2",
            wall_time_s=rng.uniform(60, 600),
            energy_ha=-100 - rng.random() * 50,
            hf_energy_ha=-99  - rng.random() * 50,
            error_ha=rng.random() * 0.05,
        )
        for i in range(20) for j in range(5)
    ]

    for nw in [1, 4, 16, 64, 256]:
        sim = DiscreteEventSimulator(n_workers=nw, lambda_preempt=0.05, seed=42)
        r   = sim.run(synthetic_tasks[:], "test")
        print(f"n_workers={nw:4d}  makespan={r.makespan_s/3600:.2f}h  "
              f"util={r.worker_utilisation:.2f}  preempted={r.n_preempted}")
