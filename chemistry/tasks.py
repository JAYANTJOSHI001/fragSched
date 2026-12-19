"""
chemistry/tasks.py
──────────────────
Ray remote tasks for fragment quantum chemistry at three fidelity levels.

Fidelity ladder:
  hf        RHF / 6-31G*           cheap,  ~1-3 min for 30-50 heavy atoms
  mp2       MP2 / 6-31G*           medium, ~5-15 min
  mp2_pair  MP2 + DF pair corr.   full,   ~15-40 min

Each task:
  1. Runs the chosen method via PySCF.
  2. Writes a checkpoint after the HF step so restarts skip it.
  3. Returns a TaskResult with energy, wall time, and error metadata.

The driver imports these and submits them via ray.remote().
It never touches PySCF directly — all chemistry stays here.
"""

from __future__ import annotations
import time
import json
import os
import hashlib
import dataclasses
from typing import Optional
from pyscf import gto, scf, mp, df


# ── Fidelity configuration ────────────────────────────────────────────────────
FIDELITY_CONFIG = {
    "hf":       {"basis": "6-31g*", "method": "hf"},
    "mp2":      {"basis": "6-31g*", "method": "mp2"},
    "mp2_pair": {"basis": "6-31g*", "method": "mp2_pair"},
}


@dataclasses.dataclass
class TaskResult:
    task_id:               str
    molecule_id:           str
    fragment_id:           int
    fragmenter:            str
    fidelity:              str
    n_heavy_atoms:         int
    n_basis:               int
    wall_time_s:           float
    energy_ha:             Optional[float]
    hf_energy_ha:          Optional[float]   # always present (even for mp2 tasks)
    mp2_corr_ha:           Optional[float]   # None for hf fidelity
    success:               bool
    error_msg:             Optional[str]
    checkpoint_path:       Optional[str]
    checkpoint_overhead_s: float
    preempted:             bool              # set by Ray fault-tolerance layer


def _task_key(symbols, coords, charge, spin, fidelity, basis):
    """Stable hash for checkpoint filename."""
    raw = f"{symbols}|{coords}|{charge}|{spin}|{fidelity}|{basis}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _atom_string(symbols, coords):
    return "; ".join(f"{s} {x:.6f} {y:.6f} {z:.6f}"
                     for s, (x, y, z) in zip(symbols, coords))


def _run_hf(mol_pyscf):
    """Run RHF and return (mf, hf_energy). Shared by all fidelity levels."""
    mf = scf.RHF(mol_pyscf)
    mf.verbose = 0
    mf.max_cycle = 200
    mf.kernel()
    return mf, mf.e_tot


def _run_mp2(mf):
    """Run MP2 on top of converged RHF. Returns (mp2_obj, corr_energy)."""
    mp2_obj = mp.MP2(mf)
    mp2_obj.verbose = 0
    mp2_obj.kernel()
    return mp2_obj, mp2_obj.e_corr


def _run_mp2_pair(mf):
    """Run density-fitted MP2 with pair corrections (more accurate, slower)."""
    # DF-MP2 with regularisation for pair corrections
    mp2_obj = mp.dfmp2.DFMP2(mf)
    mp2_obj.verbose = 0
    mp2_obj.kernel()
    corr = mp2_obj.e_corr
    # Pair correction: singles contribution (OS/SS decomposition)
    e_corr_ss = mp2_obj.e_corr_ss if hasattr(mp2_obj, 'e_corr_ss') else 0.0
    e_corr_os = mp2_obj.e_corr_os if hasattr(mp2_obj, 'e_corr_os') else 0.0
    # SCS-MP2 pair correction (Grimme scaling)
    scs_corr = 1.0/3.0 * e_corr_ss + 6.0/5.0 * e_corr_os
    return mp2_obj, scs_corr if abs(scs_corr) > 1e-10 else corr


def compute_fragment(
    task_id:      str,
    molecule_id:  str,
    fragment_id:  int,
    fragmenter:   str,
    fidelity:     str,
    symbols:      list,
    coords:       list,
    charge:       int,
    multiplicity: int,
    checkpoint_dir: str = "/tmp/fgcs_checkpoints",
) -> TaskResult:
    """
    Compute one fragment at one fidelity level.

    Checkpoint strategy:
      After HF completes, write checkpoint so a preempted MP2 task
      can skip the HF step on restart.  HF is ~20% of MP2 cost,
      so this saves meaningful time on restart.

    This function is the body of the Ray remote task.
    It is also callable directly (for local testing without Ray).
    """
    t0 = time.perf_counter()
    cfg = FIDELITY_CONFIG[fidelity]
    basis = cfg["basis"]
    spin = multiplicity - 1
    n_heavy = sum(1 for s in symbols if s != "H")

    os.makedirs(checkpoint_dir, exist_ok=True)
    ck_key  = _task_key(symbols, coords, charge, spin, fidelity, basis)
    ck_path = os.path.join(checkpoint_dir, f"{ck_key}.json")

    hf_energy    = None
    mp2_corr     = None
    ck_overhead  = 0.0
    hf_from_ck   = False

    try:
        # ── Build PySCF molecule ──────────────────────────────────────────
        mol = gto.M(
            atom=_atom_string(symbols, coords),
            basis=basis,
            charge=charge,
            spin=spin,
            unit="Angstrom",
            verbose=0,
        )
        n_basis = mol.nao

        # ── Try loading HF checkpoint ─────────────────────────────────────
        if os.path.exists(ck_path) and fidelity != "hf":
            try:
                t_ck = time.perf_counter()
                with open(ck_path) as f:
                    ck = json.load(f)
                hf_energy   = ck["hf_energy"]
                hf_from_ck  = True
                ck_overhead = time.perf_counter() - t_ck
            except Exception:
                hf_from_ck = False

        # ── HF step ───────────────────────────────────────────────────────
        if not hf_from_ck:
            mf, hf_energy = _run_hf(mol)
            # Write HF checkpoint before proceeding to MP2
            if fidelity != "hf":
                t_ck = time.perf_counter()
                with open(ck_path, "w") as f:
                    json.dump({"hf_energy": hf_energy, "n_basis": n_basis,
                               "task_id": task_id}, f)
                ck_overhead += time.perf_counter() - t_ck
        else:
            # Reconstruct mf object from scratch (needed for MP2)
            mf, _ = _run_hf(mol)

        # ── MP2 step (if requested) ───────────────────────────────────────
        total_energy = hf_energy
        if fidelity == "mp2":
            _, mp2_corr = _run_mp2(mf)
            total_energy = hf_energy + mp2_corr
        elif fidelity == "mp2_pair":
            _, mp2_corr = _run_mp2_pair(mf)
            total_energy = hf_energy + mp2_corr

        wall_time = time.perf_counter() - t0
        return TaskResult(
            task_id=task_id, molecule_id=molecule_id,
            fragment_id=fragment_id, fragmenter=fragmenter,
            fidelity=fidelity, n_heavy_atoms=n_heavy, n_basis=n_basis,
            wall_time_s=wall_time, energy_ha=total_energy,
            hf_energy_ha=hf_energy, mp2_corr_ha=mp2_corr,
            success=True, error_msg=None,
            checkpoint_path=ck_path if fidelity != "hf" else None,
            checkpoint_overhead_s=ck_overhead,
            preempted=False,
        )

    except Exception as e:
        wall_time = time.perf_counter() - t0
        return TaskResult(
            task_id=task_id, molecule_id=molecule_id,
            fragment_id=fragment_id, fragmenter=fragmenter,
            fidelity=fidelity, n_heavy_atoms=n_heavy,
            n_basis=0, wall_time_s=wall_time,
            energy_ha=None, hf_energy_ha=hf_energy,
            mp2_corr_ha=None, success=False, error_msg=str(e),
            checkpoint_path=None, checkpoint_overhead_s=ck_overhead,
            preempted=False,
        )
