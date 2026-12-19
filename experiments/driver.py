"""
experiments/driver.py
─────────────────────
Ray driver — runs all five scheduling policies on identical workloads.

Key design decisions:
  - Fragments with n_basis > MAX_N_BASIS are skipped (too slow locally).
  - HF probes cost is tracked separately from upgrade budget.
  - Oracle MP2 trains the predictor without charging the upgrade budget.
  - Oracle tasks are marked so plan() does not re-assign them.
  - Budget deduction happens inside the greedy loop.

Run locally:
  python experiments/driver.py --molecules 5 --budget 120 --deadline 3600

Run on AWS (after ray up cluster.yaml):
  ray submit cluster.yaml experiments/driver.py \
      --molecules 50 --budget 600 --deadline 86400
"""

from __future__ import annotations
import random
import argparse, json, os, sys, time, dataclasses, copy
from datetime import datetime
from pathlib import Path

import ray

sys.path.insert(0, str(Path(__file__).parent.parent))

from chemistry.tasks import compute_fragment, TaskResult
from chemistry.fragmenters import get_fragments, FRAGMENTER_FNS
from scheduler.predictor import FidelityPredictor
from scheduler.policy import FidelityScheduler
from baselines.policies import (
    LPT_Scheduler, HEFT_Scheduler,
    WorkStealing_Scheduler, MLCostOnly_Scheduler,
)

# ── Largest fragment allowed (basis functions) ────────────────────────────────
# n_basis=292 → HF takes ~19 min, MP2 takes ~60 min → kills runtime
# n_basis=150 → HF ≤ 40s, MP2 ≤ 2 min → acceptable
MAX_N_BASIS = 150


@ray.remote(max_retries=3, retry_exceptions=True)
def ray_compute_fragment(task_id, molecule_id, fragment_id, fragmenter,
                          fidelity, symbols, coords, charge, multiplicity,
                          checkpoint_dir):
    return compute_fragment(
        task_id=task_id, molecule_id=molecule_id,
        fragment_id=fragment_id, fragmenter=fragmenter,
        fidelity=fidelity, symbols=symbols, coords=coords,
        charge=charge, multiplicity=multiplicity,
        checkpoint_dir=checkpoint_dir,
    )


def load_molecules(n: int, seed: int = 42) -> list[dict]:
    FALLBACK = [
        # Tier 1: small (8-14 heavy atoms)
        {"molecule_id":"paracetamol","smiles":"CC(=O)Nc1ccc(O)cc1"},
        {"molecule_id":"aspirin","smiles":"CC(=O)Oc1ccccc1C(=O)O"},
        {"molecule_id":"caffeine","smiles":"Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
        {"molecule_id":"metformin","smiles":"CN(C)C(=N)NC(N)=N"},
        {"molecule_id":"ibuprofen","smiles":"CC(C)Cc1ccc(cc1)C(C)C(=O)O"},
        {"molecule_id":"gabapentin","smiles":"NCC1(CC(=O)O)CCCCC1"},
        {"molecule_id":"levodopa","smiles":"N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O"},
        {"molecule_id":"dopamine","smiles":"NCCc1ccc(O)c(O)c1"},
        {"molecule_id":"serotonin","smiles":"NCCc1c[nH]c2ccc(O)cc12"},
        {"molecule_id":"histamine","smiles":"NCCc1c[nH]cn1"},
        {"molecule_id":"nicotine","smiles":"CN1CCC[C@H]1c1cccnc1"},
        {"molecule_id":"ephedrine","smiles":"CN[C@@H](C)[C@H](O)c1ccccc1"},
        {"molecule_id":"phenylephrine","smiles":"CNC[C@H](O)c1ccc(O)cc1"},
        {"molecule_id":"salbutamol","smiles":"CC(C)(C)NC[C@H](O)c1cc(CO)cc(O)c1"},
        {"molecule_id":"metronidazole","smiles":"Cc1ncc([N+](=O)[O-])n1CCO"},
        {"molecule_id":"fluorouracil","smiles":"O=c1[nH]cc(F)c(=O)[nH]1"},
        {"molecule_id":"letrozole","smiles":"N#Cc1ccc(Cc2ccc(C#N)cc2)cc1"},
        {"molecule_id":"dabrafenib","smiles":"Cc1nc(NS(=O)(=O)c2c(F)cc(F)cc2F)c(C(F)(F)F)s1"},
        # Tier 2: medium (15-22 heavy atoms)
        {"molecule_id":"lidocaine","smiles":"CCN(CC)CC(=O)Nc1ccccc1C"},
        {"molecule_id":"naproxen","smiles":"COc1ccc2cc(C(C)C(=O)O)ccc2c1"},
        {"molecule_id":"atenolol","smiles":"CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"},
        {"molecule_id":"propranolol","smiles":"CC(C)NCC(O)COc1cccc2ccccc12"},
        {"molecule_id":"sertraline","smiles":"CN[C@@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21"},
        {"molecule_id":"fluoxetine","smiles":"CNCCC(c1ccccc1)Oc1ccc(cc1)C(F)(F)F"},
        {"molecule_id":"cetirizine","smiles":"OC(=O)CN1CCN(CC1)CCOc1ccc(Cl)cc1"},
        {"molecule_id":"metoprolol","smiles":"COCCC(C)NCC(O)COc1ccc(cc1)CCOC"},
        {"molecule_id":"carbamazepine","smiles":"NC(=O)N1c2ccccc2C=Cc2ccccc21"},
        {"molecule_id":"diclofenac","smiles":"OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl"},
        {"molecule_id":"nabumetone","smiles":"COc1ccc(CCCC(C)=O)cc1"},
        {"molecule_id":"ketoprofen","smiles":"OC(=O)C(C)c1cccc(c1)C(=O)c1ccccc1"},
        {"molecule_id":"piroxicam","smiles":"OC1=C(C(=O)Nc2ccccn2)c2ccccc2S(=O)(=O)N1C"},
        {"molecule_id":"meloxicam","smiles":"Cc1cnc(NC(=O)c2cccc(NS(=O)(=O)c3ccc(C)s3)c2O)s1"},
        {"molecule_id":"celecoxib","smiles":"Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"},
        {"molecule_id":"etoricoxib","smiles":"Cc1cnc(c(-c2ccc(S(=O)(=O)C)cc2)c1)c1ccc(Cl)cc1"},
        {"molecule_id":"fentanyl","smiles":"CCC(=O)N(c1ccccc1)[C@@H]1CCN(CCc2ccccc2)CC1"},
        {"molecule_id":"alprazolam","smiles":"Cc1nnc2n1-c1ccc(Cl)cc1C(=NCC2)c1ccccc1"},
        {"molecule_id":"diazepam","smiles":"CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"},
        {"molecule_id":"lorazepam","smiles":"OC1N=C(c2ccccc2Cl)c2cc(Cl)ccc2NC1=O"},
        {"molecule_id":"clonazepam","smiles":"O=C1CN=C(c2ccccc2Cl)c2cc([N+](=O)[O-])ccc2N1"},
        {"molecule_id":"zolpidem","smiles":"Cc1ccc(-c2cc3cc(C)ccc3n2CC(=O)N(C)C)cc1"},
        {"molecule_id":"clopidogrel","smiles":"COC(=O)[C@@H]1CCCN1Cc1ccc(Cl)cc1"},
        {"molecule_id":"methadone","smiles":"CCC(=O)C(CC(C)N(C)C)(c1ccccc1)c1ccccc1"},
        {"molecule_id":"omeprazole","smiles":"COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"},
        {"molecule_id":"lansoprazole","smiles":"FC(F)(F)COc1ccnc(CS(=O)c2[nH]c3ccccc3n2)c1"},
        {"molecule_id":"pantoprazole","smiles":"COc1c(OC(F)F)cnc(CS(=O)c2[nH]c3cc(OC)ccc3n2)c1"},
        {"molecule_id":"ranitidine","smiles":"CNC(=C[N+](=O)[O-])/N=C(/NCCSCC1=CC=CN=C1)C"},
        {"molecule_id":"famotidine","smiles":"NC(=N)NS(=O)(=O)c1nc(CSCCC(=N)N)cs1"},
        {"molecule_id":"cimetidine","smiles":"CN/C(=N/C#N)NCCSCC1=CN=CN1C"},
        {"molecule_id":"fluconazole","smiles":"OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"},
        {"molecule_id":"voriconazole","smiles":"CC(c1ncncc1F)[C@@H](O)c1nc2ccccc2n1C"},
        {"molecule_id":"methotrexate","smiles":"CNc1nc(N)nc2nc(CNc3ccc(CC(=O)O)cc3)cnc12"},
        {"molecule_id":"capecitabine","smiles":"CCCOC(=O)Nc1nc(=O)n([C@@H]2O[C@H](C)[C@@H](O)[C@H]2O)cc1F"},
        {"molecule_id":"gemcitabine","smiles":"NC(=O)c1ccn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2F)c(=O)n1"},
        {"molecule_id":"anastrozole","smiles":"Cc1cc(Cc2cc(C)cc(C)c2)cc(C)c1Cc1nnn[nH]1"},
        {"molecule_id":"amoxicillin","smiles":"CC1(C)S[C@@H]2[C@H](NC(=O)[C@@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O"},
        {"molecule_id":"ampicillin","smiles":"CC1(C)S[C@@H]2[C@H](NC(=O)[C@@H](N)c3ccccc3)C(=O)N2[C@H]1C(=O)O"},
        {"molecule_id":"ciprofloxacin","smiles":"OC(=O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"},
        {"molecule_id":"levofloxacin","smiles":"CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23"},
        {"molecule_id":"tinidazole","smiles":"CCS(=O)(=O)CCn1c(C)ncc1[N+](=O)[O-]"},
        {"molecule_id":"exemestane","smiles":"O=C1CC[C@H]2[C@@H]3CC[C@](C)(C(=O)CO)[C@@H]3CCC2=C1"},
        # Tier 3: larger (23-32 heavy atoms)
        {"molecule_id":"simvastatin","smiles":"CCC(C)(C)C(=O)O[C@@H]1C[C@@H](C)C=C2C=C[C@H](C)[C@@H](CCC(O)CC(=O)O)[C@@H]12"},
        {"molecule_id":"amlodipine","smiles":"CCOC(=O)C1=C(COCCN)NC(C)=C(C1c1ccccc1Cl)C(=O)OCC"},
        {"molecule_id":"loratadine","smiles":"CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1"},
        {"molecule_id":"tamoxifen","smiles":"CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"},
        {"molecule_id":"sildenafil","smiles":"CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"},
        {"molecule_id":"tadalafil","smiles":"O=C1N[C@@H](Cc2c[nH]c3ccccc23)[C@@H]2Cc3ccc4OCOc4c3CN12"},
        {"molecule_id":"vardenafil","smiles":"CCCc1nn(CC)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(CC)CC4)ccc3OCC)nc12"},
        {"molecule_id":"rivaroxaban","smiles":"O=C(N[C@@H]1CCOc2ccc(N3CC(=O)NC3=O)cc21)c1ccc(Cl)cc1"},
        {"molecule_id":"apixaban","smiles":"COc1ccc(N2C(=O)C[C@@H](N3C(=O)c4ccccc4N3c3ccc(F)cc3)C2=O)cc1"},
        {"molecule_id":"atorvastatin","smiles":"CC(C)c1n(CC[C@@H](O)C[C@@H](O)CC(=O)O)c2ccc(F)cc2c1C(=O)Nc1ccccc1"},
        {"molecule_id":"rosuvastatin","smiles":"CC(C)c1nc(N(C)S(C)(=O)=O)nc(c2ccc(F)cc2)c1/C=C/[C@@H](O)C[C@@H](O)CC(=O)O"},
        {"molecule_id":"pravastatin","smiles":"CC[C@H](C)C(=O)O[C@H]1C[C@H](O)C=C2C=C[C@H](C)C[C@@H]12"},
        {"molecule_id":"ketoconazole","smiles":"COCCN1CCN(CC1)c1ccc(OC[C@@H]2COc3ccccc3O2)cc1Cl"},
        {"molecule_id":"itraconazole","smiles":"CCC(C)n1nc(c2ccc(N3CCN(CC3)c3ccc(OCC4COc5ccccc54)cc3)cc2)c(Cl)c1Cl"},
        {"molecule_id":"imatinib","smiles":"Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
        {"molecule_id":"gefitinib","smiles":"COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"},
        {"molecule_id":"erlotinib","smiles":"C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"},
        {"molecule_id":"sorafenib","smiles":"CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"},
        {"molecule_id":"vemurafenib","smiles":"CCOS(=O)(=O)Nc1ccc(F)c(C(=O)Nc2cc(-c3nc4ccccc4s3)ccn2)c1"},
        {"molecule_id":"dabigatran","smiles":"CN1C(=O)c2cc(NC(=O)c3ccc(N4CCCC4C(=O)OCCC)cc3)ccc2N1c1cccnc1"},
        {"molecule_id":"moxifloxacin","smiles":"CO[C@@H]1[C@@H]2CN3C(=O)c4c(F)c(N5C[C@H]6CCCC[C@@H]6C5)c(F)cc4[C@@]3(CC2)N1"},
        {"molecule_id":"buprenorphine","smiles":"CC(C)(C)[C@H]1CC[C@@]2(O)c3c(OC)ccc4c3[C@@]2([C@H]1O)CCN4CC1CC1"},
        {"molecule_id":"trametinib","smiles":"CC(=O)Nc1cc2c(cc1C1CC1)nc(Nc1ccc(I)c(F)c1)nc2N1CCOCC1"},
        {"molecule_id":"nilotinib","smiles":"Cc1cn(-c2cc(NC(=O)c3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc(C(F)(F)F)c2)c(=O)c(C)c1"},
        {"molecule_id":"dasatinib","smiles":"Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"},
        {"molecule_id":"lapatinib","smiles":"CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1"},
        {"molecule_id":"crizotinib","smiles":"Cl.OC[C@@H](N)c1ccc(F)cc1"},
        {"molecule_id":"osimertinib","smiles":"C=CC(=O)Nc1cc2c(Nc3ccc(N(C)CCN(C)C)cc3OC)ncnc2cc1OC"},
        {"molecule_id":"venetoclax","smiles":"O=C(Nc1ccc(-c2ccccc2)cc1)c1ccc(S(=O)(=O)NC2=C(c3ccc(Cl)cc3)CCCN2)cc1"},
        {"molecule_id":"palbociclib","smiles":"CC1=C(C(=O)Nc2ncnc3[nH]ccc23)C(c2ccc(N3CCNCC3)nc2)NC(=O)N1"},
        {"molecule_id":"ribociclib","smiles":"CC1=C(C(=O)Nc2ncnc3[nH]ccc23)C(c2ccnc(N3CCOCC3)c2)NC(=O)N1"},
        {"molecule_id":"abemaciclib","smiles":"CC1=C(C(=O)Nc2ncnc3[nH]ccc23)C(c2cnc(NC3CCOCC3)nc2C)NC(=O)N1"},
        {"molecule_id":"alectinib","smiles":"CCc1cc2c(=O)c3cc(C4CCC(=O)NC4)ccc3n(C3CCNCC3)c2cc1"},
        {"molecule_id":"brigatinib","smiles":"CN(C)P(=O)(Nc1ccc(N2CCC(N3CCN(C)CC3)CC2)cc1F)c1ccc2c(c1)cn(C1CCCC1)c2=O"},
        {"molecule_id":"lorlatinib","smiles":"C[C@@H]1CN(c2cc(-c3cn4ccccc4n3)ccc2F)C(=O)c2cc(F)cnc21"},
        {"molecule_id":"acalabrutinib","smiles":"C#CC(=O)N1CCC[C@@H]1c1nc2c(cc1)cccc2"},
        {"molecule_id":"zanubrutinib","smiles":"O=C(/C=C/CN1CCC[C@@H]1CNc1ncnc2[nH]ccc12)N1CCC[C@@H]1CO"},
        {"molecule_id":"ibrutinib","smiles":"O=C(/C=C/c1cccc(Cl)c1)N1CCC[C@@H]1Cc1nc2ccccc2c(=O)n1C"},
        {"molecule_id":"ruxolitinib","smiles":"C[C@@H](Cc1c[nH]c2ncc(-c3c[nH]nc3)cc12)N1CCCC1=O"},
        {"molecule_id":"tofacitinib","smiles":"CC#CCN1C[C@@H](NC(=O)c2ccc[nH]2)[C@H](C#N)C1=O"},
    ]
    return FALLBACK[:n]


def generate_task_list(molecules, fragmenters, seed=42, max_n_basis=MAX_N_BASIS):
    """
    Fragment all molecules. Skip fragments larger than max_n_basis.
    Large fragments dominate wall time and are uninteresting for the
    scheduling comparison (they are always assigned HF anyway).
    """
    from rdkit import Chem
    from pyscf import gto
    tasks = []
    for mol in molecules:
        for frag_method in fragmenters:
            frags = get_fragments(mol["smiles"], method=frag_method, seed=seed)
            if not frags:
                continue
            for f in frags:
                # Estimate n_basis before running HF so we can filter early
                try:
                    pyscf_mol = gto.M(
                        atom="; ".join(f"{s} {x:.4f} {y:.4f} {z:.4f}"
                                       for s,(x,y,z) in zip(f["symbols"],f["coords"])),
                        basis="6-31g*", charge=f["charge"],
                        spin=f["multiplicity"]-1, unit="Angstrom", verbose=0)
                    est_basis = pyscf_mol.nao
                except Exception:
                    est_basis = 50   # assume medium if estimation fails

                if est_basis > max_n_basis:
                    continue   # skip — too slow for local runs

                task_id = f"{mol['molecule_id']}/{frag_method}/frag{f['fragment_id']}"
                tasks.append({
                    "task_id":        task_id,
                    "molecule_id":    mol["molecule_id"],
                    "fragment_id":    f["fragment_id"],
                    "fragmenter":     frag_method,
                    "symbols":        f["symbols"],
                    "coords":         f["coords"],
                    "charge":         f["charge"],
                    "multiplicity":   f["multiplicity"],
                    "n_heavy":        f["n_heavy"],
                    "n_basis":        0,
                    "hf_wall_time_s": 0.0,
                })
    return tasks


def run_policy(policy_name, policy, tasks, budget_usd, deadline_s,
               n_workers, checkpoint_dir, trace_path):
    print(f"\n{'='*60}")
    print(f"Policy: {policy_name}  |  budget={budget_usd:.0f}s  |  deadline={deadline_s/3600:.1f}h")
    print(f"Tasks: {len(tasks)}  |  Workers: {n_workers}")
    print(f"{'='*60}")

    t_start     = time.perf_counter()
    results     = []
    probe_usd   = 0.0   # mandatory HF probe cost (not from upgrade budget)
    oracle_usd  = 0.0   # oracle MP2 cost        (not from upgrade budget)
    upgrade_usd = 0.0   # fidelity upgrade cost   (from user budget)
    n_preempted = 0

    # ── Phase 1: HF probes ────────────────────────────────────────────────
    print("Phase 1: HF probes...")
    hf_futures = {
        ray_compute_fragment.remote(
            t["task_id"], t["molecule_id"], t["fragment_id"], t["fragmenter"],
            "hf", t["symbols"], t["coords"], t["charge"], t["multiplicity"],
            checkpoint_dir): t
        for t in tasks
    }

    hf_results = {}
    future_to_task = {f: t for f, t in hf_futures.items()}
    remaining_fut  = list(future_to_task.keys())
    while remaining_fut:
        done, remaining_fut = ray.wait(remaining_fut, num_returns=1, timeout=300)
        for fut in done:
            t = future_to_task[fut]
            try:
                r = ray.get(fut)
                hf_results[t["task_id"]] = r
                t["n_basis"]        = r.n_basis
                t["hf_wall_time_s"] = r.wall_time_s
                probe_usd += r.wall_time_s
                # Train predictor from HF result — do NOT charge upgrade budget
                if hasattr(policy, "predictor"):
                    policy.predictor.update(r)
                print(f"  HF: {t['task_id']:50s} n_basis={r.n_basis:3d} t={r.wall_time_s:.1f}s",
                      flush=True)
            except Exception as e:
                print(f"  HF FAILED: {t['task_id']} — {e}")

    # ── Phase 1b: Oracle MP2 — trains predictor ───────────────────────────
    done_hf = [t for t in tasks if t.get("hf_wall_time_s", 0) > 0]
    n_oracle = max(3, min(len(done_hf) // 5, 20))   # 20% up to 20 tasks
    _small  = [t for t in done_hf if t['n_basis'] < 50]
    _medium = [t for t in done_hf if 50 <= t['n_basis'] < 100]
    _large  = [t for t in done_hf if t['n_basis'] >= 100]
    _per_bin = max(1, n_oracle // 3)
    oracle_tasks = (
        random.sample(_small,  min(_per_bin, len(_small)))  +
        random.sample(_medium, min(_per_bin, len(_medium))) +
        random.sample(_large,  min(_per_bin, len(_large)))
    )[:n_oracle]
    print(f"\nPhase 1b: Oracle MP2 on {n_oracle} fragments (trains predictor)...")

    for t in oracle_tasks:
        try:
            fut = ray_compute_fragment.remote(
                t["task_id"] + "_oracle", t["molecule_id"], t["fragment_id"],
                t["fragmenter"], "mp2", t["symbols"], t["coords"],
                t["charge"], t["multiplicity"], checkpoint_dir)
            r = ray.get(fut)
            oracle_usd += r.wall_time_s
            # Train predictor
            if hasattr(policy, "predictor"):
                policy.predictor.update(r)
            # Store oracle error on task — plan() uses this directly
            hf_r = hf_results.get(t["task_id"])
            measured_err = abs(
                (hf_r.energy_ha if hf_r and hf_r.energy_ha else 0.0)
                - (r.energy_ha or 0.0))
            t["oracle_hf_error_ha"] = measured_err
            t["already_upgraded"]   = r.fidelity   # skip in Phase 2 plan()
            # Restore _spent_usd so oracle doesn't consume upgrade budget
            pre = getattr(policy, "_spent_usd", 0.0)
            policy.record_completion(r)
            if hasattr(policy, "_spent_usd"):
                policy._spent_usd = pre
            print(f"  Oracle: {t['task_id']:45s} |ΔE|={measured_err:.4f} Ha")
        except Exception as e:
            print(f"  Oracle FAILED: {t['task_id']} — {e}")

    # ── Phase 2: plan fidelity assignments ───────────────────────────────
    print(f"\nPhase 2: Planning ({len(done_hf)} tasks, upgrade budget={budget_usd:.0f}s)...")
    assignments = policy.plan(done_hf)
    fidelity_map = {a.task_id: a.fidelity for a in assignments}
    counts = {}
    for a in assignments:
        counts[a.fidelity] = counts.get(a.fidelity, 0) + 1
    print(f"  Assignment: {counts}")

    # ── Phase 3: run assigned fidelities ─────────────────────────────────
    print("\nPhase 3: Running upgrades...")
    upgrade_futures = {}
    for t in done_hf:
        fidelity = fidelity_map.get(t["task_id"], "hf")
        if fidelity == "hf":
            if t["task_id"] in hf_results:
                results.append(hf_results[t["task_id"]])
            continue
        fut = ray_compute_fragment.remote(
            t["task_id"], t["molecule_id"], t["fragment_id"], t["fragmenter"],
            fidelity, t["symbols"], t["coords"], t["charge"], t["multiplicity"],
            checkpoint_dir)
        upgrade_futures[fut] = t

    remaining_up = list(upgrade_futures.keys())
    up_future_to_task = {f: t for f, t in upgrade_futures.items()}
    while remaining_up:
        done_up, remaining_up = ray.wait(remaining_up, num_returns=1, timeout=300)
        for fut in done_up:
            t = up_future_to_task[fut]
            try:
                r = ray.get(fut)
                results.append(r)
                upgrade_usd += r.wall_time_s
                policy.record_completion(r)
                print(f"  Done: {r.task_id:50s} fid={r.fidelity} t={r.wall_time_s:.1f}s",
                      flush=True)
            except Exception as e:
                n_preempted += 1
                print(f"  FAILED/PREEMPTED: {t['task_id']} — {e}")

    wall_time = time.perf_counter() - t_start

    # ── Compute error metric ──────────────────────────────────────────────
    successful = [r for r in results if r.success]
    # Phase 3 upgrades
    upgraded_ids = {r.task_id for r in successful if r.fidelity != "hf"}
    # Phase 1b oracle upgrades — already_upgraded is set to fidelity string
    oracle_upgraded_ids = {t['task_id'] for t in done_hf if t.get('already_upgraded')}
    upgraded_ids |= oracle_upgraded_ids
    total_error = 0.0
    for t in done_hf:
        if t["task_id"] in upgraded_ids:
            continue   # upgraded → error resolved
        # Use oracle-measured error if available (exact); else predictor prior
        if t.get("oracle_hf_error_ha", 0) > 0:
            total_error += t["oracle_hf_error_ha"]
        else:
            pred = getattr(policy, "predictor", None)
            if pred is not None:
                est = pred.predict(t.get("n_heavy", 10), t.get("n_basis", 30),
                                    t.get("hf_wall_time_s", 1.0))
                total_error += est.get("mp2",
                    type("x", (), {"predicted_error_ha": 0})()).predicted_error_ha
            else:
                total_error += 0.05 * t.get("n_heavy", 10) ** 0.3

    fidelity_dist = {}
    for r in results:
        fidelity_dist[r.fidelity] = fidelity_dist.get(r.fidelity, 0) + 1

    metrics = {
        "policy":         policy_name,
        "n_tasks":        len(tasks),
        "n_completed":    len(results),
        "n_successful":   len(successful),
        "n_preempted":    n_preempted,
        "wall_time_s":    wall_time,
        "probe_s":        probe_usd,
        "oracle_s":       oracle_usd,
        "upgrade_s":      upgrade_usd,
        "total_cost_s":   probe_usd + oracle_usd + upgrade_usd,
        "total_error_ha": total_error,
        "fidelity_dist":  fidelity_dist,
        "budget_s":       budget_usd,
        "deadline_s":     deadline_s,
        "budget_ok":      upgrade_usd <= budget_usd,
    }

    os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
    with open(trace_path, "w") as f:
        for r in results:
            d = dataclasses.asdict(r)
            d["policy"] = policy_name
            f.write(json.dumps(d) + "\n")

    print(f"\n{policy_name}: error={total_error:.3f}Ha  "
          f"probe={probe_usd:.0f}s  oracle={oracle_usd:.0f}s  "
          f"upgrade={upgrade_usd:.0f}s/{budget_usd:.0f}s  "
          f"ok={upgrade_usd <= budget_usd}  fid={fidelity_dist}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecules",      type=int,   default=5)
    parser.add_argument("--n-workers",      type=int,   default=4)
    parser.add_argument("--budget",         type=float, default=120.0,
                        help="Upgrade compute-seconds budget")
    parser.add_argument("--deadline",       type=float, default=3600.0)
    parser.add_argument("--fragmenters",    nargs="+",  default=["brics","mfcc"])
    parser.add_argument("--max-n-basis",    type=int,   default=MAX_N_BASIS)
    parser.add_argument("--checkpoint-dir", default="/tmp/fgcs_ck")
    parser.add_argument("--trace-dir",      default="traces")
    parser.add_argument("--seed",           type=int,   default=42)
    args = parser.parse_args()

    ray.init(ignore_reinit_error=True)
    print(f"Ray: {ray.cluster_resources()}")

    molecules = load_molecules(args.molecules, seed=args.seed)
    print(f"Loaded {len(molecules)} molecules")

    tasks_template = generate_task_list(
        molecules, args.fragmenters, args.seed, args.max_n_basis)
    print(f"Generated {len(tasks_template)} tasks "
          f"(filtered n_basis > {args.max_n_basis})")
    if not tasks_template:
        print("No tasks — lower --max-n-basis or check fragmenters")
        return

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    predictor   = FidelityPredictor(min_train=5)
    all_metrics = []

    policies = {
        "FidelityScheduler": FidelityScheduler(
            predictor=predictor,
            budget_usd=args.budget,
            deadline_s=args.deadline,
            n_workers=args.n_workers),
        "LPT":  LPT_Scheduler(budget_usd=args.budget),
        "HEFT": HEFT_Scheduler(n_workers=args.n_workers, budget_usd=args.budget),
        "WorkStealing": WorkStealing_Scheduler(budget_usd=args.budget),
        "MLCostOnly": MLCostOnly_Scheduler(
            predictor=FidelityPredictor(min_train=5),
            budget_usd=args.budget),
    }

    for policy_name, policy in policies.items():
        tasks = copy.deepcopy(tasks_template)
        trace = os.path.join(args.trace_dir,
                             f"traces_{policy_name}_{timestamp}.jsonl")
        m = run_policy(policy_name, policy, tasks,
                       args.budget, args.deadline,
                       args.n_workers, args.checkpoint_dir, trace)
        all_metrics.append(m)

    summary = os.path.join(args.trace_dir, f"summary_{timestamp}.json")
    os.makedirs(args.trace_dir, exist_ok=True)
    with open(summary, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSummary: {summary}")

    print("\n" + "="*80)
    print(f"{'Policy':22s} {'Error(Ha)':>10s} {'Upgrade(s)':>11s} "
          f"{'Budget(s)':>10s} {'OK':>4s}  Fidelity")
    print("-"*80)
    for m in all_metrics:
        fd = m.get("fidelity_dist", {})
        fs = f"hf={fd.get('hf',0)} mp2={fd.get('mp2',0)}"
        ok = "✓" if m.get("budget_ok") else "✗"
        print(f"  {m['policy']:20s} {m['total_error_ha']:10.3f} "
              f"{m['upgrade_s']:11.1f} {m['budget_s']:10.0f} {ok:>4s}  {fs}")
    print("="*80)

    ray.shutdown()


if __name__ == "__main__":
    main()
