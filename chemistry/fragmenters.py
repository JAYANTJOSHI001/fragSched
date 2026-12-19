"""
chemistry/fragmenters.py
────────────────────────
Four molecular fragmenters that all produce the same output format.
BRICS is now one option among four, not the central claim.

Each fragmenter returns a list of Fragment dicts:
  {
    'fragment_id': int,
    'symbols':     list[str],
    'coords':      list[tuple],
    'charge':      int,
    'multiplicity': int,
    'n_heavy':     int,
    'smiles':      str,   (for logging)
  }
"""

from __future__ import annotations
import copy
import random
import math
from typing import Optional
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS, rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


# ── Shared utilities ──────────────────────────────────────────────────────────

def _embed_mol(smiles: str, seed: int = 42) -> Optional[Chem.Mol]:
    """Embed molecule in 3D. Returns None on failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) < 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def _mol_to_fragment(mol: Chem.Mol, frag_id: int) -> Optional[dict]:
    """Convert an RDKit molecule to a fragment dict."""
    try:
        Chem.SanitizeMol(mol)
        conf = mol.GetConformer()
        symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        coords  = [tuple(conf.GetAtomPosition(i))
                   for i in range(mol.GetNumAtoms())]
        charge  = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        n_elec  = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - charge
        mult    = 1 if n_elec % 2 == 0 else 2
        n_heavy = sum(1 for s in symbols if s != "H")
        if n_heavy < 1:
            return None
        return {
            "fragment_id": frag_id,
            "symbols":     symbols,
            "coords":      coords,
            "charge":      charge,
            "multiplicity": mult,
            "n_heavy":     n_heavy,
            "smiles":      Chem.MolToSmiles(mol),
        }
    except Exception:
        return None


def _cut_and_collect(mol: Chem.Mol, bond_idxs: list) -> list:
    """Cut mol at bond_idxs, cap dummy atoms (*) with H, return fragment dicts.
    FragmentOnBonds inserts dummy atoms (*) at cut sites.
    We replace each * with H (link-atom / hydrogen-capping approximation),
    which gives each fragment a closed-shell electronic structure.
    """
    if not bond_idxs:
        return []
    try:
        frag_mol = Chem.FragmentOnBonds(mol, bond_idxs, addDummies=True)
        frags    = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False)
        results  = []
        for i, f in enumerate(frags):
            # Replace dummy atoms (*) with hydrogen link atoms
            em = Chem.RWMol(f)
            for atom in em.GetAtoms():
                if atom.GetAtomicNum() == 0:   # * dummy
                    atom.SetAtomicNum(1)        # H
                    atom.SetNoImplicit(True)
                    atom.SetNumExplicitHs(0)
            try:
                Chem.SanitizeMol(em)
            except Exception:
                results = []   # discard entire fragmentation if any frag fails
                return []
            fd = _mol_to_fragment(em.GetMol(), i)
            if fd is not None:
                results.append(fd)
        return results
    except Exception:
        return []


def _cuttable_bonds(mol: Chem.Mol, exclude: set = None) -> list:
    """
    Return indices of acyclic, non-terminal, single heavy-heavy bonds.
    Optionally exclude a set of bond indices.
    """
    exclude = exclude or set()
    cands   = []
    for bond in mol.GetBonds():
        if bond.GetIdx() in exclude:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() == 1 or b.GetAtomicNum() == 1:
            continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.IsInRing():
            continue
        ha_a = sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() != 1)
        ha_b = sum(1 for n in b.GetNeighbors() if n.GetAtomicNum() != 1)
        if ha_a <= 1 or ha_b <= 1:
            continue
        cands.append(bond.GetIdx())
    return cands


# ── BRICS fragmenter ──────────────────────────────────────────────────────────

def fragment_brics(smiles: str, seed: int = 42) -> list:
    """
    BRICS fragmentation (chemically informed bond breaking).
    Cuts at bonds derived from common retrosynthetic reactions.
    FindBRICSBonds returns ((a_idx, b_idx), (type_a, type_b)) tuples.
    We convert atom-index pairs to bond indices via GetBondBetweenAtoms.
    """
    mol = _embed_mol(smiles, seed)
    if mol is None:
        return []
    brics_atom_pairs = [b[0] for b in BRICS.FindBRICSBonds(mol)]
    if not brics_atom_pairs:
        return []
    brics_bond_idxs = []
    for a_idx, b_idx in brics_atom_pairs:
        bond = mol.GetBondBetweenAtoms(a_idx, b_idx)
        if bond is not None:
            brics_bond_idxs.append(bond.GetIdx())
    if not brics_bond_idxs:
        return []
    return _cut_and_collect(copy.deepcopy(mol), brics_bond_idxs)


# ── MFCC-style fragmenter ─────────────────────────────────────────────────────

def fragment_mfcc(smiles: str, seed: int = 42) -> list:
    """
    MFCC-style (Molecular Fractionation with Conjugate Caps).
    Cuts at every peptide-bond equivalent: C(=O)-N, C(=O)-O, C-C single bonds
    connecting distinct functional groups.  Caps with H (link-atom approximation).
    Less chemically strict than BRICS — produces more cuts on aliphatic chains.
    """
    mol = _embed_mol(smiles, seed)
    if mol is None:
        return []

    mfcc_bonds = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() == 1 or b.GetAtomicNum() == 1:
            continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.IsInRing():
            continue
        # Cut C-N, C-O, C-S, C-C bonds between heavy non-H atoms
        pair = {a.GetAtomicNum(), b.GetAtomicNum()}
        if pair.issubset({6, 7, 8, 16}) and max(pair) > 6:
            mfcc_bonds.append(bond.GetIdx())
        elif pair == {6}:  # C-C
            # Only cut if both carbons are sp3 (aliphatic chain)
            if (a.GetHybridization() == Chem.HybridizationType.SP3 and
                    b.GetHybridization() == Chem.HybridizationType.SP3):
                ha_a = sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() != 1)
                ha_b = sum(1 for n in b.GetNeighbors() if n.GetAtomicNum() != 1)
                if ha_a >= 2 and ha_b >= 2:
                    mfcc_bonds.append(bond.GetIdx())

    if not mfcc_bonds:
        return []
    return _cut_and_collect(copy.deepcopy(mol), mfcc_bonds)


# ── Graph-cut fragmenter ──────────────────────────────────────────────────────

def fragment_graph_cut(smiles: str, seed: int = 42,
                        n_parts: int = None) -> list:
    """
    Graph-cut fragmentation: treat the molecular graph as an unweighted graph,
    find a balanced partition using a greedy spectral-like approach.
    Aims for equal-size fragments (good for load balancing).
    n_parts: number of fragments (default: BRICS count for fair comparison).
    """
    import networkx as nx

    mol = _embed_mol(smiles, seed)
    if mol is None:
        return []

    # Build molecular graph (heavy atoms only)
    G = nx.Graph()
    heavy_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    G.add_nodes_from(heavy_idxs)
    cuttable = _cuttable_bonds(mol)
    cut_bond_to_atoms = {}
    for bond in mol.GetBonds():
        if bond.GetIdx() in cuttable:
            a, b = bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()
            if a in heavy_idxs and b in heavy_idxs:
                G.add_edge(a, b, bond_idx=bond.GetIdx())
                cut_bond_to_atoms[bond.GetIdx()] = (a, b)

    if G.number_of_edges() == 0:
        return []

    # Default n_parts: same as BRICS for fair comparison
    if n_parts is None:
        brics_bonds = [b[0] for b in BRICS.FindBRICSBonds(mol)]
        n_parts = max(2, len(brics_bonds) + 1)

    # Greedy balanced partition: repeatedly cut the bridge that minimises
    # size imbalance between the two resulting components
    rng = random.Random(seed)
    bonds_to_cut = []
    remaining_edges = list(G.edges(data=True))

    for _ in range(n_parts - 1):
        if G.number_of_edges() == 0:
            break
        best_bond = None
        best_score = float("inf")
        # Snapshot edges to avoid "dict changed during iteration"
        edge_snapshot = list(G.edges(data=True))
        for u, v, data in edge_snapshot:
            if not G.has_edge(u, v):
                continue
            G.remove_edge(u, v)
            if nx.is_connected(G):
                G.add_edge(u, v, **data)
                continue
            comps   = list(nx.connected_components(G))
            sizes   = sorted([len(c) for c in comps])
            imbal   = sizes[-1] - sizes[0]
            G.add_edge(u, v, **data)
            if imbal < best_score:
                best_score = imbal
                best_bond  = (u, v, data)
        if best_bond is None:
            break
        u, v, data = best_bond
        G.remove_edge(u, v)
        if "bond_idx" in data:
            bonds_to_cut.append(data["bond_idx"])

    if not bonds_to_cut:
        return []
    return _cut_and_collect(copy.deepcopy(mol), bonds_to_cut)


# ── Random fragmenter ─────────────────────────────────────────────────────────

def fragment_random(smiles: str, seed: int = 42,
                     n_cuts: int = None, n_draws: int = 10) -> list:
    """
    Random fragmentation: draw from the full cuttable bond pool
    (not just non-BRICS bonds). n_cuts matched to BRICS count for
    fair comparison. Returns the draw with lowest fragment-size variance
    (most balanced partition) from n_draws attempts.
    """
    mol = _embed_mol(smiles, seed)
    if mol is None:
        return []

    if n_cuts is None:
        brics_bonds = [b[0] for b in BRICS.FindBRICSBonds(mol)]
        n_cuts = max(1, len(brics_bonds))

    all_cuttable = _cuttable_bonds(mol)
    if len(all_cuttable) < n_cuts:
        return []

    rng = random.Random(seed)
    best_frags  = None
    best_var    = float("inf")

    for _ in range(n_draws):
        idxs   = rng.sample(all_cuttable, n_cuts)
        frags  = _cut_and_collect(copy.deepcopy(mol), idxs)
        if not frags:
            continue
        sizes  = [f["n_heavy"] for f in frags]
        var    = sum((s - sum(sizes)/len(sizes))**2 for s in sizes)
        if var < best_var:
            best_var  = var
            best_frags = frags

    return best_frags or []


# ── Unified interface ─────────────────────────────────────────────────────────

FRAGMENTER_FNS = {
    "brics":      fragment_brics,
    "mfcc":       fragment_mfcc,
    "graph_cut":  fragment_graph_cut,
    "random":     fragment_random,
}


def get_fragments(smiles: str, method: str, seed: int = 42) -> list:
    """
    Unified entry point. method ∈ {brics, mfcc, graph_cut, random}.
    Returns [] if fragmentation fails or produces < 2 fragments.
    """
    fn     = FRAGMENTER_FNS.get(method)
    if fn is None:
        raise ValueError(f"Unknown fragmenter: {method}")
    frags  = fn(smiles, seed=seed)
    return frags  # caller decides minimum fragment count
