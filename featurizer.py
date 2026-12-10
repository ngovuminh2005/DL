"""Pure-RDKit replacement for the dgllife pieces used by DrugBAN.

Reproduces exactly:
  * dgllife.utils.CanonicalAtomFeaturizer   (74-dim atom features, encode_unknown=False everywhere)
  * dgllife.utils.smiles_to_bigraph(add_self_loop=True)  (canonical atom order, bi-directed bonds, self loops)
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdmolfiles, rdmolops
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
              'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn',
              'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au',
              'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb']
DEGREES = list(range(11))
IMPLICIT_VALENCES = list(range(7))
HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP,
                  Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3,
                  Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2]
TOTAL_NUM_HS = list(range(5))
ATOM_FEAT_DIM = 74  # = 43 + 11 + 7 + 1 + 1 + 5 + 1 + 5


def _one_hot(x, allowable_set):
    return [x == s for s in allowable_set]


def _implicit_valence(atom):
    try:
        return atom.GetValence(Chem.ValenceType.IMPLICIT)  # RDKit >= 2024.09 (GetImplicitValence is deprecated)
    except Exception:
        return atom.GetImplicitValence()


def atom_features(atom):
    return (_one_hot(atom.GetSymbol(), ATOM_TYPES)
            + _one_hot(atom.GetDegree(), DEGREES)
            + _one_hot(_implicit_valence(atom), IMPLICIT_VALENCES)
            + [atom.GetFormalCharge()]
            + [atom.GetNumRadicalElectrons()]
            + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
            + [atom.GetIsAromatic()]
            + _one_hot(atom.GetTotalNumHs(), TOTAL_NUM_HS))


def smiles_to_graph(smiles, num_self_loops=2, typed=False):
    """Return (node_feats [n, 74] float32, adj [n, n] uint8 edge counts).

    num_self_loops=2 matches the original DrugBAN pipeline: smiles_to_bigraph(add_self_loop=True)
    followed by DGLGraph.add_self_loop() in DTIDataset, which gives every real atom two self loops.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    # Same call as dgllife.mol_to_graph(canonical_atom_order=True), kept identical on purpose.
    mol = rdmolops.RenumberAtoms(mol, list(rdmolfiles.CanonicalRankAtoms(mol)))
    feats = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    n = mol.GetNumAtoms()
    adj = np.zeros((n, n), dtype=np.uint8)
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[u, v] += 1
        adj[v, u] += 1
    adj[np.arange(n), np.arange(n)] += num_self_loops
    if not typed:
        return feats, adj
    # typed: [5, n, n] = self / single / double / triple / aromatic (other bond types -> single)
    BT = Chem.rdchem.BondType
    tadj = np.zeros((5, n, n), dtype=np.uint8)
    tadj[0, np.arange(n), np.arange(n)] = 1
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        r = {BT.SINGLE: 1, BT.DOUBLE: 2, BT.TRIPLE: 3, BT.AROMATIC: 4}.get(bond.GetBondType(), 1)
        tadj[r, u, v] = tadj[r, v, u] = 1
    return feats, tadj
