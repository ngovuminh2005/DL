import os
import random
import numpy as np
import torch
import logging
from featurizer import ATOM_FEAT_DIM

CHARPROTSET = {
    "A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6, "F": 7, "I": 8, "H": 9, "K": 10,
    "M": 11, "L": 12, "O": 13, "N": 14, "Q": 15, "P": 16, "S": 17, "R": 18, "U": 19,
    "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25,
}

CHARPROTLEN = 25


def set_seed(seed=1000, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Needs to be set before the first cuBLAS call; main.py also sets it at import time.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only: a few CUDA kernels (e.g. embedding backward) have no deterministic version.
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DrugBatch(object):
    """Dense replacement of a batched DGLGraph: every molecule padded to the same number of nodes.

    x:   [B, N, 75] node features (74 atom features + virtual-node bit)
    adj: [B, N, N]  edge counts (uint8), self loops included
    """

    def __init__(self, x, adj):
        self.x = x
        self.adj = adj

    @property
    def batch_size(self):
        return self.x.size(0)

    def to(self, device, non_blocking=False):
        return DrugBatch(self.x.to(device, non_blocking=non_blocking),
                         self.adj.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return DrugBatch(self.x.pin_memory(), self.adj.pin_memory())


def graph_collate_func(x, max_drug_nodes=290):
    d, p, y = zip(*x)
    b, n_max = len(d), max_drug_nodes
    feats = torch.zeros(b, n_max, ATOM_FEAT_DIM + 1)
    feats[:, :, -1] = 1.0                                  # virtual-node bit (real atoms reset below)
    adj = torch.zeros(b, n_max, n_max, dtype=torch.uint8)
    diag = torch.arange(n_max)
    adj[:, diag, diag] = 1                                 # virtual nodes: one self loop, no other edges
    for i, (f, a) in enumerate(d):
        n = f.shape[0]
        feats[i, :n, :ATOM_FEAT_DIM] = torch.from_numpy(f)
        feats[i, :n, -1] = 0.0
        adj[i, :n, :n] = torch.from_numpy(a)               # real atoms: bonds + two self loops
    return DrugBatch(feats, adj), torch.tensor(np.array(p)), torch.tensor(np.array(y))


def mkdir(path):
    path = path.strip()
    path = path.rstrip("\\")
    is_exists = os.path.exists(path)
    if not is_exists:
        os.makedirs(path)


def integer_label_protein(sequence, max_length=1200):
    """
    Integer encoding for protein string sequence.
    Args:
        sequence (str): Protein string sequence.
        max_length: Maximum encoding length of input protein string.
    """
    encoding = np.zeros(max_length)
    for idx, letter in enumerate(sequence[:max_length]):
        try:
            letter = letter.upper()
            encoding[idx] = CHARPROTSET[letter]
        except KeyError:
            logging.warning(
                f"character {letter} does not exists in sequence category encoding, skip and treat as " f"padding."
            )
    return encoding
