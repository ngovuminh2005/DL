import torch.utils.data as data
import numpy as np
from featurizer import smiles_to_graph
from utils import integer_label_protein


class DTIDataset(data.Dataset):
    """Same items as the original DGL version, but drugs are returned as (node_feats, adj) numpy arrays.

    Featurization is cached per unique SMILES / protein instead of being recomputed every epoch.
    Padding to max_drug_nodes (virtual nodes) happens in utils.graph_collate_func.
    """

    def __init__(self, list_IDs, df, max_drug_nodes=290, typed_bonds=False, aug_prot=0.0, aug_atom=0.0, pid_map=None):
        self.aug_prot, self.aug_atom, self.pid_map = aug_prot, aug_atom, pid_map
        self.list_IDs = list_IDs
        self.df = df
        self.max_drug_nodes = max_drug_nodes
        self.smiles = df['SMILES'].values
        self.proteins = df['Protein'].values
        self.labels = df['Y'].values

        self._drug_cache = {s: smiles_to_graph(s, typed=typed_bonds) for s in set(self.smiles[list_IDs])}
        too_big = [s for s, (f, _) in self._drug_cache.items() if f.shape[0] > max_drug_nodes]
        if too_big:
            raise ValueError(f"{len(too_big)} molecules exceed max_drug_nodes={max_drug_nodes}")
        self._prot_cache = {p: integer_label_protein(p) for p in set(self.proteins[list_IDs])}

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        v_d = self._drug_cache[self.smiles[index]]
        v_p = self._prot_cache[self.proteins[index]]
        if self.aug_prot > 0 and self.pid_map is None:      # mask residues with 'X' (id 24)
            v_p = np.where((np.random.rand(v_p.shape[0]) < self.aug_prot) & (v_p > 0), 24, v_p)
        if self.aug_atom > 0:      # drop atom features, keep the molecular topology
            f, a = v_d
            keep = (np.random.rand(f.shape[0]) >= self.aug_atom).astype(np.float32)[:, None]
            v_d = (f * keep, a)
        if self.pid_map is not None:   # ESM mode: protein id in column 0, tokens after it
            v_p = np.concatenate([[self.pid_map[self.proteins[index]]], v_p])
        y = self.labels[index]
        return v_d, v_p, y


class MultiDataLoader(object):
    def __init__(self, dataloaders, n_batches):
        if n_batches <= 0:
            raise ValueError("n_batches should be > 0")
        self._dataloaders = dataloaders
        self._n_batches = np.maximum(1, n_batches)
        self._init_iterators()

    def _init_iterators(self):
        self._iterators = [iter(dl) for dl in self._dataloaders]

    def _get_nexts(self):
        def _get_next_dl_batch(di, dl):
            try:
                batch = next(dl)
            except StopIteration:
                new_dl = iter(self._dataloaders[di])
                self._iterators[di] = new_dl
                batch = next(new_dl)
            return batch

        return [_get_next_dl_batch(di, dl) for di, dl in enumerate(self._iterators)]

    def __iter__(self):
        for _ in range(self._n_batches):
            yield self._get_nexts()
        self._init_iterators()

    def __len__(self):
        return self._n_batches
