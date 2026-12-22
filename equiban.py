"""EquiBAN (Round 1): Grand-Canonical Solvent-Sink Bilinear Attention with a Bounded Hyperspherical Classifier.

Spec: research_rounds/round_1/03_theorist_distilled_spec.md.  Zero BatchNorm anywhere; one label-smoothed BCE loss.

Tensor shapes: drug x [B, N, 80] (74 atom feats + 6 RWSE), tadj [B, 4, N, N] uint8 (single/double/triple/aromatic),
               sp [B, N, N] uint8 (BFS distance 0..8, 9 = >=9 or disconnected), mask [B, N] bool;
               protein tokens [B, 1+L] (column 0 = protein id into the frozen ESM table, 0 = padding),
               H_d [B, N, 128], H_p [B, L, 128], pooled f [B, 256], logits [B, 1].

Ablations (EQUIBAN.DRUG_ARCH x EQUIBAN.ATTN_MODE):
  A1 = gcn_ln  + ban_ln          (LayerNorm everywhere + hyperspherical head)
  A2 = gcn_ln  + grand_canonical (EquiBAN-Core)
  A3 = equi_gnn + grand_canonical (full EquiBAN)
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from tqdm import tqdm

from featurizer import ATOM_FEAT_DIM, smiles_to_graph
from hatinh import BANMasked, GCNLayerM
from models import binary_cross_entropy
from trainer import Trainer
from utils import integer_label_protein

RWSE_STEPS = tuple(range(2, 8))          # k = 2..7
SP_FAR = 9                               # BFS bucket for distance >= 9 or disconnected
IN_FEATS = ATOM_FEAT_DIM + len(RWSE_STEPS)   # 80
NO_DECAY_KEYS = ("dist_bias", "g_bond", "bond_bias", "raw_tau", "mu_solv", "raw_s")


# ----------------------------------------------------------------------------- frozen ESM table
class FrozenTableRef(object):
    """Holds the shared ESM table outside of the module's parameters/buffers.

    deepcopy returns the same object, so Trainer's `copy.deepcopy(model)` never duplicates the (GPU) table,
    and state_dict() never contains it.
    """

    def __init__(self, table):
        self.table = table

    def __deepcopy__(self, memo):
        return self


# ----------------------------------------------------------------------------- graph topology / data
def _bfs_shortest_paths(adj):
    """adj: bool [n, n] -> uint8 [n, n] hop distances (0..8, 9 for >= 9 / disconnected)."""
    n = adj.shape[0]
    sp = np.full((n, n), SP_FAR, dtype=np.uint8)
    np.fill_diagonal(sp, 0)
    reach = np.eye(n, dtype=bool)
    frontier = reach.copy()
    a = adj.astype(np.float32)
    for dist in range(1, SP_FAR):
        frontier = ((frontier.astype(np.float32) @ a) > 0) & ~reach
        if not frontier.any():
            break
        sp[frontier] = dist
        reach |= frontier
    return sp


def build_graph_topology(feats, tadj):
    """(feats [n, 74], tadj [5, n, n]) from smiles_to_graph(typed=True) -> (x [n, 80] f32, tadj4 [4, n, n] u8, sp [n, n] u8).

    x = atom features ++ RWSE diag((D^-1 A)^k), k = 2..7.  The degree-normalised bond adjacency
    D_+^{-1/2} tadj[r+1] D_+^{-1/2} (D_+ = diag(d + 1)) is formed on the GPU in EquiDrugGNN from the compact tadj4.
    """
    tadj4 = np.ascontiguousarray(tadj[1:5])
    adj = tadj4.sum(0) > 0
    a = adj.astype(np.float32)
    deg = a.sum(1)
    p = a / np.maximum(deg, 1.0)[:, None]
    pk, rwse = p @ p, []
    for k in RWSE_STEPS:
        rwse.append(np.diag(pk).copy())
        pk = pk @ p
    x = np.concatenate([feats, np.stack(rwse, 1)], 1).astype(np.float32)
    return x, tadj4, _bfs_shortest_paths(adj)


class EquiDrugBatch(object):
    """Molecules padded to the largest molecule in the batch."""

    def __init__(self, x, tadj, sp, mask):
        self.x, self.tadj, self.sp, self.mask = x, tadj, sp, mask

    @property
    def batch_size(self):
        return self.x.size(0)

    def to(self, device, non_blocking=False):
        return EquiDrugBatch(*(t.to(device, non_blocking=non_blocking) for t in (self.x, self.tadj, self.sp, self.mask)))

    def pin_memory(self):
        return EquiDrugBatch(self.x.pin_memory(), self.tadj.pin_memory(), self.sp.pin_memory(), self.mask.pin_memory())


class EquiDTIDataset(data.Dataset):
    """Items: ((x80, tadj4, sp), [pid, tokens...], y). Featurisation is cached per unique SMILES / protein."""

    def __init__(self, list_IDs, df, max_drug_nodes=290, aug_atom=0.0, pid_map=None):
        self.list_IDs, self.aug_atom, self.pid_map = list_IDs, aug_atom, pid_map
        self.smiles, self.proteins, self.labels = df['SMILES'].values, df['Protein'].values, df['Y'].values
        self._drug_cache = {}
        for s in set(self.smiles[list_IDs]):
            feats, tadj = smiles_to_graph(s, typed=True)
            if feats.shape[0] > max_drug_nodes:
                raise ValueError(f"molecule with {feats.shape[0]} atoms exceeds max_drug_nodes={max_drug_nodes}")
            self._drug_cache[s] = build_graph_topology(feats, tadj)
        self._prot_cache = {p: integer_label_protein(p) for p in set(self.proteins[list_IDs])}

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        x, tadj4, sp = self._drug_cache[self.smiles[index]]
        if self.aug_atom > 0:   # expectation-exact inverted atom dropout; topology is kept
            keep = (np.random.rand(x.shape[0]) >= self.aug_atom).astype(np.float32)[:, None]
            x = x * (keep / (1.0 - self.aug_atom))
        tokens = np.concatenate([[self.pid_map[self.proteins[index]]], self._prot_cache[self.proteins[index]]])
        return (x, tadj4, sp), tokens, self.labels[index]


def equiban_collate(batch, min_prot_len=32):
    d, p, y = zip(*batch)
    b, n_max = len(d), max(x.shape[0] for x, _, _ in d)
    x = torch.zeros(b, n_max, IN_FEATS)
    tadj = torch.zeros(b, 4, n_max, n_max, dtype=torch.uint8)
    sp = torch.full((b, n_max, n_max), SP_FAR, dtype=torch.uint8)
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    for i, (xi, ti, si) in enumerate(d):
        n = xi.shape[0]
        x[i, :n] = torch.from_numpy(xi)
        tadj[i, :, :n, :n] = torch.from_numpy(ti)
        sp[i, :n, :n] = torch.from_numpy(si)
        mask[i, :n] = True
    p = np.stack(p)
    pid, tok = p[:, :1], p[:, 1:]
    l_max = max(int((tok != 0).sum(1).max()), min_prot_len)
    tokens = np.concatenate([pid, tok[:, :l_max]], 1)
    return EquiDrugBatch(x, tadj, sp, mask), torch.from_numpy(tokens).long(), torch.tensor(np.asarray(y))


# ----------------------------------------------------------------------------- drug encoders
class EquiBlock(nn.Module):
    """Pre-LN block: LN1 -> (shared-basis 4-bond MPNN + geodesic self-attention) residual -> LN2 -> GELU FFN residual."""

    def __init__(self, dim=128, heads=4, ffn=160, drop=0.10):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.g_bond = nn.Parameter(torch.ones(4, dim))
        self.W_bond = nn.Linear(dim, dim, bias=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dist_bias = nn.Embedding(SP_FAR + 1, heads)
        self.bond_bias = nn.Parameter(torch.zeros(4, heads))
        nn.init.zeros_(self.dist_bias.weight)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn, dim))

    def forward(self, h, a_hat, bonds, sp, mask):
        B, N, C = h.shape
        x = self.ln1(h)
        # shared-basis MPNN: one W_bond, per-bond channel gates g_bond
        msg = torch.einsum('rc,brnc->bnc', self.g_bond, torch.einsum('brnm,bmc->brnc', a_hat, self.W_bond(x)))
        # geodesic self-attention; pads are masked out as keys (every row keeps its diagonal key)
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        bias = self.dist_bias(sp.long()).permute(0, 3, 1, 2) + torch.einsum('brij,rh->bhij', bonds, self.bond_bias)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + bias
        att = att.masked_fill(~mask[:, None, None, :], float('-inf')).softmax(-1)
        out = self.proj((att @ v).transpose(1, 2).reshape(B, N, C))
        h = h + msg + out
        return h + self.ffn(self.ln2(h))


class EquiDrugGNN(nn.Module):
    """A3 drug encoder: 507,872 parameters."""

    def __init__(self, in_feats=IN_FEATS, dim=128, depth=4, heads=4, ffn=160, drop=0.10):
        super().__init__()
        self.inp = nn.Linear(in_feats, dim)
        self.ln_in = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([EquiBlock(dim, heads, ffn, drop) for _ in range(depth)])
        self.ln_out = nn.LayerNorm(dim)

    def forward(self, b):
        bonds = b.tadj.to(b.x.dtype)                                        # [B, 4, N, N]
        deg = (b.tadj.sum(1) > 0).sum(-1).to(b.x.dtype)                     # bond degree d
        dinv = (deg + 1.0).rsqrt()                                          # D_+^{-1/2}
        a_hat = bonds * dinv[:, None, :, None] * dinv[:, None, None, :]
        h = self.ln_in(self.inp(b.x))
        for blk in self.blocks:
            h = blk(h, a_hat, bonds, b.sp, b.mask)
        return self.ln_out(h) * b.mask.unsqueeze(-1)


class MaskedLN(nn.LayerNorm):
    """Drop-in for MaskedBN: LayerNorm per atom, pads zeroed."""

    def forward(self, x, mask):
        return super().forward(x) * mask.unsqueeze(-1)


class GCNLayerLN(GCNLayerM):
    def __init__(self, in_feats, out_feats):
        super().__init__(in_feats, out_feats)
        self.bn = MaskedLN(out_feats)


class DrugGCNLN(nn.Module):
    """A1/A2 drug encoder: 3-layer DrugGCN with LayerNorm instead of MaskedBN, on the 74 atom features and a binary
    bond adjacency with two self loops (as in the baselines)."""

    def __init__(self, in_feats, emb, hidden):
        super().__init__()
        self.in_feats = in_feats
        self.init_transform = nn.Linear(in_feats, emb, bias=False)
        dims, layers = emb, []
        for h in hidden:
            layers.append(GCNLayerLN(dims, h))
            dims = h
        self.layers = nn.ModuleList(layers)

    def forward(self, b):
        n = b.x.size(1)
        adj = (b.tadj.sum(1) > 0).to(b.x.dtype) + 2.0 * torch.eye(n, device=b.x.device, dtype=b.x.dtype)
        h = self.init_transform(b.x[..., :self.in_feats])
        for layer in self.layers:
            h = layer(adj, h, b.mask)
        return h * b.mask.unsqueeze(-1)


# ----------------------------------------------------------------------------- protein encoder
class EquiProteinESM(nn.Module):
    """Frozen ESM-2 table -> LN -> inverted token dropout -> 1x1 conv -> 3 Pre-LN dilated residual conv blocks. 309,696 params."""

    def __init__(self, esm_dim=480, channels=128, token_drop=0.10, drop=0.15, kernel=5, dilations=(1, 2, 4)):
        super().__init__()
        self.token_drop = token_drop
        self._ref = FrozenTableRef(torch.zeros(1, 1, esm_dim, dtype=torch.float16))
        self.ln_in = nn.LayerNorm(esm_dim)
        self.inp = nn.Conv1d(esm_dim, channels, 1)
        self.lns = nn.ModuleList([nn.LayerNorm(channels) for _ in dilations])
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2)
                                    for d in dilations])
        self.act, self.drop = nn.GELU(), nn.Dropout(drop)
        self.ln_out = nn.LayerNorm(channels)

    @property
    def table(self):
        return self._ref.table

    def set_table(self, table):
        self._ref.table = table

    def forward(self, v):
        pid, tok = v[:, 0], v[:, 1:]
        L = min(tok.size(1), self.table.size(1))
        lens = (tok != 0).sum(1).clamp(max=L)
        mask = torch.arange(L, device=v.device)[None] < lens[:, None]
        e = self.ln_in(self.table[pid, :L].float()) * mask.unsqueeze(-1)
        if self.training and self.token_drop > 0:
            keep = torch.rand(e.shape[:2], device=e.device) >= self.token_drop
            e = e * keep.unsqueeze(-1) / (1.0 - self.token_drop)
        h = self.inp(e.transpose(1, 2)).transpose(1, 2) * mask.unsqueeze(-1)           # [B, L, C]
        for ln, conv in zip(self.lns, self.convs):
            z = (ln(h) * mask.unsqueeze(-1)).transpose(1, 2)                           # pads strictly zero before conv
            z = self.drop(self.act(conv(z))).transpose(1, 2)
            h = (h + z) * mask.unsqueeze(-1)
        return self.ln_out(h) * mask.unsqueeze(-1), mask


# ----------------------------------------------------------------------------- bilinear attention
class GrandCanonicalBAN(nn.Module):
    """Langmuir solvent-sink attention (131,080 params).  See spec section 1.A.

    P(j|i) = M_j exp(tau s_ij) / (Z_solv + sum_j' M_j' exp(tau s_ij')), evaluated as exp(a - logsumexp([a, log Z]))
    so exp(tau * s) can neither overflow nor underflow.  f_{b,h} = gamma_{b,h} * LN(sum_i u_i * (P v)_i).
    """
    TAU_MAX, L0 = 20.0, 400.0

    def __init__(self, d_atom=128, d_prot=128, heads=4, d_head=64, mu0=0.50, solvent_mode="length"):
        super().__init__()
        if solvent_mode not in ("length", "const"):
            raise ValueError(f"solvent_mode must be 'length' or 'const', got {solvent_mode!r}")
        self.heads, self.d_head, self.solvent_mode = heads, d_head, solvent_mode
        self.W_q, self.W_u = (nn.Linear(d_atom, heads * d_head, bias=False) for _ in range(2))
        self.W_k, self.W_v = (nn.Linear(d_prot, heads * d_head, bias=False) for _ in range(2))
        self.ln = nn.LayerNorm(d_head, elementwise_affine=False)
        tau0 = math.sqrt(d_head) / self.TAU_MAX                                       # 8 / 20
        self.raw_tau = nn.Parameter(torch.full((heads,), 0.5 * math.log(tau0 / (1 - tau0))))   # -0.2027
        self.mu_solv = nn.Parameter(torch.full((heads,), float(mu0)))
        self.last_gamma = self.last_eff_pocket_len = self.last_f_norm = None

    @property
    def tau(self):
        return self.TAU_MAX * torch.sigmoid(2 * self.raw_tau)

    def _split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.heads, self.d_head).transpose(1, 2)                 # [B, H, T, d_h]

    def forward(self, hd, hp, dmask, pmask):
        q, k = (self._split(w(h)) for w, h in ((self.W_q, hd), (self.W_k, hp)))
        q, k = (t / (t.norm(dim=-1, keepdim=True) + 1e-6) for t in (q, k))
        u, v = (self.ln(self._split(w(h))) for w, h in ((self.W_u, hd), (self.W_v, hp)))
        a = (self.tau.view(1, -1, 1, 1) * (q @ k.transpose(-1, -2))).masked_fill(~pmask[:, None, None, :], float('-inf'))
        n_res = pmask.sum(1).to(a.dtype)                                              # L_b
        log_size = torch.log(n_res)[:, None] if self.solvent_mode == "length" else math.log(self.L0)
        log_z = self.mu_solv[None, :] + log_size                                      # log Z_solv [B, H]
        log_z = log_z[:, :, None, None].expand(a.size(0), -1, a.size(2), 1)                # [B, H, N, 1]
        p = torch.exp(a - torch.logsumexp(torch.cat([a, log_z], -1), -1, keepdim=True))   # P(j | i), pads -> 0
        omega = p.sum(-1)                                                             # [B, H, N]
        dm = dmask[:, None, :].to(a.dtype)
        r = (u * (p @ v) * dm.unsqueeze(-1)).sum(2)                                   # [B, H, d_h]
        n_atoms = dmask.sum(1).clamp(min=1).to(a.dtype)
        gamma = (omega * dm).sum(-1) / n_atoms[:, None]                               # [B, H]
        f = (gamma.unsqueeze(-1) * self.ln(r)).flatten(1)                             # [B, H * d_h]
        if not self.training:
            with torch.no_grad():
                pocket = ((p * dm.unsqueeze(-1)).sum(2) / n_atoms[:, None, None]).mean(1)   # [B, L], mean over heads & atoms
                pocket = pocket / pocket.sum(-1, keepdim=True).clamp(min=1e-12)
                entropy = -(pocket * torch.log(pocket.clamp(min=1e-12))).sum(-1)
                self.last_gamma, self.last_eff_pocket_len = gamma.detach(), entropy.exp()
                self.last_f_norm = f.detach().norm(dim=-1)
        return f, p


class BANLN(BANMasked):
    """A1 attention: DrugBAN's low-rank BAN with LayerNorm(256) instead of BatchNorm1d."""

    def __init__(self, v_dim, q_dim, h_dim, h_out, dropout=0.2, k=3):
        super().__init__(v_dim, q_dim, h_dim, h_out, dropout, k)
        self.bn = nn.LayerNorm(h_dim)


# ----------------------------------------------------------------------------- classifier
class HypersphericalClassifier(nn.Module):
    """99,330 params. fc1 -> LN1 (solvent-pole lifting) -> GELU -> Drop -> fc2 -> unit sphere -> s * <w_hat, z_hat> + bias."""

    def __init__(self, in_dim=256, hidden=256, out_dim=128, drop=0.20, s_max=10.0):
        super().__init__()
        self.s_max = s_max
        self.fc1, self.ln1 = nn.Linear(in_dim, hidden), nn.LayerNorm(hidden)
        self.act, self.drop = nn.GELU(), nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.w = nn.Parameter(torch.randn(out_dim))
        self.raw_s = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))

    @property
    def s(self):
        return self.s_max * torch.sigmoid(2 * self.raw_s)

    def forward(self, f):
        z = self.fc2(self.drop(self.act(self.ln1(self.fc1(f)))))
        z_hat = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
        w_hat = self.w / (self.w.norm() + 1e-6)
        return (self.s * (z_hat @ w_hat)).unsqueeze(-1) + self.bias                  # logits [B, 1]


# ----------------------------------------------------------------------------- model
class EquiBAN(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        d, p, dec, e = cfg["DRUG"], cfg["PROTEIN"], cfg["DECODER"], cfg["EQUIBAN"]
        if e["DRUG_ARCH"] == "equi_gnn":
            self.drug = EquiDrugGNN()
        elif e["DRUG_ARCH"] == "gcn_ln":
            self.drug = DrugGCNLN(ATOM_FEAT_DIM, d["NODE_IN_EMBEDDING"], d["HIDDEN_LAYERS"])
        else:
            raise ValueError(f"unknown EQUIBAN.DRUG_ARCH {e['DRUG_ARCH']!r}")
        self.protein = EquiProteinESM(e["ESM_DIM"], p["NUM_FILTERS"][-1], e["TOKEN_DROP"])
        if e["ATTN_MODE"] == "grand_canonical":
            self.ban = GrandCanonicalBAN(d["HIDDEN_LAYERS"][-1], p["NUM_FILTERS"][-1], solvent_mode=e["SOLVENT_MODE"],
                                         mu0=e["MU0"])
        elif e["ATTN_MODE"] == "ban_ln":
            self.ban = BANLN(d["HIDDEN_LAYERS"][-1], p["NUM_FILTERS"][-1], dec["IN_DIM"], cfg["BCN"]["HEADS"])
        else:
            raise ValueError(f"unknown EQUIBAN.ATTN_MODE {e['ATTN_MODE']!r}")
        self.head = HypersphericalClassifier(dec["IN_DIM"], dec["IN_DIM"], dec["OUT_DIM"], e["DEC_DROP"], e["S_MAX"])

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        f, att = self.ban(v_d, v_p, bg_d.mask, pmask)
        score = self.head(f)
        return (v_d, v_p, f, score) if mode == "train" else (v_d, v_p, score, att)


# ----------------------------------------------------------------------------- training
def build_optimizer(model, lr, wd):
    """Decoupled AdamW: weight decay only on weight matrices (ndim >= 2) that are not bias-like gates/tables."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS) else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def expected_calibration_error(prob, y, bins=15):
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(ece)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


class EquiBANTrainer(Trainer):
    """AdamW + warmup/cosine + grad clip + parameter-only EMA; the EMA model is the one validated / tested.

    Base Trainer.train() is reused untouched: `test("val")` is overridden to also record calibration / solvent
    statistics for the history, `test("test")` is the untouched Trainer.test (metrics of the best-val EMA epoch).
    """

    def __init__(self, train_model, ema_model, optim, device, train_dl, val_dl, test_dl, experiment=None, **cfg):
        super().__init__(ema_model, optim, device, train_dl, val_dl, test_dl, experiment=experiment, **cfg)
        self.train_model, self.e = train_model, cfg["EQUIBAN"]
        lr, lr_min = cfg["SOLVER"]["LR"], 1e-6
        total, warm = self.epochs * len(train_dl), int(self.e["WARMUP"] * len(train_dl))

        def sched(s):
            if s < warm:
                return (s + 1) / max(1, warm)
            cos = 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
            return (lr_min + (lr - lr_min) * cos) / lr
        self.sched = torch.optim.lr_scheduler.LambdaLR(optim, sched)
        self.ema_params = list(ema_model.parameters())
        assert not list(ema_model.buffers()), "EquiBAN must be buffer-free (no BatchNorm)"
        self.history = {k: [] for k in ("val_auroc", "val_auprc", "val_loss", "val_ece", "val_brier", "val_rms_logit",
                                        "val_s", "val_mu_mean", "val_tau_mean", "val_gamma_pos", "val_gamma_neg")}

    @torch.no_grad()
    def _ema_update(self):
        d = min(self.e["EMA"], (1 + self.step) / (10 + self.step))
        torch._foreach_mul_(self.ema_params, d)
        torch._foreach_add_(self.ema_params, [p.detach() for p in self.train_model.parameters()], alpha=1 - d)

    def train_epoch(self):
        self.train_model.train()
        eps, loss_epoch = self.e["LABEL_SMOOTH"], 0.0
        for v_d, v_p, labels in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            self.optim.zero_grad(set_to_none=True)
            logits = self.train_model(v_d, v_p)[3].squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, labels * (1 - eps) + 0.5 * eps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.train_model.parameters(), self.e["CLIP"])
            self.optim.step()
            self.sched.step()
            self._ema_update()
            loss_epoch += loss.item()
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)
                self.experiment.log_metric("train_step lr", self.sched.get_last_lr()[0], step=self.step)
        loss_epoch /= len(self.train_dataloader)
        print('Training at Epoch ' + str(self.current_epoch) + ' with training loss ' + str(loss_epoch))
        return loss_epoch

    @torch.no_grad()
    def _predict(self, model, loader):
        """One eval pass. Loss is computed exactly as Trainer.test (mean over batches of BCELoss on sigmoid)."""
        model.eval()
        out = {k: [] for k in ("y", "logit", "gamma", "f_norm", "eff", "n_atoms", "prot_len")}
        losses = []
        max_len = model.protein.table.size(1)
        for v_d, v_p, labels in loader:
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            score = model(v_d, v_p)[3]
            losses.append(binary_cross_entropy(score, labels)[1].item())
            out["y"].append(labels.cpu()), out["logit"].append(score.squeeze(1).cpu())
            out["n_atoms"].append(v_d.mask.sum(1).cpu())
            out["prot_len"].append((v_p[:, 1:] != 0).sum(1).clamp(max=max_len).cpu())
            for key, attr in (("gamma", "last_gamma"), ("f_norm", "last_f_norm"), ("eff", "last_eff_pocket_len")):
                val = getattr(model.ban, attr, None)
                out[key].append(val.cpu() if val is not None else None)
        res = {k: (np.concatenate([t.numpy() for t in v]) if v[0] is not None else None) for k, v in out.items()}
        res["loss"] = float(np.mean(losses))
        res["prob"] = 1.0 / (1.0 + np.exp(-res["logit"].astype(np.float64)))
        return res

    def _calibration(self, res):
        y, p = res["y"], res["prob"]
        return {"ece": expected_calibration_error(p, y), "brier": float(np.mean((p - y) ** 2)),
                "rms_logit": float(np.sqrt(np.mean(res["logit"].astype(np.float64) ** 2)))}

    def _solvent_stats(self, model, res):
        ban, g = model.ban, res["gamma"]
        gc = isinstance(ban, GrandCanonicalBAN)
        pos = res["y"] > 0.5
        return {"s": float(model.head.s.item()),
                "mu_mean": float(ban.mu_solv.mean().item()) if gc else None,
                "tau_mean": float(ban.tau.mean().item()) if gc else None,
                "gamma_pos": float(g[pos].mean()) if g is not None and pos.any() else None,
                "gamma_neg": float(g[~pos].mean()) if g is not None and (~pos).any() else None}

    def test(self, dataloader="test"):
        if dataloader != "val":
            return super().test(dataloader)                 # untouched metrics on self.best_model
        res = self._predict(self.model, self.val_dataloader)
        auroc, auprc = roc_auc_score(res["y"], res["prob"]), average_precision_score(res["y"], res["prob"])
        cal, solv = self._calibration(res), self._solvent_stats(self.model, res)
        for k, v in {"auroc": auroc, "auprc": auprc, "loss": res["loss"], **cal, **solv}.items():
            self.history["val_" + k].append(v)
        return auroc, auprc, res["loss"]

    def _final_metrics(self, model, prefix):
        res = self._predict(model, self.test_dataloader)
        pred = (res["prob"] >= 0.5).astype(int)
        cal = self._calibration(res)
        return res, {f"{prefix}_auroc": float(roc_auc_score(res["y"], res["prob"])),
                     f"{prefix}_auprc": float(average_precision_score(res["y"], res["prob"])),
                     f"{prefix}_test_loss": res["loss"], f"{prefix}_ece": cal["ece"], f"{prefix}_brier": cal["brier"],
                     f"{prefix}_fixed_p05_acc": float(accuracy_score(res["y"], pred)),
                     f"{prefix}_fixed_p05_f1": float(f1_score(res["y"], pred))}

    def train(self):
        result = super().train()
        _, ep100 = self._final_metrics(self.model, "ep100")
        best_res, best = self._final_metrics(self.best_model, "best")
        extended = {**ep100, **{k: v for k, v in best.items() if k not in ("best_auroc", "best_auprc", "best_test_loss")},
                    "collapse_gap_auroc": float(self.test_metrics["auroc"] - ep100["ep100_auroc"]),
                    "best_epoch": self.best_epoch, "test_metrics": self.test_metrics,
                    "history": {"train_loss": self.train_loss_epoch, **self.history},
                    "n_params": sum(p.numel() for p in self.train_model.parameters())}
        with open(os.path.join(self.output_dir, "metrics_extended.json"), "w") as f:
            json.dump(extended, f, default=_jsonable, indent=1)
        nan = np.full(len(best_res["y"]), np.nan, dtype=np.float32)
        gamma = best_res["gamma"] if best_res["gamma"] is not None else np.full((len(nan), 1), np.nan, dtype=np.float32)
        np.savez_compressed(os.path.join(self.output_dir, "test_diagnostics.npz"),
                            y_true=best_res["y"].astype(np.int8), y_prob=best_res["prob"].astype(np.float32),
                            logits=best_res["logit"].astype(np.float32),
                            f_norm=best_res["f_norm"] if best_res["f_norm"] is not None else nan,
                            gamma=gamma, n_atoms=best_res["n_atoms"].astype(np.int16),
                            prot_len=best_res["prot_len"].astype(np.int16),
                            eff_pocket_len=best_res["eff"] if best_res["eff"] is not None else nan)
        return result
