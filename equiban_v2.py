"""EquiBAN v2 (Round 2): Unit-Ball Grand-Canonical Equilibrium with Non-Cognate Null Grounding.

Implements the Round 2 theorist proposal with the six zero-parameter fixes of Fresh Critic #3.  Zero BatchNorm, zero buffers.

Tensor shapes: drug x [B, N, 80], tadj [B, 4, N, N] u8, sp [B, N, N] u8, mask [B, N] bool, did [B] (SMILES id);
               protein tokens [B, 1+L] (col 0 = protein id into the frozen ESM table);
               H_d [B, N, 128], H_p [B, L, 128], pooled f [B, 512], z_tilde [B, 128] in the open unit ball, logits [B, 1].

Parameter budget: drug 309,800 + protein 309,696 + attention 262,160 + head 163,970 = 1,045,626.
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

from equiban import (IN_FEATS, SP_FAR, DrugGCNLN, EquiBANTrainer, EquiDrugBatch, EquiProteinESM, FrozenTableRef,
                     _jsonable, build_graph_topology, expected_calibration_error)
from featurizer import ATOM_FEAT_DIM, smiles_to_graph
from models import binary_cross_entropy
from trainer import Trainer
from utils import integer_label_protein

PAIR_KEY_BASE = 1_000_000                 # pair key = did * PAIR_KEY_BASE + pid  (pid < 1e6)
NO_DECAY_KEYS_V2 = ("dist_bias", "g_bond", "bond_bias")
SCALAR_LR_KEYS = ("raw_beta", "raw_mu")   # 10x LR group (16 scalars)


# ----------------------------------------------------------------------------- data
class EquiV2DrugBatch(EquiDrugBatch):
    """EquiDrugBatch + did [B] (integer SMILES id used for collision-free derangement masking on the GPU)."""

    def __init__(self, x, tadj, sp, mask, did):
        super().__init__(x, tadj, sp, mask)
        self.did = did

    def to(self, device, non_blocking=False):
        return EquiV2DrugBatch(*(t.to(device, non_blocking=non_blocking)
                                 for t in (self.x, self.tadj, self.sp, self.mask, self.did)))

    def pin_memory(self):
        return EquiV2DrugBatch(self.x.pin_memory(), self.tadj.pin_memory(), self.sp.pin_memory(),
                               self.mask.pin_memory(), self.did.pin_memory())


class EquiV2DTIDataset(data.Dataset):
    """Items: ((x80, tadj4, sp), [pid, tokens...], y, did).  `smiles_map` is deterministic (sorted unique SMILES)."""

    def __init__(self, list_IDs, df, max_drug_nodes=290, aug_atom=0.0, pid_map=None, smiles_map=None):
        self.list_IDs, self.aug_atom, self.pid_map = list_IDs, aug_atom, pid_map
        self.smiles, self.proteins, self.labels = df['SMILES'].values, df['Protein'].values, df['Y'].values
        self.smiles_map = smiles_map if smiles_map is not None else build_smiles_map(df['SMILES'].values)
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
        return (x, tadj4, sp), tokens, self.labels[index], self.smiles_map.get(self.smiles[index], -1)


def build_smiles_map(smiles):
    """Deterministic {smiles: did} from the sorted unique SMILES."""
    return {s: i for i, s in enumerate(sorted(set(smiles)))}


def build_train_pos_keys(df_train, smiles_map, pid_map):
    """Sorted int64 keys did * 1e6 + pid of TRAINING POSITIVES ONLY (no val/test leakage)."""
    pos = df_train[df_train['Y'] == 1]
    did = np.array([smiles_map[s] for s in pos['SMILES'].values], dtype=np.int64)
    pid = np.array([pid_map[p] for p in pos['Protein'].values], dtype=np.int64)
    assert len(pid_map) < PAIR_KEY_BASE
    return torch.from_numpy(np.unique(did * PAIR_KEY_BASE + pid))     # np.unique -> sorted


def equiban_v2_collate(batch, min_prot_len=32):
    d, p, y, did = zip(*batch)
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
    return (EquiV2DrugBatch(x, tadj, sp, mask, torch.tensor(did, dtype=torch.long)),
            torch.from_numpy(tokens).long(), torch.tensor(np.asarray(y)))


# ----------------------------------------------------------------------------- drug encoder (309,800 params)
class EquiBlockV2(nn.Module):
    """Pre-LN block (99,640 params): LN1 -> (shared-basis 4-bond MPNN + asymmetric 4x24 geodesic self-attention) -> LN2 -> GELU FFN."""

    def __init__(self, dim=128, heads=4, dh=24, drop=0.15):
        super().__init__()
        self.heads, self.dh = heads, dh
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.g_bond = nn.Parameter(torch.ones(4, dim))
        self.W_bond = nn.Linear(dim, dim, bias=False)
        self.msg_drop = nn.Dropout(drop)
        self.qkv = nn.Linear(dim, 3 * heads * dh, bias=False)          # 128 -> 288 (asymmetric q != k)
        self.proj = nn.Linear(heads * dh, dim, bias=False)             # 96 -> 128
        self.dist_bias = nn.Embedding(SP_FAR + 1, heads)
        self.bond_bias = nn.Parameter(torch.zeros(4, heads))
        nn.init.zeros_(self.dist_bias.weight)
        self.attn_drop, self.res_drop = nn.Dropout(drop), nn.Dropout(drop)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, dim), nn.Dropout(drop))

    def forward(self, h, a_hat, bonds, sp, mask):
        B, N, _ = h.shape
        x = self.ln1(h)
        msg = torch.einsum('rc,brnc->bnc', self.g_bond, torch.einsum('brnm,bmc->brnc', a_hat, self.W_bond(x)))
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        bias = self.dist_bias(sp.long()).permute(0, 3, 1, 2) + torch.einsum('brij,rh->bhij', bonds, self.bond_bias)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + bias
        att = self.attn_drop(att.masked_fill(~mask[:, None, None, :], float('-inf')).softmax(-1))
        out = self.res_drop(self.proj((att @ v).transpose(1, 2).reshape(B, N, self.heads * self.dh)))
        h = h + self.msg_drop(msg) + out
        return h + self.ffn(self.ln2(h))


class EquiDrugGNNv2(nn.Module):
    """3-block drug encoder, exactly 309,800 parameters."""

    def __init__(self, in_feats=IN_FEATS, dim=128, depth=3, heads=4, dh=24, drop=0.15):
        super().__init__()
        self.inp = nn.Linear(in_feats, dim)
        self.ln_in = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([EquiBlockV2(dim, heads, dh, drop) for _ in range(depth)])
        self.ln_out = nn.LayerNorm(dim)

    def forward(self, b):
        bonds = b.tadj.to(b.x.dtype)
        deg = (b.tadj.sum(1) > 0).sum(-1).to(b.x.dtype)
        dinv = (deg + 1.0).rsqrt()
        a_hat = bonds * dinv[:, None, :, None] * dinv[:, None, None, :]
        h = self.ln_in(self.inp(b.x))
        for blk in self.blocks:
            h = blk(h, a_hat, bonds, b.sp, b.mask)
        return self.ln_out(h) * b.mask.unsqueeze(-1)


# ----------------------------------------------------------------------------- bilinear attention (262,160 params)
def _unit(t, eps=1e-6):
    return t / (t.norm(dim=-1, keepdim=True) + eps)


class GrandCanonicalBANv2(nn.Module):
    """Constant-sink Langmuir attention with sequence-centred protein keys/values and a first-order sqrt(d_h) readout.

    P(j|i) = M_j exp(beta <q_i, k_j>) / (L0 exp(beta mu) + sum_j' M_j' exp(beta <q_i, k_j'>)),  theta_i = sum_j P(j|i),
    z_i = sqrt(d_h) u_i * sum_j P(j|i) v_j,  f_h = sum_i z_i / (m0 + sum_i theta_i).   No LayerNorm on the readout.
    """
    L0, M0 = 400.0, 4.0
    BETA_LO, BETA_HI, MU_LO, MU_HI = 1.0, 20.0, 0.05, 0.85

    def __init__(self, d_atom=128, d_prot=128, heads=8, d_head=64, drop=0.15):
        super().__init__()
        self.heads, self.d_head = heads, d_head
        self.W_q, self.W_u = (nn.Linear(d_atom, heads * d_head, bias=False) for _ in range(2))
        self.W_k, self.W_v = (nn.Linear(d_prot, heads * d_head, bias=False) for _ in range(2))
        beta0, mu0 = torch.linspace(5.0, 10.0, heads), torch.linspace(0.15, 0.30, heads)
        self.raw_beta = nn.Parameter(self._inv((beta0 - self.BETA_LO) / (self.BETA_HI - self.BETA_LO)))
        self.raw_mu = nn.Parameter(self._inv((mu0 - self.MU_LO) / (self.MU_HI - self.MU_LO)))
        self.drop = nn.Dropout(drop)
        self.last_gamma = self.last_eff_pocket_len = self.last_f_norm = None

    @staticmethod
    def _inv(sig):          # raw such that sigmoid(2 raw) = sig
        return 0.5 * torch.log(sig / (1.0 - sig))

    @property
    def beta(self):
        return self.BETA_LO + (self.BETA_HI - self.BETA_LO) * torch.sigmoid(2 * self.raw_beta)

    @property
    def mu(self):
        return self.MU_LO + (self.MU_HI - self.MU_LO) * torch.sigmoid(2 * self.raw_mu)

    def _split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.heads, self.d_head).transpose(1, 2)                 # [B, H, T, d_h]

    def project(self, hd, hp, dmask, pmask):
        """-> q_hat, u_tilde [B, H, N, d_h]; k_hat, v_check [B, H, L, d_h].  Protein side strictly masked-centred."""
        dm = dmask[:, None, :, None].to(hd.dtype)
        pm = pmask[:, None, :, None].to(hp.dtype)
        L_b = pmask.sum(1).clamp(min=1).to(hp.dtype)[:, None, None, None]
        k_raw = self._split(self.W_k(hp)) * pm
        k_c = (k_raw - k_raw.sum(2, keepdim=True) / L_b) * pm
        k_hat = _unit(k_c) * pm
        v_raw = self._split(self.W_v(hp)) * pm
        v_c = (v_raw - v_raw.sum(2, keepdim=True) / L_b) * pm
        v_t = _unit(v_c) * pm
        v_check = (v_t - v_t.sum(2, keepdim=True) / L_b) * pm
        q_hat = _unit(self._split(self.W_q(hd))) * dm
        u_raw = self._split(self.W_u(hd))
        u_c = u_raw - u_raw.mean(dim=-1, keepdim=True)
        u_tilde = _unit(u_c) * dm
        return q_hat, u_tilde, k_hat, v_check

    def interact(self, q_hat, u_tilde, dmask, k_hat, v_check, pmask, store=None):
        """Attention + readout on already-projected tensors -> (f [B, H*d_h], p [B, H, N, L], gamma_bar [B])."""
        dt = q_hat.dtype
        beta, mu = self.beta.view(1, -1, 1, 1), self.mu.view(1, -1, 1, 1)
        a = (beta * (q_hat @ k_hat.transpose(-1, -2))).masked_fill(~pmask[:, None, None, :], float('-inf'))
        log_z = (math.log(self.L0) + beta * mu).expand(a.size(0), -1, a.size(2), 1)
        p = torch.exp(a - torch.logsumexp(torch.cat([a, log_z], -1), -1, keepdim=True))   # pads -> 0, overflow-free
        dmf = dmask[:, None, :].to(dt)                                                     # [B, 1, N]
        theta = p.sum(-1) * dmf                                                            # [B, H, N]
        z = math.sqrt(self.d_head) * u_tilde * (p @ v_check)                               # [B, H, N, d_h]
        f_h = (z * dmf.unsqueeze(-1)).sum(2) / (self.M0 + theta.sum(-1, keepdim=True))     # [B, H, d_h]
        f = self.drop(f_h.flatten(1))
        n_atoms = dmask.sum(1).clamp(min=1).to(dt)
        gamma = theta.sum(-1) / n_atoms[:, None]                                           # [B, H]
        if (not self.training) if store is None else store:
            with torch.no_grad():
                pocket = ((p * dmf.unsqueeze(-1)).sum(2) / n_atoms[:, None, None]).mean(1)  # [B, L]
                pocket = pocket / pocket.sum(-1, keepdim=True).clamp(min=1e-12)
                entropy = -(pocket * torch.log(pocket.clamp(min=1e-12))).sum(-1)
                self.last_gamma, self.last_eff_pocket_len = gamma.detach(), entropy.exp()
                self.last_f_norm = f.detach().norm(dim=-1)
        return f, p, gamma.mean(-1)

    def forward(self, hd, hp, dmask, pmask):
        q, u, k, vc = self.project(hd, hp, dmask, pmask)
        return self.interact(q, u, dmask, k, vc, pmask)


# ----------------------------------------------------------------------------- unit-ball classifier (163,970 params)
class UnitBallClassifier(nn.Module):
    """f -> Frobenius-capped bias-free MLP (z(0) = 0) -> open unit ball z/sqrt(r0^2+|z|^2) -> s <w_hat, z_tilde> + b0."""

    def __init__(self, in_dim=512, hidden=256, out_dim=128, drop=0.20, s_max=8.0, r0=0.35, s_init=6.0, b_prior=0.0,
                 b_range=0.85):
        super().__init__()
        self.s_max, self.r0, self.b_range, self.b_prior = s_max, r0, b_range, float(b_prior)   # b_prior: plain float (no buffer)
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, out_dim, bias=False)
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc2.weight, mode='fan_in', nonlinearity='linear')
        self.c1, self.c2 = 1.5 * math.sqrt(2.0 * hidden), 1.5 * math.sqrt(float(out_dim))      # 33.94, 16.97
        self.drop = nn.Dropout(drop)
        self.w = nn.Parameter(torch.randn(out_dim))
        self.raw_s = nn.Parameter(torch.full((1,), 0.5 * math.log(s_init / (s_max - s_init))))  # s(0) = 6.0
        self.raw_b0 = nn.Parameter(torch.zeros(1))
        self.last_z_norm = None

    def set_prior(self, pos_rate):
        pos_rate = min(max(float(pos_rate), 1e-3), 1 - 1e-3)
        self.b_prior = math.log(pos_rate / (1.0 - pos_rate))

    @property
    def s(self):
        return self.s_max * torch.sigmoid(2 * self.raw_s)

    @property
    def b0(self):
        return self.b_prior + self.b_range * torch.tanh(self.raw_b0)

    def forward_with_ball(self, f):
        w1, w2 = self.fc1.weight, self.fc2.weight
        w1_eff = w1 * (self.c1 / w1.norm().clamp(min=self.c1))
        w2_eff = w2 * (self.c2 / w2.norm().clamp(min=self.c2))
        z = F.linear(self.drop(F.silu(F.linear(f, w1_eff))), w2_eff)
        z_tilde = z / torch.sqrt(self.r0 * self.r0 + (z * z).sum(dim=-1, keepdim=True))
        w_hat = self.w / (self.w.norm() + 1e-6)
        logits = (self.s * (z_tilde @ w_hat) + self.b0).unsqueeze(-1)
        if not self.training:
            self.last_z_norm = z.detach().norm(dim=-1)
        return logits, z_tilde

    def forward(self, f):
        return self.forward_with_ball(f)[0]


# ----------------------------------------------------------------------------- model
class EquiBANv2(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        d, p, dec, e = cfg["DRUG"], cfg["PROTEIN"], cfg["DECODER"], cfg["EQUIBAN"]
        if e["DRUG_ARCH"] == "equi_gnn":
            self.drug = EquiDrugGNNv2()
        elif e["DRUG_ARCH"] == "gcn_ln":                  # ablation B2: EquiBAN-Core v2
            self.drug = DrugGCNLN(ATOM_FEAT_DIM, d["NODE_IN_EMBEDDING"], d["HIDDEN_LAYERS"])
        else:
            raise ValueError(f"unknown EQUIBAN.DRUG_ARCH {e['DRUG_ARCH']!r}")
        self.protein = EquiProteinESM(e["ESM_DIM"], p["NUM_FILTERS"][-1], e["TOKEN_DROP"], 0.15)
        self.ban = GrandCanonicalBANv2(d["HIDDEN_LAYERS"][-1], p["NUM_FILTERS"][-1])
        self.head = UnitBallClassifier(self.ban.heads * self.ban.d_head, 256, dec["OUT_DIM"], e["DEC_DROP"], e["S_MAX"])

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        q, u, k, vc = self.ban.project(v_d, v_p, bg_d.mask, pmask)
        f, att, _ = self.ban.interact(q, u, bg_d.mask, k, vc, pmask)
        score = self.head(f)
        return (v_d, v_p, f, score) if mode == "train" else (v_d, v_p, score, att)


# ----------------------------------------------------------------------------- training
def build_optimizer_v2(model, lr, wd):
    """G1: weight matrices (wd). G2: biases/LN/gates/head scalars (wd=0). G3: raw_beta, raw_mu only (10x LR, wd=0)."""
    g1, g2, g3 = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.split('.')[-1] in SCALAR_LR_KEYS:
            g3.append(p)
        elif p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS_V2):
            g1.append(p)
        else:
            g2.append(p)
    return torch.optim.AdamW([{"params": g1, "lr": lr, "weight_decay": wd},
                              {"params": g2, "lr": lr, "weight_decay": 0.0},
                              {"params": g3, "lr": 10 * lr, "weight_decay": 0.0}], lr=lr)


def random_derangement(b, device, generator=None):
    """Uniform random single-cycle permutation of {0..b-1} with zero fixed points (b >= 2)."""
    r = torch.randperm(b, device=device, generator=generator)
    inv = torch.argsort(r)
    return r[(inv + 1) % b]


class EquiBANv2Trainer(EquiBANTrainer):
    """AdamW(3 groups) + warmup/cosine + clip + parameter EMA + non-cognate null grounding.  Reuses Trainer.train untouched."""

    def __init__(self, train_model, ema_model, optim, device, train_dl, val_dl, test_dl, train_pos_keys, experiment=None, **cfg):
        super().__init__(train_model, ema_model, optim, device, train_dl, val_dl, test_dl, experiment=experiment, **cfg)
        self.train_pos_keys = train_pos_keys.to(device).sort().values
        self.lambda_null, self.gamma_0 = float(self.e["LAMBDA_NULL"]), float(self.e["GAMMA0"])
        self.train_bce_epoch, self.train_null_epoch = [], []
        self.history = {k: [] for k in ("val_auroc", "val_auprc", "val_loss", "val_ece", "val_brier", "val_rms_logit",
                                        "val_s", "val_b0", "val_mu_mean", "val_beta_mean", "val_gamma_pos", "val_gamma_neg",
                                        "val_z_norm_pos", "val_z_norm_neg", "val_leff_ratio")}

    def _null_loss(self, m, bg, vp, q, u, k, vc, pmask):
        B = vp.size(0)
        pi = random_derangement(B, self.device)
        pid = vp[:, 0]
        m_cf = (bg.did != bg.did[pi]) & (pid != pid[pi]) & \
               (~torch.isin(bg.did * PAIR_KEY_BASE + pid[pi], self.train_pos_keys))
        if not bool(m_cf.any()):
            return None
        f_cf, _, gamma_cf = m.ban.interact(q, u, bg.mask, k[pi], vc[pi], pmask[pi])
        _, z_cf = m.head.forward_with_ball(f_cf)
        zc, gc = z_cf[m_cf], gamma_cf[m_cf]
        zc_mean = zc.mean(0, keepdim=True)
        w_hat = m.head.w / (m.head.w.norm() + 1e-6)
        l_var = ((zc - zc_mean) ** 2).sum(-1).mean()
        l_mean = 0.25 * (zc_mean ** 2).sum()
        l_pos = F.relu(zc @ w_hat).pow(2).mean()
        l_gam = F.relu(gc - self.gamma_0).pow(2).mean()
        return l_var + l_mean + l_pos + l_gam

    def train_epoch(self):
        m = self.train_model
        m.train()
        eps = self.e["LABEL_SMOOTH"]
        w_null = self.lambda_null * min(1.0, self.current_epoch / 3.0)
        tot, tot_bce, tot_null = 0.0, 0.0, 0.0
        for bg, vp, labels in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            bg, vp, labels = bg.to(self.device), vp.to(self.device), labels.float().to(self.device)
            self.optim.zero_grad(set_to_none=True)
            v_d = m.drug(bg)
            v_p, pmask = m.protein(vp)
            q, u, k, vc = m.ban.project(v_d, v_p, bg.mask, pmask)
            f, _, _ = m.ban.interact(q, u, bg.mask, k, vc, pmask)
            logits, _ = m.head.forward_with_ball(f)
            loss_bce = F.binary_cross_entropy_with_logits(logits.squeeze(1), labels * (1 - eps) + 0.5 * eps)
            loss, loss_null = loss_bce, None
            if self.lambda_null > 0 and vp.size(0) >= 2:
                loss_null = self._null_loss(m, bg, vp, q, u, k, vc, pmask)
                if loss_null is not None:
                    loss = loss_bce + w_null * loss_null
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.e["CLIP"])
            self.optim.step()
            self.sched.step()
            self._ema_update()
            tot += loss.item()
            tot_bce += loss_bce.item()
            tot_null += loss_null.item() if loss_null is not None else 0.0
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)
                self.experiment.log_metric("train_step lr", self.sched.get_last_lr()[0], step=self.step)
        n = len(self.train_dataloader)
        self.train_bce_epoch.append(tot_bce / n)
        self.train_null_epoch.append(tot_null / n)
        print(f'Training at Epoch {self.current_epoch} with training loss {tot / n} (bce {tot_bce / n}, null {tot_null / n})')
        return tot / n

    @torch.no_grad()
    def _predict(self, model, loader):
        model.eval()
        out = {k: [] for k in ("y", "logit", "gamma", "f_norm", "z_norm", "eff", "n_atoms", "prot_len")}
        losses = []
        max_len = model.protein.table.size(1)
        for v_d, v_p, labels in loader:
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            score = model(v_d, v_p)[3]
            losses.append(binary_cross_entropy(score, labels)[1].item())
            out["y"].append(labels.cpu()), out["logit"].append(score.squeeze(1).cpu())
            out["n_atoms"].append(v_d.mask.sum(1).cpu())
            out["prot_len"].append((v_p[:, 1:] != 0).sum(1).clamp(max=max_len).cpu())
            for key, val in (("gamma", model.ban.last_gamma), ("f_norm", model.ban.last_f_norm),
                             ("eff", model.ban.last_eff_pocket_len), ("z_norm", model.head.last_z_norm)):
                out[key].append(val.cpu())
        res = {k: np.concatenate([t.numpy() for t in v]) for k, v in out.items()}
        res["loss"] = float(np.mean(losses))
        res["prob"] = 1.0 / (1.0 + np.exp(-res["logit"].astype(np.float64)))
        return res

    def _solvent_stats(self, model, res):
        g, pos, z = res["gamma"], res["y"] > 0.5, res["z_norm"]
        ratio = res["eff"] / np.maximum(res["prot_len"], 1)
        mean = lambda a, m: float(a[m].mean()) if m.any() else None
        return {"s": float(model.head.s.item()), "b0": float(model.head.b0.item()),
                "mu_mean": float(model.ban.mu.mean().item()), "beta_mean": float(model.ban.beta.mean().item()),
                "gamma_pos": mean(g, pos), "gamma_neg": mean(g, ~pos),
                "z_norm_pos": mean(z, pos), "z_norm_neg": mean(z, ~pos), "leff_ratio": float(ratio.mean())}

    @torch.no_grad()
    def _probe(self, model, loader, seeds=(0, 1, 2)):
        """Test-time modality-permutation probe on pre-encoded features: AUROC with drug / protein shuffled in-batch."""
        model.eval()
        ys, obs, d_shuf, p_shuf, cf_z = [], [], [[] for _ in seeds], [[] for _ in seeds], []
        gens = [torch.Generator(device=self.device).manual_seed(1000 + s) for s in seeds]
        for bg, vp, labels in loader:
            bg, vp, labels = bg.to(self.device), vp.to(self.device), labels.float()
            B = vp.size(0)
            if B < 2:
                continue
            v_d = model.drug(bg)
            v_p, pmask = model.protein(vp)
            q, u, k, vc = model.ban.project(v_d, v_p, bg.mask, pmask)
            f, _, _ = model.ban.interact(q, u, bg.mask, k, vc, pmask, store=False)
            ys.append(labels), obs.append(model.head(f).squeeze(1).cpu())
            pid = vp[:, 0]
            for i, g in enumerate(gens):
                pi = random_derangement(B, self.device, g)
                f_d, _, _ = model.ban.interact(q[pi], u[pi], bg.mask[pi], k, vc, pmask, store=False)        # (d_pi(i), p_i)
                d_shuf[i].append(model.head(f_d).squeeze(1).cpu())
                f_p, _, _ = model.ban.interact(q, u, bg.mask, k[pi], vc[pi], pmask[pi], store=False)        # (d_i, p_pi(i))
                lg, z_tilde = model.head.forward_with_ball(f_p)
                p_shuf[i].append(lg.squeeze(1).cpu())
                ok = (bg.did != bg.did[pi]) & (pid != pid[pi])
                cf_z.append(z_tilde[ok].norm(dim=-1).cpu())
        y = torch.cat(ys).numpy()
        auc = lambda s: float(roc_auc_score(y, torch.cat(s).numpy()))
        a_obs = auc(obs)
        a_d = float(np.mean([auc(s) for s in d_shuf]))
        a_p = float(np.mean([auc(s) for s in p_shuf]))
        return {"probe_obs_auroc": a_obs, "drug_shuf_auroc": a_d, "prot_shuf_auroc": a_p,
                "pure_int_gain": a_obs - max(a_d, a_p), "cf_z_norm_mean": float(torch.cat(cf_z).mean())}

    def _final_metrics(self, model, prefix):
        res = self._predict(model, self.test_dataloader)
        pred = (res["prob"] >= 0.5).astype(int)
        cal = self._calibration(res)
        metrics = {f"{prefix}_auroc": float(roc_auc_score(res["y"], res["prob"])),
                   f"{prefix}_auprc": float(average_precision_score(res["y"], res["prob"])),
                   f"{prefix}_test_loss": res["loss"], f"{prefix}_ece": cal["ece"], f"{prefix}_brier": cal["brier"],
                   f"{prefix}_fixed_p05_acc": float(accuracy_score(res["y"], pred)),
                   f"{prefix}_fixed_p05_f1": float(f1_score(res["y"], pred))}
        metrics.update({f"{prefix}_{k}": v for k, v in self._probe(model, self.test_dataloader).items()})
        return res, metrics

    def train(self):
        result = Trainer.train(self)                    # untouched legacy loop + legacy test metrics on best_model
        _, ep100 = self._final_metrics(self.model, "ep100")
        best_res, best = self._final_metrics(self.best_model, "best")
        extended = {**ep100, **best,
                    "collapse_gap_auroc": float(self.test_metrics["auroc"] - ep100["ep100_auroc"]),
                    "best_epoch": self.best_epoch, "test_metrics": self.test_metrics, "lambda_null": self.lambda_null,
                    "history": {"train_loss": self.train_loss_epoch, "train_bce": self.train_bce_epoch,
                                "train_null": self.train_null_epoch, **self.history},
                    "n_params": sum(p.numel() for p in self.train_model.parameters())}
        with open(os.path.join(self.output_dir, "metrics_extended.json"), "w") as fh:
            json.dump(extended, fh, default=_jsonable, indent=1)
        np.savez_compressed(os.path.join(self.output_dir, "test_diagnostics.npz"),
                            y_true=best_res["y"].astype(np.int8), y_prob=best_res["prob"].astype(np.float32),
                            logits=best_res["logit"].astype(np.float32), f_norm=best_res["f_norm"],
                            z_norm=best_res["z_norm"], gamma=best_res["gamma"], n_atoms=best_res["n_atoms"].astype(np.int16),
                            prot_len=best_res["prot_len"].astype(np.int16), eff_pocket_len=best_res["eff"])
        return result
