"""EquiBAN v3 (Round 3): ESM-anchored protein encoder, tied pocket-measure BAN, occupancy-gated open unit-ball head,
purity-weighted BCE + same-entity contrast + non-cognate null grounding.  Implements the 6 locked fixes of Fresh Critic #5.

Zero BatchNorm, zero buffers, uniform 1x LR, two AdamW groups.
Parameter budget: drug 309,800 + protein 309,696 + attention 135,761 + head 163,971 = 919,228.

Tensor shapes: drug h_d [B, N, 128]; protein h_p [B, L, 128]; q_hat/u_hat [B, H=8, N, 64]; v_hat [B, 8, L, 64];
log_pi [B, L]; pooled f [B, 512]; gamma_bar [B]; logits [B, 1].
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from equiban import EquiBANTrainer, FrozenTableRef, _jsonable
from equiban_v2 import (PAIR_KEY_BASE, EquiDrugGNNv2, build_train_pos_keys, random_derangement)  # noqa: F401 (re-export)
from models import binary_cross_entropy
from trainer import Trainer

NO_DECAY_KEYS_V3 = ("dist_bias", "g_bond", "bond_bias", "a_bilin")


def _inv_sigmoid2(s):
    """raw such that sigmoid(2 * raw) = s."""
    s = torch.as_tensor(s, dtype=torch.float32)
    return 0.5 * torch.log(s / (1.0 - s))


def ln_no_aff(x):
    """Parameter-free LayerNorm over the last dim."""
    return F.layer_norm(x, (x.size(-1),))


# ----------------------------------------------------------------------------- protein encoder (309,696 params)
class EquiProteinESMv3(nn.Module):
    """Frozen ESM-2 -> LN -> token drop -> bias-free orthogonal anchor 1x1 conv -> 3 Pre-LN dilated residual blocks.

    h_out = LN(LN0(h_anc) + alpha * drop(LN0(c3 - h_anc))),  alpha = alpha_max * sigmoid(raw_alpha) in (0, alpha_max).
    """

    def __init__(self, esm_dim=480, channels=128, token_drop=0.10, prot_drop=0.20, alpha_max=0.60, kernel=5,
                 dilations=(1, 2, 4)):
        super().__init__()
        self.token_drop, self.prot_drop, self.alpha_max, self.channels = token_drop, prot_drop, alpha_max, channels
        self._ref = FrozenTableRef(torch.zeros(1, 1, esm_dim, dtype=torch.float16))
        self.ln_in = nn.LayerNorm(esm_dim)
        self.tok_drop = nn.Dropout(token_drop)
        self.w_anc = nn.Conv1d(esm_dim, channels, kernel_size=1, bias=False)
        nn.init.orthogonal_(self.w_anc.weight.view(channels, esm_dim))
        self.lns = nn.ModuleList([nn.LayerNorm(channels) for _ in dilations])
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, padding=d * (kernel - 1) // 2, dilation=d)
                                    for d in dilations])
        self.act, self.drop = nn.SiLU(), nn.Dropout(prot_drop)
        init = 0.20 / alpha_max                                           # alpha(0) = 0.20
        self.raw_alpha = nn.Parameter(torch.full((channels,), math.log(init / (1.0 - init))))
        self.ln_out = nn.LayerNorm(channels)
        self.last_anchor_cos = None

    @property
    def table(self):
        return self._ref.table

    def set_table(self, table):
        self._ref.table = table

    @property
    def alpha(self):
        return self.alpha_max * torch.sigmoid(self.raw_alpha)

    def forward(self, v):
        pid, tok = v[:, 0], v[:, 1:]
        L = min(tok.size(1), self.table.size(1))
        lens = (tok != 0).sum(1).clamp(max=L)
        mask = torch.arange(L, device=v.device)[None] < lens[:, None]
        m = mask.unsqueeze(-1)
        e = self.ln_in(self.table[pid, :L].float()) * m
        e = self.tok_drop(e)                                                         # inverted token dropout
        h_anc = self.w_anc(e.transpose(1, 2)).transpose(1, 2) * m                    # [B, L, C]
        h = h_anc
        for ln, conv in zip(self.lns, self.convs):
            z = (ln(h) * m).transpose(1, 2)
            z = self.drop(self.act(conv(z))).transpose(1, 2) * m
            h = (h + z) * m
        delta = (h - h_anc) * m
        a_n = ln_no_aff(h_anc) * m
        h_out = self.ln_out(a_n + self.alpha * F.dropout(ln_no_aff(delta) * m, p=self.prot_drop, training=self.training)) * m
        if not self.training:
            with torch.no_grad():
                dot = (a_n * h_out).sum((1, 2))
                self.last_anchor_cos = dot / (a_n.norm(dim=(1, 2)) * h_out.norm(dim=(1, 2))).clamp(min=1e-12)
        return h_out, mask


# ----------------------------------------------------------------------------- tied pocket BAN (135,761 params)
class TiedPocketBANv3(nn.Module):
    """Shared protein site measure pi + indefinite bilinear form + Langmuir sink (learnable mu_h), first-order readout."""
    BETA_LO, BETA_HI, MU_LO, MU_HI = 1.0, 20.0, -0.5, 5.0

    def __init__(self, d_atom=128, d_prot=128, heads=8, d_head=64, site_tau=3.0, out_drop=0.15):
        super().__init__()
        self.heads, self.d_head, self.site_tau = heads, d_head, site_tau
        self.W_u = nn.Linear(d_atom, heads * d_head, bias=False)
        self.W_v = nn.Linear(d_prot, heads * d_head, bias=False)
        a = torch.ones(heads, d_head)
        a[:, d_head // 2:] = -1.0                                                    # indefinite signature (+32, -32)
        self.a_bilin = nn.Parameter(a)
        self.site_fc1 = nn.Linear(d_prot, 32)
        self.site_fc2 = nn.Linear(32, 1)
        nn.init.normal_(self.site_fc2.weight, 0.0, 0.02)
        nn.init.zeros_(self.site_fc2.bias)
        beta0, mu0 = torch.linspace(6.0, 10.0, heads), torch.linspace(0.30, 0.90, heads)
        self.raw_beta = nn.Parameter(_inv_sigmoid2((beta0 - self.BETA_LO) / (self.BETA_HI - self.BETA_LO)))
        self.raw_mu = nn.Parameter(_inv_sigmoid2((mu0 - self.MU_LO) / (self.MU_HI - self.MU_LO)))
        self.out_drop = nn.Dropout(out_drop)
        self.last_gamma = self.last_gamma_bar = self.last_f_norm = self.last_eff_frac = None

    @property
    def beta(self):
        return self.BETA_LO + (self.BETA_HI - self.BETA_LO) * torch.sigmoid(2.0 * self.raw_beta)

    @property
    def mu(self):
        return self.MU_LO + (self.MU_HI - self.MU_LO) * torch.sigmoid(2.0 * self.raw_mu)

    def project(self, h_d, h_p, pmask):
        """-> q_hat, u_hat [B, H, N, d_h]; v_hat [B, H, L, d_h]; log_pi [B, L] (normalised over valid residues)."""
        B, N, _ = h_d.shape
        L, H, dh = h_p.size(1), self.heads, self.d_head
        s_site = self.site_fc2(F.silu(self.site_fc1(h_p))).squeeze(-1)
        site_logits = (self.site_tau * torch.tanh(s_site)).masked_fill(~pmask, float('-inf'))
        log_pi = F.log_softmax(site_logits, dim=-1)
        u = self.W_u(h_d).view(B, N, H, dh).transpose(1, 2)
        u_hat = F.normalize(u - u.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
        v = self.W_v(h_p).view(B, L, H, dh).transpose(1, 2)
        v_hat = F.normalize(v - v.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
        q_hat = F.normalize(u_hat * self.a_bilin.view(1, H, 1, dh), dim=-1, eps=1e-6)
        if not self.training:
            with torch.no_grad():
                pi = log_pi.exp()
                ent = -torch.where(pmask, pi * log_pi, torch.zeros_like(pi)).sum(-1)
                self.last_eff_frac = ent.exp() / pmask.sum(-1).clamp(min=1).to(pi.dtype)
        return q_hat, u_hat, v_hat, log_pi

    def interact(self, q_hat, u_hat, v_hat, log_pi, dmask, pmask, return_attn=False):
        """-> (f [B, 512], gamma_bar [B], gamma_h [B, H], p [B, H, N, L] | None)."""
        B, H, N, dh = u_hat.shape
        e_pair = torch.matmul(q_hat, v_hat.transpose(-1, -2))                        # [B, H, N, L] in [-1, 1]
        a = log_pi[:, None, None, :] + self.beta.view(1, H, 1, 1) * e_pair
        a = a.masked_fill(~pmask[:, None, None, :], float('-inf'))                   # post-sum mask
        log_z = self.mu.view(1, H, 1, 1).expand(B, H, N, 1)
        log_denom = torch.logsumexp(torch.cat([a, log_z], dim=-1), dim=-1, keepdim=True)
        p = torch.exp(a - log_denom) * pmask[:, None, None, :].to(a.dtype)
        dm = dmask[:, None, :].to(p.dtype)
        theta = p.sum(dim=-1) * dm                                                   # [B, H, N]
        ctx = torch.matmul(p, v_hat)
        z_atom = math.sqrt(dh) * u_hat * ctx
        num = (z_atom * dm.unsqueeze(-1)).sum(dim=2)                                 # [B, H, dh]
        den = 4.0 + theta.sum(dim=-1, keepdim=True)
        f = self.out_drop((num / den).reshape(B, H * dh))
        n_atoms = dmask.sum(dim=-1).clamp(min=1).to(p.dtype)
        gamma_h = theta.sum(dim=-1) / n_atoms[:, None]
        gamma_bar = gamma_h.mean(dim=-1)
        if not self.training:
            self.last_gamma, self.last_gamma_bar, self.last_f_norm = gamma_h.detach(), gamma_bar.detach(), f.detach().norm(dim=-1)
        return f, gamma_bar, gamma_h, (p if return_attn else None)


# ----------------------------------------------------------------------------- head (163,971 params)
class OccupancyGatedUnitBallHead(nn.Module):
    """f -> Frobenius-capped bias-free MLP -> open unit ball u -> c = <u, w_hat> -> occupancy-gated logit."""
    WGAM_LO, WGAM_HI, EPS = 0.5, 2.5, 0.05

    def __init__(self, in_dim=512, hidden=256, out_dim=128, drop=0.20, s_max=8.0, s_init=6.0, r0=1.0, b_prior=0.0,
                 b_range=0.85):
        super().__init__()
        self.s_max, self.r0, self.b_range, self.b_prior = s_max, r0, b_range, float(b_prior)   # plain floats (no buffers)
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, out_dim, bias=False)
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc2.weight, mode='fan_in', nonlinearity='linear')
        self.c1, self.c2 = 1.5 * math.sqrt(2.0 * hidden), 1.5 * math.sqrt(float(out_dim))      # 33.94, 16.97
        self.drop = nn.Dropout(drop)
        self.w = nn.Parameter(torch.randn(out_dim))
        self.raw_s = nn.Parameter(torch.full((1,), 0.5 * math.log(s_init / (s_max - s_init))))
        self.raw_b0 = nn.Parameter(torch.zeros(1))
        self.raw_w_gam = nn.Parameter(torch.zeros(1))                                           # w_gam(0) = 1.5
        self.last_z_norm = None

    def set_prior(self, pos_rate):
        pos_rate = min(max(float(pos_rate), 1e-3), 1 - 1e-3)
        self.b_prior = math.log(pos_rate / (1.0 - pos_rate))

    @property
    def s(self):
        return self.s_max * torch.sigmoid(2.0 * self.raw_s)

    @property
    def b0(self):
        return self.b_prior + self.b_range * torch.tanh(self.raw_b0)

    @property
    def w_gam(self):
        return self.WGAM_LO + (self.WGAM_HI - self.WGAM_LO) * torch.sigmoid(self.raw_w_gam)

    def forward(self, f, gamma_bar):
        w1, w2 = self.fc1.weight, self.fc2.weight
        w1_eff = w1 * (self.c1 / w1.norm().clamp(min=self.c1))
        w2_eff = w2 * (self.c2 / w2.norm().clamp(min=self.c2))
        z = F.linear(self.drop(F.silu(F.linear(f, w1_eff))), w2_eff)                  # [B, 128]
        u = z / torch.sqrt(self.r0 ** 2 + (z * z).sum(dim=-1, keepdim=True))
        w_hat = F.normalize(self.w, dim=0, eps=1e-6)
        c = torch.matmul(u, w_hat)
        eps = self.EPS
        g = 0.5 * (1.0 + gamma_bar) * c - 0.5 * (1.0 - gamma_bar) * (torch.sqrt(c * c + eps * eps) - eps)
        logit = self.b0 + self.w_gam * (gamma_bar - 0.48) + self.s * g
        if not self.training:
            self.last_z_norm = z.detach().norm(dim=-1)
        return logit.unsqueeze(-1), u, c, z


# ----------------------------------------------------------------------------- model
class EquiBANv3(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        d, dec, e = cfg["DRUG"], cfg["DECODER"], cfg["EQUIBAN"]
        if e["DRUG_ARCH"] != "equi_gnn":
            raise ValueError(f"EquiBAN_v3 supports EQUIBAN.DRUG_ARCH 'equi_gnn' only, got {e['DRUG_ARCH']!r}")
        self.drug = EquiDrugGNNv2()
        self.protein = EquiProteinESMv3(e["ESM_DIM"], 128, e["TOKEN_DROP"], e["PROT_DROP"], e["ALPHA_MAX"])
        self.ban = TiedPocketBANv3(d["HIDDEN_LAYERS"][-1], 128, site_tau=e["SITE_TAU"], out_drop=e["OUT_DROP"])
        self.head = OccupancyGatedUnitBallHead(self.ban.heads * self.ban.d_head, 256, dec["OUT_DIM"], e["DEC_DROP"], e["S_MAX"])

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        q, u, v, log_pi = self.ban.project(v_d, v_p, pmask)
        f, gamma_bar, _, _ = self.ban.interact(q, u, v, log_pi, bg_d.mask, pmask)
        score = self.head(f, gamma_bar)[0]
        return v_d, v_p, f, score                         # identical tuple layout in every mode


# ----------------------------------------------------------------------------- purity weights & sampler
def _purity_terms(df):
    """-> (u_P Series by Protein, u_D Series by SMILES, w_tilde per row, norm1, norm0)."""
    y = df['Y'].values.astype(np.float64)

    def u_of(col):
        g = df.assign(_y=y).groupby(col)['_y'].agg(['count', 'sum'])
        q = (g['sum'] + 0.5) / (g['count'] + 1.0)
        return 4.0 * q * (1.0 - q)
    u_p, u_d = u_of('Protein'), u_of('SMILES')
    wt = 0.25 + 0.75 * np.sqrt(u_p.reindex(df['Protein'].values).values * u_d.reindex(df['SMILES'].values).values)
    pos = y > 0.5
    norm1 = 1.0 / wt[pos].mean() if pos.any() else 1.0
    norm0 = 1.0 / wt[~pos].mean() if (~pos).any() else 1.0
    return u_p, u_d, wt, norm1, norm0


def compute_purity_weights(df_tr):
    """Prior-preserving per-row weights: mean(w | y=1) = mean(w | y=0) = 1  =>  mean(w) = 1, mean(w*y) = mean(y)."""
    _, _, wt, n1, n0 = _purity_terms(df_tr)
    return wt * np.where(df_tr['Y'].values > 0.5, n1, n0)


def build_purity_tables(df_tr, smiles_map, pid_map, device):
    """GPU lookup tables (u_P[pid], u_D[did]) + class norms so that w = (0.25+0.75 sqrt(uP uD)) * norm[y] on any batch."""
    u_p, u_d, _, n1, n0 = _purity_terms(df_tr)
    tp, td = torch.ones(len(pid_map)), torch.ones(len(smiles_map))
    for s, v in u_p.items():
        tp[pid_map[s]] = float(v)
    for s, v in u_d.items():
        td[smiles_map[s]] = float(v)
    return tp.to(device), td.to(device), float(n1), float(n0)


class ContrastPairedSampler(torch.utils.data.Sampler):
    """Single-pass batch sampler: K = N // B batches of exact size B, each index at most once per epoch, with disjoint
    opposite-label same-protein / same-SMILES pairs spread evenly over all K batches."""

    def __init__(self, df_tr, batch_size, seed=0, pair_frac=0.125):
        self.B, self.seed, self.pair_frac, self.epoch = int(batch_size), int(seed), float(pair_frac), 0
        self.N = len(df_tr)
        self.K = self.N // self.B
        y = df_tr['Y'].values > 0.5
        self.groups = []                                           # per entity type: list of (pos_idx, neg_idx) arrays
        for col in ('Protein', 'SMILES'):
            codes = df_tr[col].astype('category').cat.codes.values
            order = np.argsort(codes, kind='stable')
            bounds = np.flatnonzero(np.diff(codes[order])) + 1
            grp = []
            for idx in np.split(order, bounds):
                p, n = idx[y[idx]], idx[~y[idx]]
                if len(p) and len(n):
                    grp.append((p, n))
            self.groups.append(grp)

    def __len__(self):
        return self.K

    def _pairs(self, rng):
        used = np.zeros(self.N, dtype=bool)
        pairs = []
        for t in rng.permutation(len(self.groups)):
            grp = self.groups[t]
            for gi in rng.permutation(len(grp)):
                p, n = grp[gi]
                p, n = p[~used[p]], n[~used[n]]
                m = min(len(p), len(n))
                if m == 0:
                    continue
                p, n = rng.permutation(p)[:m], rng.permutation(n)[:m]
                used[p] = used[n] = True
                pairs.append(np.stack([p, n], 1))
        return np.concatenate(pairs, 0) if pairs else np.zeros((0, 2), dtype=np.int64)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        pairs = self._pairs(rng)
        K, B = self.K, self.B
        mp = min(len(pairs), K * max(1, int(B * self.pair_frac)))
        pairs = pairs[rng.permutation(len(pairs))[:mp]]
        taken = np.zeros(self.N, dtype=bool)
        taken[pairs.ravel()] = True
        rest = rng.permutation(np.flatnonzero(~taken))
        pos = 0
        for k in range(K):
            n_k = (k + 1) * mp // K - k * mp // K
            lo = k * mp // K
            idx = pairs[lo:lo + n_k].ravel()
            need = B - len(idx)
            batch = np.concatenate([idx, rest[pos:pos + need]])
            pos += need
            yield rng.permutation(batch).tolist()


# ----------------------------------------------------------------------------- training
def build_optimizer_v3(model, lr, wd):
    """Exactly 2 AdamW groups at uniform LR: G1 weight matrices (wd), G2 everything else (wd = 0)."""
    g1, g2 = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g1 if p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS_V3) else g2).append(p)
    return torch.optim.AdamW([{"params": g1, "lr": lr, "weight_decay": wd},
                              {"params": g2, "lr": lr, "weight_decay": 0.0}], lr=lr)


class _TrimLoader(object):
    """Yields (v_d, v_p, y) from loaders whose batches are 3-, 4- or 5-tuples."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for b in self.loader:
            yield b[0], b[1], b[2]


class EquiBANv3Trainer(EquiBANTrainer):
    def __init__(self, train_model, ema_model, optim, device, train_dl, val_dl, test_dl, train_pos_keys, purity=None,
                 experiment=None, **cfg):
        super().__init__(train_model, ema_model, optim, device, train_dl, val_dl, test_dl, experiment=experiment, **cfg)
        e = self.e
        self.train_pos_keys = train_pos_keys.to(device).sort().values
        self.purity = purity                                         # (u_P table, u_D table, norm1, norm0) | None
        self.lambda_contra, self.lambda_null = float(e["CONTRA_LAMBDA"]), float(e["NULL_LAMBDA"])
        self.contra_temp, self.null_gam_var_w = float(e["CONTRA_TEMP"]), float(e["NULL_GAM_VAR_W"])
        self.train_bce_epoch, self.train_contra_epoch, self.train_null_epoch = [], [], []
        self.history = {k: [] for k in ("val_auroc", "val_auprc", "val_loss", "val_ece", "val_brier", "val_rms_logit",
                                        "beta_mean", "mu_mean", "alpha_mean", "w_gam", "s", "gamma_pos", "gamma_neg",
                                        "L_eff_frac", "z_rms", "anchor_cos")}

    # ---- losses
    def _weights(self, pid, did, y):
        if self.purity is None:
            return torch.ones_like(y)
        tp, td, n1, n0 = self.purity
        wt = 0.25 + 0.75 * torch.sqrt(tp[pid] * td[did])
        return wt * torch.where(y > 0.5, wt.new_tensor(n1), wt.new_tensor(n0))

    def _contrast_loss(self, ell, pid, did, y):
        m_pm = ((pid[:, None] == pid[None, :]) | (did[:, None] == did[None, :])) & (y[:, None] > 0.5) & (y[None, :] < 0.5)
        diff = (ell[:, None] - ell[None, :]) / self.contra_temp
        sp = F.softplus(-diff) * m_pm.to(ell.dtype)
        cnt = m_pm.sum(dim=1)
        valid = cnt > 0
        if not bool(valid.any()):
            return ell.new_zeros(())
        return (sp[valid].sum(dim=1) / cnt[valid].to(ell.dtype)).mean()

    def _null_loss(self, m, q, u, v, log_pi, dmask, pmask, pid, did):
        B = pid.size(0)
        pi = random_derangement(B, self.device)
        m_cf = (pid[pi] != pid) & (~torch.isin(did * PAIR_KEY_BASE + pid[pi], self.train_pos_keys))
        if int(m_cf.sum()) < 2:
            return None
        f_cf, gamma_cf, _, _ = m.ban.interact(q, u, v[pi], log_pi[pi], dmask, pmask[pi])
        _, u_cf, c_cf, _ = m.head(f_cf, gamma_cf)
        u_c, c_c, g_c = u_cf[m_cf], c_cf[m_cf], gamma_cf[m_cf]
        l_var = u_c.var(dim=0, unbiased=False).sum()
        l_mean = u_c.mean(dim=0).pow(2).sum()
        l_hinge = F.relu(c_c).pow(2).mean()
        l_gvar = g_c.var(unbiased=False)
        return l_var + 0.25 * l_mean + l_hinge + self.null_gam_var_w * l_gvar

    def train_epoch(self):
        m = self.train_model
        m.train()
        ramp = min(1.0, self.current_epoch / 3.0)
        tot = tot_bce = tot_con = tot_null = 0.0
        for batch in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            bg, vp, y = batch[0].to(self.device), batch[1].to(self.device), batch[2].float().to(self.device)
            pid, did = vp[:, 0], bg.did
            self.optim.zero_grad(set_to_none=True)
            v_d = m.drug(bg)
            v_p, pmask = m.protein(vp)
            q, u, v, log_pi = m.ban.project(v_d, v_p, pmask)
            f, gamma_bar, _, _ = m.ban.interact(q, u, v, log_pi, bg.mask, pmask)
            logit, _, _, _ = m.head(f, gamma_bar)
            ell = logit.squeeze(-1)
            w_b = self._weights(pid, did, y)
            loss_bce = (w_b * F.binary_cross_entropy_with_logits(ell, y, reduction='none')).mean()
            loss, l_con, l_null = loss_bce, None, None
            if self.lambda_contra > 0:
                l_con = self._contrast_loss(ell, pid, did, y)
                loss = loss + ramp * self.lambda_contra * l_con
            if self.lambda_null > 0 and vp.size(0) >= 2:
                l_null = self._null_loss(m, q, u, v, log_pi, bg.mask, pmask, pid, did)
                if l_null is not None:
                    loss = loss + ramp * self.lambda_null * l_null
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.e["CLIP"])
            self.optim.step()
            self.sched.step()
            self._ema_update()
            tot += loss.item()
            tot_bce += loss_bce.item()
            tot_con += l_con.item() if l_con is not None else 0.0
            tot_null += l_null.item() if l_null is not None else 0.0
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)
                self.experiment.log_metric("train_step lr", self.sched.get_last_lr()[0], step=self.step)
        n = len(self.train_dataloader)
        self.train_bce_epoch.append(tot_bce / n)
        self.train_contra_epoch.append(tot_con / n)
        self.train_null_epoch.append(tot_null / n)
        print(f'Training at Epoch {self.current_epoch} with training loss {tot / n} '
              f'(bce {tot_bce / n}, contra {tot_con / n}, null {tot_null / n})')
        return tot / n

    # ---- evaluation
    @torch.no_grad()
    def _predict(self, model, loader):
        model.eval()
        keys = ("y", "logit", "gamma_bar", "f_norm", "z_norm", "eff_frac", "anchor_cos", "n_atoms", "prot_len")
        out = {k: [] for k in keys}
        losses = []
        max_len = model.protein.table.size(1)
        for batch in loader:
            v_d, v_p, labels = batch[0].to(self.device), batch[1].to(self.device), batch[2].float().to(self.device)
            score = model(v_d, v_p)[3]
            losses.append(binary_cross_entropy(score, labels)[1].item())
            out["y"].append(labels.cpu()), out["logit"].append(score.squeeze(1).cpu())
            out["n_atoms"].append(v_d.mask.sum(1).cpu())
            out["prot_len"].append((v_p[:, 1:] != 0).sum(1).clamp(max=max_len).cpu())
            for key, val in (("gamma_bar", model.ban.last_gamma_bar), ("f_norm", model.ban.last_f_norm),
                             ("z_norm", model.head.last_z_norm), ("eff_frac", model.ban.last_eff_frac),
                             ("anchor_cos", model.protein.last_anchor_cos)):
                out[key].append(val.cpu())
        res = {k: np.concatenate([t.numpy() for t in v]) for k, v in out.items()}
        res["loss"] = float(np.mean(losses))
        res["prob"] = 1.0 / (1.0 + np.exp(-res["logit"].astype(np.float64)))
        return res

    @torch.no_grad()
    def _probe(self, model, loader=None, res=None):
        """Diagnostics: beta_mean, mu_mean, alpha_mean, w_gam, s, gamma_pos/neg, L_eff_frac, z_rms, anchor_cos."""
        res = res if res is not None else self._predict(model, loader)
        g, pos = res["gamma_bar"], res["y"] > 0.5
        mean = lambda a, mk: float(a[mk].mean()) if mk.any() else None
        return {"beta_mean": float(model.ban.beta.mean()), "mu_mean": float(model.ban.mu.mean()),
                "alpha_mean": float(model.protein.alpha.mean()), "w_gam": float(model.head.w_gam),
                "s": float(model.head.s), "gamma_pos": mean(g, pos), "gamma_neg": mean(g, ~pos),
                "L_eff_frac": float(res["eff_frac"].mean()), "z_rms": float(np.sqrt(np.mean(res["z_norm"] ** 2))),
                "anchor_cos": float(res["anchor_cos"].mean())}

    def test(self, dataloader="test"):
        if dataloader != "val":
            saved = self.test_dataloader                      # Trainer.test unpacks exactly 3 items per batch
            self.test_dataloader = _TrimLoader(saved)
            try:
                return Trainer.test(self, "test")
            finally:
                self.test_dataloader = saved
        res = self._predict(self.model, self.val_dataloader)
        auroc, auprc = roc_auc_score(res["y"], res["prob"]), average_precision_score(res["y"], res["prob"])
        cal = self._calibration(res)
        vals = {"val_auroc": auroc, "val_auprc": auprc, "val_loss": res["loss"], "val_ece": cal["ece"],
                "val_brier": cal["brier"], "val_rms_logit": cal["rms_logit"], **self._probe(self.model, res=res)}
        for k, v in vals.items():
            self.history[k].append(v)
        return auroc, auprc, res["loss"]

    def train(self):
        result = Trainer.train(self)
        _, ep100 = self._final_metrics(self.model, "ep100")
        best_res, best = self._final_metrics(self.best_model, "best")
        extended = {**ep100, **best, "collapse_gap_auroc": float(self.test_metrics["auroc"] - ep100["ep100_auroc"]),
                    "best_epoch": self.best_epoch, "test_metrics": self.test_metrics,
                    "best_probe": self._probe(self.best_model, res=best_res),
                    "lambda_contra": self.lambda_contra, "lambda_null": self.lambda_null,
                    "history": {"train_loss": self.train_loss_epoch, "train_bce": self.train_bce_epoch,
                                "train_contra": self.train_contra_epoch, "train_null": self.train_null_epoch, **self.history},
                    "n_params": sum(p.numel() for p in self.train_model.parameters())}
        with open(os.path.join(self.output_dir, "metrics_extended.json"), "w") as fh:
            json.dump(extended, fh, default=_jsonable, indent=1)
        np.savez_compressed(os.path.join(self.output_dir, "test_diagnostics.npz"),
                            y_true=best_res["y"].astype(np.int8), y_prob=best_res["prob"].astype(np.float32),
                            logits=best_res["logit"].astype(np.float32), f_norm=best_res["f_norm"],
                            z_norm=best_res["z_norm"], gamma=best_res["gamma_bar"], n_atoms=best_res["n_atoms"].astype(np.int16),
                            prot_len=best_res["prot_len"].astype(np.int16), eff_pocket_len=best_res["eff_frac"])
        return result
