"""EquiBAN v4 (Round 4): 0-hop pharmacophore skip, Frobenius-capped ESM-anchored protein encoder, untied soft-ball pocket BAN
with beta-scaled Langmuir sink, r0=0.60 additive free-energy head, prior-preserving label smoothing and a fixed null grounding.
Implements the 5 locked fixes of Fresh Critic #7.

Zero BatchNorm, zero buffers, uniform 1x LR, two AdamW groups.
Parameter budget: drug 309,928 + protein 309,696 + attention 266,321 + head 163,971 = 1,049,916.

Tensor shapes: drug h_d [B, N, 128]; protein h_p [B, L, 128]; q_tilde/u_tilde [B, H=8, N, 64]; k_tilde/v_check [B, 8, L, 64];
log_pi [B, L]; pooled f [B, 512]; gamma_bar [B]; logits [B, 1].
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from equiban import EquiBANTrainer, FrozenTableRef
from equiban_v2 import (PAIR_KEY_BASE, EquiDrugGNNv2, build_train_pos_keys, random_derangement)  # noqa: F401 (re-export)
from equiban_v3 import (EquiBANv3Trainer, ContrastPairedSampler, build_purity_tables, compute_purity_weights)  # noqa: F401
from models import binary_cross_entropy

NO_DECAY_KEYS_V4 = ("dist_bias", "g_bond", "bond_bias", "w_anc")


def _inv_sigmoid_k(s, k):
    """raw such that sigmoid(k * raw) = s."""
    s = torch.as_tensor(s, dtype=torch.float32)
    return torch.log(s / (1.0 - s)) / k


def soft_ball(x, c=64.0):
    """Channel-centre along the last dim, then B_c(x) = x / sqrt(c + ||x||^2) (open ball of radius 1)."""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / torch.sqrt(c + (x * x).sum(dim=-1, keepdim=True))


# ----------------------------------------------------------------------------- drug encoder (309,928 params)
class EquiDrugGNNv4(EquiDrugGNNv2):
    """v2 encoder (309,800) + 128-d gated 0-hop pharmacophore skip: h_out = LN(h + sigmoid(raw_g_loc) * h0)."""

    def __init__(self, *a, g_loc_init=0.25, **kw):
        super().__init__(*a, **kw)
        dim = self.ln_in.normalized_shape[0]
        self.raw_g_loc = nn.Parameter(torch.full((dim,), math.log(g_loc_init / (1.0 - g_loc_init))))   # ndim 1 -> G2

    @property
    def g_loc(self):
        return torch.sigmoid(self.raw_g_loc)

    def forward(self, b):
        bonds = b.tadj.to(b.x.dtype)
        deg = (b.tadj.sum(1) > 0).sum(-1).to(b.x.dtype)
        dinv = (deg + 1.0).rsqrt()
        a_hat = bonds * dinv[:, None, :, None] * dinv[:, None, None, :]
        m_d = b.mask.unsqueeze(-1).to(b.x.dtype)
        h0 = self.ln_in(self.inp(b.x)) * m_d
        h = h0
        for blk in self.blocks:
            h = blk(h, a_hat, bonds, b.sp, b.mask)
        return self.ln_out(h + self.g_loc * h0) * m_d


# ----------------------------------------------------------------------------- protein encoder (309,696 params)
class EquiProteinESMv4(nn.Module):
    """Frozen ESM-2 -> LN -> whole-residue token drop -> row-normalised orthogonal anchor 1x1 conv -> 3 Pre-LN Frobenius-capped
    dilated conv blocks.   h_out = LN(h_anc + alpha * (h - h_anc)),  alpha = sigmoid(2 raw_alpha), alpha(0) = 0.70."""

    def __init__(self, esm_dim=480, channels=128, token_drop=0.10, conv_drop=0.15, conv_cap=18.0, alpha_init=0.70,
                 kernel=5, dilations=(1, 2, 4)):
        super().__init__()
        self.token_drop, self.conv_drop, self.conv_cap, self.channels, self.esm_dim = token_drop, conv_drop, conv_cap, channels, esm_dim
        self.dilations = tuple(dilations)
        self._ref = FrozenTableRef(torch.zeros(1, 1, esm_dim, dtype=torch.float16))
        self.ln_in = nn.LayerNorm(esm_dim)
        self.w_anc = nn.Conv1d(esm_dim, channels, kernel_size=1, bias=False)
        nn.init.orthogonal_(self.w_anc.weight.view(channels, esm_dim))
        self._anc0_ref = FrozenTableRef(F.normalize(self.w_anc.weight.detach().view(channels, esm_dim), dim=-1, eps=1e-6).clone())
        self.lns = nn.ModuleList([nn.LayerNorm(channels) for _ in dilations])
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, padding=d * (kernel - 1) // 2, dilation=d)
                                    for d in dilations])
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode='fan_in', nonlinearity='relu')      # ||W||_F = 16.0 at epoch 0
            nn.init.zeros_(conv.bias)
        self.raw_alpha = nn.Parameter(torch.full((channels,), 0.5 * math.log(alpha_init / (1.0 - alpha_init))))
        self.ln_out = nn.LayerNorm(channels)
        self.last_anchor_cos = None

    @property
    def table(self):
        return self._ref.table

    def set_table(self, table):
        self._ref.table = table

    @property
    def alpha(self):
        return torch.sigmoid(2.0 * self.raw_alpha)

    @torch.no_grad()
    def esm_drift_cos(self):
        """Mean cosine between the current and the initial row-normalised anchor projection rows (1.0 at step 0)."""
        w = F.normalize(self.w_anc.weight.detach().view(self.channels, self.esm_dim), dim=-1, eps=1e-6)
        ref = self._anc0_ref
        if ref.table.device != w.device:
            ref.table = ref.table.to(w.device)
        return (w * ref.table).sum(-1).mean()

    def forward(self, v):
        pid, tok = v[:, 0], v[:, 1:]
        L = min(tok.size(1), self.table.size(1))
        lens = (tok != 0).sum(1).clamp(max=L)
        mask = torch.arange(L, device=v.device)[None] < lens[:, None]
        m = mask.unsqueeze(-1).to(torch.float32)
        e = self.ln_in(self.table[pid, :L].float()) * m
        if self.training and self.token_drop > 0.0:                                     # whole-residue inverted dropout
            keep = (torch.rand(e.shape[:2], device=e.device) >= self.token_drop).to(e.dtype).unsqueeze(-1) / (1.0 - self.token_drop)
            e = e * keep
        w_eff = F.normalize(self.w_anc.weight.view(self.channels, self.esm_dim), dim=-1, eps=1e-6).view(self.channels, self.esm_dim, 1)
        h_anc = F.conv1d(e.transpose(1, 2), w_eff).transpose(1, 2) * m                   # [B, L, C]
        h = h_anc
        for ln, conv, d in zip(self.lns, self.convs, self.dilations):
            x = (ln(h) * m).transpose(1, 2)
            w_c = conv.weight * (self.conv_cap / conv.weight.norm().clamp(min=self.conv_cap))   # Frobenius cap
            z = F.gelu(F.conv1d(x, w_c, conv.bias, padding=conv.padding[0], dilation=d))
            z = F.dropout(z, p=self.conv_drop, training=self.training).transpose(1, 2) * m
            h = (h + z) * m
        h_out = self.ln_out(h_anc + self.alpha * (h - h_anc)) * m
        with torch.no_grad():
            a, o = h_anc.detach(), h_out.detach()
            cos = (a * o).sum(-1) / (a.norm(dim=-1) * o.norm(dim=-1)).clamp(min=1e-12)
            self.last_anchor_cos = (cos * m.squeeze(-1)).sum(1) / m.sum((1, 2)).clamp(min=1.0)          # [B]
        return h_out, mask


# ----------------------------------------------------------------------------- untied soft-ball pocket BAN (266,321 params)
class EquiPocketBANv4(nn.Module):
    """Untied bias-free W_q/W_k/W_u/W_v, shared pocket measure pi, beta-scaled Langmuir sink, first-order readout."""
    BETA_LO, BETA_SPAN, MU_MAX = 2.0, 20.0, 0.48

    def __init__(self, d_atom=128, d_prot=128, heads=8, d_head=64, site_tau=3.0, out_drop=0.15):
        super().__init__()
        self.heads, self.d_head, self.site_tau = heads, d_head, site_tau
        self.W_q, self.W_u = (nn.Linear(d_atom, heads * d_head, bias=False) for _ in range(2))
        self.W_k, self.W_v = (nn.Linear(d_prot, heads * d_head, bias=False) for _ in range(2))
        for lin in (self.W_q, self.W_k, self.W_u, self.W_v):
            nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(d_atom))
        self.site_fc1 = nn.Linear(d_prot, 32)
        self.site_fc2 = nn.Linear(32, 1)
        nn.init.normal_(self.site_fc2.weight, 0.0, 0.02)
        nn.init.zeros_(self.site_fc2.bias)
        beta0, mu0 = torch.linspace(8.0, 15.0, heads), torch.linspace(0.05, 0.09, heads)
        self.raw_beta = nn.Parameter(_inv_sigmoid_k((beta0 - self.BETA_LO) / self.BETA_SPAN, 4.0))
        self.raw_mu = nn.Parameter(_inv_sigmoid_k(mu0 / self.MU_MAX, 8.0))
        self.out_drop = nn.Dropout(out_drop)
        self.last_gamma = self.last_gamma_bar = self.last_f_norm = self.last_pi_eff_frac = self.last_post_eff_frac = None

    @property
    def beta(self):
        return self.BETA_LO + self.BETA_SPAN * torch.sigmoid(4.0 * self.raw_beta)

    @property
    def mu(self):
        return self.MU_MAX * torch.sigmoid(8.0 * self.raw_mu)

    def project(self, h_d, h_p, pmask):
        """-> q_tilde, u_tilde [B, H, N, 64]; k_tilde, v_check [B, H, L, 64]; log_pi [B, L]."""
        B, N, _ = h_d.shape
        L, H, dh = h_p.size(1), self.heads, self.d_head
        s_site = self.site_fc2(F.silu(self.site_fc1(h_p))).squeeze(-1)
        site_logits = (self.site_tau * torch.tanh(s_site)).masked_fill(~pmask, float('-inf'))
        log_pi = F.log_softmax(site_logits, dim=-1)
        c = float(dh)
        q_tilde = soft_ball(self.W_q(h_d).view(B, N, H, dh).transpose(1, 2), c)
        u_tilde = soft_ball(self.W_u(h_d).view(B, N, H, dh).transpose(1, 2), c)
        k_tilde = soft_ball(self.W_k(h_p).view(B, L, H, dh).transpose(1, 2), c)
        v_tilde = soft_ball(self.W_v(h_p).view(B, L, H, dh).transpose(1, 2), c)
        pm = pmask[:, None, :, None].to(v_tilde.dtype)
        L_b = pm.sum(dim=2, keepdim=True).clamp(min=1.0)
        v_mean = (v_tilde * pm).sum(dim=2, keepdim=True) / L_b
        v_check = (v_tilde - v_mean) * pm
        v_check = (v_check - (v_check * pm).sum(dim=2, keepdim=True) / L_b) * pm        # 2nd pass: fp32 residual -> ~1e-7
        return q_tilde, k_tilde, u_tilde, v_check, log_pi

    def interact(self, q_tilde, k_tilde, u_tilde, v_check, log_pi, dmask, pmask, return_attn=False, store=None):
        """-> (f [B, 512], gamma_bar [B], gamma_h [B, H], p [B, H, N, L] | None)."""
        B, H, N, dh = u_tilde.shape
        beta = self.beta.view(1, H, 1, 1)
        e_pair = torch.matmul(q_tilde, k_tilde.transpose(-1, -2))                        # [B, H, N, L]
        a = log_pi[:, None, None, :] + beta * e_pair
        a = a.masked_fill(~pmask[:, None, None, :], float('-inf'))                       # post-sum mask
        log_z = (self.beta * self.mu).view(1, H, 1, 1).expand(B, H, N, 1)                # beta-scaled Langmuir sink
        p = torch.exp(a - torch.logsumexp(torch.cat([a, log_z], dim=-1), dim=-1, keepdim=True))
        p = p * pmask[:, None, None, :].to(p.dtype)
        dm = dmask[:, None, :].to(p.dtype)
        theta = p.sum(dim=-1) * dm                                                       # [B, H, N]
        ctx = torch.matmul(p, v_check)                                                   # [B, H, N, 64]
        z_atom = math.sqrt(dh) * u_tilde * ctx
        num = (z_atom * dm.unsqueeze(-1)).sum(dim=2)                                     # [B, H, 64]
        den = 4.0 + theta.sum(dim=-1, keepdim=True)
        f = self.out_drop((num / den).reshape(B, H * dh))
        n_atoms = dmask.sum(dim=-1).clamp(min=1).to(p.dtype)
        gamma_h = theta.sum(dim=-1) / n_atoms[:, None]                                   # [B, H]
        gamma_bar = gamma_h.mean(dim=-1)
        if (not self.training) if store is None else store:
            with torch.no_grad():
                L_b = pmask.sum(-1).clamp(min=1).to(p.dtype)
                pi = log_pi.exp()
                ent_pi = -torch.where(pmask, pi * log_pi, torch.zeros_like(pi)).sum(-1)
                self.last_pi_eff_frac = ent_pi.exp() / L_b
                pb = (p * dm.unsqueeze(-1)).sum(dim=(1, 2))                              # [B, L]
                pb = pb / (pb.sum(-1, keepdim=True) + 1e-12)
                ent_post = -(pb * torch.log(pb.clamp(min=1e-12))).sum(-1)
                self.last_post_eff_frac = ent_post.exp() / L_b
                self.last_gamma, self.last_gamma_bar = gamma_h.detach(), gamma_bar.detach()
                self.last_f_norm = f.detach().norm(dim=-1)
        return f, gamma_bar, gamma_h, (p if return_attn else None)


# ----------------------------------------------------------------------------- head (163,971 params)
class EquiCalibratedHeadv4(nn.Module):
    """f -> Frobenius-capped bias-free MLP -> open ball u = z / sqrt(r0^2 + |z|^2) -> c = <u, w_hat> ->
    logit = b0 + w_gam (gamma_bar - 0.36) + s c."""
    GAMMA_REF = 0.36

    def __init__(self, in_dim=512, hidden=256, out_dim=128, drop=0.20, s_max=7.5, s_init=5.5, r0=0.60, wgam_lo=2.0,
                 wgam_hi=4.0, wgam_init=2.5, b_prior=0.0, b_range=0.85):
        super().__init__()
        self.s_max, self.r0, self.b_range, self.b_prior = s_max, r0, b_range, float(b_prior)    # plain floats (no buffers)
        self.wgam_lo, self.wgam_hi = wgam_lo, wgam_hi
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, out_dim, bias=False)
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc2.weight, mode='fan_in', nonlinearity='linear')
        self.c1, self.c2 = 1.5 * math.sqrt(2.0 * hidden), 1.5 * math.sqrt(float(out_dim))       # 33.94, 16.97
        self.drop = nn.Dropout(drop)
        self.w = nn.Parameter(torch.empty(out_dim).normal_())
        self.raw_s = nn.Parameter(torch.full((1,), 0.5 * math.log(s_init / (s_max - s_init))))
        self.raw_w_gam = nn.Parameter(torch.full((1,), 0.5 * math.log(((wgam_init - wgam_lo) / (wgam_hi - wgam_lo)) /
                                                                       (1.0 - (wgam_init - wgam_lo) / (wgam_hi - wgam_lo)))))
        self.raw_b0 = nn.Parameter(torch.zeros(1))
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
        return self.wgam_lo + (self.wgam_hi - self.wgam_lo) * torch.sigmoid(2.0 * self.raw_w_gam)

    def forward(self, f, gamma_bar):
        w1, w2 = self.fc1.weight, self.fc2.weight
        w1_eff = w1 * (self.c1 / w1.norm().clamp(min=self.c1))
        w2_eff = w2 * (self.c2 / w2.norm().clamp(min=self.c2))
        z = F.linear(self.drop(F.silu(F.linear(f, w1_eff))), w2_eff)                    # [B, 128]
        u = z / torch.sqrt(self.r0 ** 2 + (z * z).sum(dim=-1, keepdim=True))
        c = torch.matmul(u, F.normalize(self.w, dim=0, eps=1e-6))
        logit = self.b0 + self.w_gam * (gamma_bar - self.GAMMA_REF) + self.s * c
        if not self.training:
            self.last_z_norm = z.detach().norm(dim=-1)
        return logit.unsqueeze(-1), u, c, z


# ----------------------------------------------------------------------------- model
class EquiBANv4(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        d, dec, e = cfg["DRUG"], cfg["DECODER"], cfg["EQUIBAN"]
        if e["DRUG_ARCH"] != "equi_gnn":
            raise ValueError(f"EquiBAN_v4 supports EQUIBAN.DRUG_ARCH 'equi_gnn' only, got {e['DRUG_ARCH']!r}")
        self.drug = EquiDrugGNNv4()
        self.protein = EquiProteinESMv4(e["ESM_DIM"], 128, e["TOKEN_DROP"], 0.15, e["CONV_CAP"], e["ALPHA_INIT"])
        self.ban = EquiPocketBANv4(d["HIDDEN_LAYERS"][-1], 128, site_tau=e["SITE_TAU"], out_drop=e["OUT_DROP"])
        self.head = EquiCalibratedHeadv4(self.ban.heads * self.ban.d_head, 256, dec["OUT_DIM"], e["DEC_DROP"], e["S_MAX"],
                                         e["S_INIT"], e["R0"], e["WGAM_LO"], e["WGAM_HI"], e["WGAM_INIT"])

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        q, k, u, vc, log_pi = self.ban.project(v_d, v_p, pmask)
        f, gamma_bar, _, _ = self.ban.interact(q, k, u, vc, log_pi, bg_d.mask, pmask)
        score = self.head(f, gamma_bar)[0]                                              # [B, 1]
        return v_d, v_p, f, score


# ----------------------------------------------------------------------------- training
def build_optimizer_v4(model, lr, wd):
    """Exactly 2 AdamW groups at uniform LR: G1 weight matrices (wd), G2 everything else incl. w_anc (wd = 0)."""
    g1, g2 = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g1 if p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS_V4) else g2).append(p)
    return torch.optim.AdamW([{"params": g1, "lr": lr, "weight_decay": wd},
                              {"params": g2, "lr": lr, "weight_decay": 0.0}], lr=lr)


class EquiBANv4Trainer(EquiBANv3Trainer):
    """v3 trainer machinery (purity weights, same-entity contrast, 3/4/5-tuple-safe test) with prior-preserving label smoothing,
    the fixed L_null^(4), and v4 diagnostics.  Per-epoch probe + test-time modality-permutation probe."""

    def __init__(self, train_model, ema_model, optim, device, train_dl, val_dl, test_dl, train_pos_keys, purity=None,
                 train_pos_rate=0.5, experiment=None, **cfg):
        super().__init__(train_model, ema_model, optim, device, train_dl, val_dl, test_dl, train_pos_keys, purity,
                         experiment=experiment, **cfg)
        self.train_pos_rate = float(train_pos_rate)
        self.history = {k: [] for k in ("val_auroc", "val_auprc", "val_loss", "val_ece", "val_brier", "val_rms_logit",
                                        "beta_mean", "mu_mean", "alpha_mean", "g_loc_mean", "w_gam", "s", "gamma_pos",
                                        "gamma_neg", "L_eff_frac", "pi_eff_frac", "z_rms", "anchor_cos", "esm_drift_cos")}

    def _null_loss_v4(self, m, q, k, u, vc, log_pi, dmask, pmask, pid, did):
        B = pid.size(0)
        pi = random_derangement(B, self.device)
        m_cf = (did != did[pi]) & (pid != pid[pi]) & (~torch.isin(did * PAIR_KEY_BASE + pid[pi], self.train_pos_keys))
        if int(m_cf.sum()) < 1:
            return None
        f_cf, gamma_cf, _, _ = m.ban.interact(q, k[pi], u, vc[pi], log_pi[pi], dmask, pmask[pi])
        _, u_cf, c_cf, _ = m.head(f_cf, gamma_cf)
        u_c, c_c, g_c = u_cf[m_cf], c_cf[m_cf], gamma_cf[m_cf]
        l_u = u_c.pow(2).sum(dim=-1).mean()                                             # = ||mean||^2 + sum Var
        l_hinge = F.relu(c_c).pow(2).mean()
        l_gam = 2.0 * F.relu(g_c - 0.22).pow(2).mean()
        return l_u + l_hinge + l_gam

    def train_epoch(self):
        m = self.train_model
        m.train()
        eps = float(self.e["LABEL_SMOOTH"])
        ramp = min(1.0, self.current_epoch / 3.0)
        tot = tot_bce = tot_con = tot_null = 0.0
        for batch in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            bg, vp, y = batch[0].to(self.device), batch[1].to(self.device), batch[2].float().to(self.device)
            pid, did = vp[:, 0], bg.did
            self.optim.zero_grad(set_to_none=True)
            v_d = m.drug(bg)
            v_p, pmask = m.protein(vp)
            q, k, u, vc, log_pi = m.ban.project(v_d, v_p, pmask)
            f, gamma_bar, _, _ = m.ban.interact(q, k, u, vc, log_pi, bg.mask, pmask)
            ell = m.head(f, gamma_bar)[0].squeeze(-1)
            w_b = self._weights(pid, did, y)
            y_t = (1.0 - eps) * y + eps * self.train_pos_rate                           # prior-preserving smoothing
            loss_bce = (w_b * F.binary_cross_entropy_with_logits(ell, y_t, reduction='none')).mean()
            loss, l_con, l_null = loss_bce, None, None
            if self.lambda_contra > 0:
                l_con = self._contrast_loss(ell, pid, did, y)
                loss = loss + ramp * self.lambda_contra * l_con
            if self.lambda_null > 0 and vp.size(0) >= 2:
                l_null = self._null_loss_v4(m, q, k, u, vc, log_pi, bg.mask, pmask, pid, did)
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
        keys = ("y", "logit", "gamma_bar", "f_norm", "z_norm", "pi_eff", "post_eff", "anchor_cos", "n_atoms", "prot_len")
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
                             ("z_norm", model.head.last_z_norm), ("pi_eff", model.ban.last_pi_eff_frac),
                             ("post_eff", model.ban.last_post_eff_frac), ("anchor_cos", model.protein.last_anchor_cos)):
                out[key].append(val.cpu())
        res = {k: np.concatenate([t.numpy() for t in v]) for k, v in out.items()}
        res["eff_frac"] = res["post_eff"]                                               # key used by the v3 diagnostics npz
        res["loss"] = float(np.mean(losses))
        res["prob"] = 1.0 / (1.0 + np.exp(-res["logit"].astype(np.float64)))
        return res

    @torch.no_grad()
    def _probe(self, model, loader=None, res=None):
        """Epoch diagnostics: beta/mu/alpha/g_loc means, w_gam, s, gamma_pos/neg, L_eff_frac (bound posterior pocket),
        pi_eff_frac (prior site measure), z_rms, anchor_cos, esm_drift_cos."""
        res = res if res is not None else self._predict(model, loader)
        g, pos = res["gamma_bar"], res["y"] > 0.5
        mean = lambda a, mk: float(a[mk].mean()) if mk.any() else None
        return {"beta_mean": float(model.ban.beta.mean()), "mu_mean": float(model.ban.mu.mean()),
                "alpha_mean": float(model.protein.alpha.mean()), "g_loc_mean": float(model.drug.g_loc.mean()),
                "w_gam": float(model.head.w_gam), "s": float(model.head.s), "gamma_pos": mean(g, pos),
                "gamma_neg": mean(g, ~pos), "L_eff_frac": float(res["post_eff"].mean()),
                "pi_eff_frac": float(res["pi_eff"].mean()), "z_rms": float(np.sqrt(np.mean(res["z_norm"] ** 2))),
                "anchor_cos": float(res["anchor_cos"].mean()), "esm_drift_cos": float(model.protein.esm_drift_cos())}

    @torch.no_grad()
    def _perm_probe(self, model, loader, seeds=(0, 1, 2)):
        """Test-time modality-permutation probe: AUROC with drug / protein shuffled in-batch (3 seeds)."""
        model.eval()
        ys, obs, d_shuf, p_shuf = [], [], [[] for _ in seeds], [[] for _ in seeds]
        cf_u, cf_g = [], []
        gens = [torch.Generator(device=self.device).manual_seed(1000 + s) for s in seeds]
        for batch in loader:
            bg, vp, labels = batch[0].to(self.device), batch[1].to(self.device), batch[2].float()
            B = vp.size(0)
            if B < 2:
                continue
            v_d = model.drug(bg)
            v_p, pmask = model.protein(vp)
            q, k, u, vc, log_pi = model.ban.project(v_d, v_p, pmask)
            f, gb, _, _ = model.ban.interact(q, k, u, vc, log_pi, bg.mask, pmask, store=False)
            ys.append(labels), obs.append(model.head(f, gb)[0].squeeze(1).cpu())
            pid = vp[:, 0]
            for i, g in enumerate(gens):
                pi = random_derangement(B, self.device, g)
                f_d, g_d, _, _ = model.ban.interact(q[pi], k, u[pi], vc, log_pi, bg.mask[pi], pmask, store=False)   # (d_pi(i), p_i)
                d_shuf[i].append(model.head(f_d, g_d)[0].squeeze(1).cpu())
                f_p, g_p, _, _ = model.ban.interact(q, k[pi], u, vc[pi], log_pi[pi], bg.mask, pmask[pi], store=False)  # (d_i, p_pi(i))
                lg, u_cf, _, _ = model.head(f_p, g_p)
                p_shuf[i].append(lg.squeeze(1).cpu())
                ok = (bg.did != bg.did[pi]) & (pid != pid[pi])
                cf_u.append(u_cf[ok].norm(dim=-1).cpu())
                cf_g.append(g_p[ok].cpu())
        y = torch.cat(ys).numpy()
        auc = lambda s: float(roc_auc_score(y, torch.cat(s).numpy()))
        a_obs = auc(obs)
        a_d, a_p = float(np.mean([auc(s) for s in d_shuf])), float(np.mean([auc(s) for s in p_shuf]))
        return {"probe_obs_auroc": a_obs, "drug_shuf_auroc": a_d, "prot_shuf_auroc": a_p,
                "pure_int_gain": a_obs - max(a_d, a_p), "cf_u_norm_mean": float(torch.cat(cf_u).mean()),
                "cf_gamma_mean": float(torch.cat(cf_g).mean())}

    def _final_metrics(self, model, prefix):
        res, metrics = EquiBANTrainer._final_metrics(self, model, prefix)
        metrics.update({f"{prefix}_{k}": v for k, v in self._perm_probe(model, self.test_dataloader).items()})
        metrics.update({f"{prefix}_{k}": v for k, v in self._probe(model, res=res).items()})
        return res, metrics
