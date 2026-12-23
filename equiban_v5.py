"""EquiBAN v5 (Round 5, final): Frobenius-capped everywhere, pre-normalised 0-hop / ESM anchors, per-head site measure with
sequence-centred soft-ball keys/values, r0=0.60 additive free-energy head, floor-0.40 purity weights, gradient-matched finite-margin
contrast and a detached one-sided null grounding.  Implements the 6 mandatory lock-ins of Fresh Critic #9.

Zero BatchNorm, zero buffers, uniform 1x LR, exactly two AdamW groups.
Parameter budget: drug 309,928 + protein 309,696 + attention 266,616 + head 163,971 = 1,050,211.

Tensor shapes: drug h_d [B, N, 128]; protein h_p [B, L, 128]; q_tilde/u_tilde [B, H=8, N, 64]; k_check/v_check [B, 8, L, 64];
log_pi [B, H, L]; pooled f [B, 512]; gamma_bar [B]; logits [B, 1].
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from equiban import FrozenTableRef  # noqa: F401 (re-export; used by the v4 protein base class)
from equiban_v2 import (PAIR_KEY_BASE, EquiBlockV2, EquiDrugGNNv2, build_train_pos_keys, random_derangement)  # noqa: F401
from equiban_v3 import ContrastPairedSampler, _purity_terms, ln_no_aff  # noqa: F401 (re-export)
from equiban_v4 import (EquiBANv4, EquiBANv4Trainer, EquiCalibratedHeadv4, EquiProteinESMv4, _inv_sigmoid_k,  # noqa: F401
                        soft_ball)

NO_DECAY_KEYS_V5 = ("dist_bias", "g_bond", "bond_bias", "w_anc", "site_fc")


# ----------------------------------------------------------------------------- zero-parameter helpers
def frob_cap(w, cap):
    """Forward Frobenius cap: ||w_eff||_F = min(||w||_F, cap).  0 params, 0 buffers."""
    return w * (cap / w.norm().clamp(min=cap))


def capped_linear(lin, x, cap):
    return F.linear(x, frob_cap(lin.weight, cap), lin.bias)


def _lin_cap(lin):
    """1.25 x the default-init Frobenius norm sqrt(d_out / 3)  (8.1650 for d_out = 128, 12.2474 for d_out = 288)."""
    return 1.25 * math.sqrt(lin.out_features / 3.0)


# ----------------------------------------------------------------------------- drug encoder (309,928 params)
class EquiDrugGNNv5(EquiDrugGNNv2):
    """v2 encoder (309,800) with every linear Frobenius-capped + 128-d pre-normalised 0-hop pharmacophore anchor:
    h_out = LN(LN0(h0) + alpha_d * drop(LN0((h - h0) m))),  alpha_d = 0.75 sigmoid(2 raw_g_loc),  alpha_d(0) = 0.45."""
    ALPHA_D_MAX = 0.75

    def __init__(self, *a, alpha_d_init=0.45, **kw):
        super().__init__(*a, **kw)
        dim = self.ln_in.normalized_shape[0]
        self.drop = kw.get("drop", 0.15)
        self.raw_g_loc = nn.Parameter(torch.full((dim,), 0.5 * math.log(alpha_d_init / (self.ALPHA_D_MAX - alpha_d_init))))

    @property
    def alpha_d(self):
        return self.ALPHA_D_MAX * torch.sigmoid(2.0 * self.raw_g_loc)

    @property
    def g_loc(self):
        return self.alpha_d

    @staticmethod
    def _block(blk, h, a_hat, bonds, sp, mask):
        """EquiBlockV2.forward re-implemented on blk's own sub-modules with Frobenius-capped linears (same maths otherwise)."""
        B, N, _ = h.shape
        x = blk.ln1(h)
        msg = torch.einsum('rc,brnc->bnc', blk.g_bond,
                           torch.einsum('brnm,bmc->brnc', a_hat, capped_linear(blk.W_bond, x, _lin_cap(blk.W_bond))))
        q, k, v = capped_linear(blk.qkv, x, _lin_cap(blk.qkv)).view(B, N, 3, blk.heads, blk.dh).permute(2, 0, 3, 1, 4)
        bias = blk.dist_bias(sp.long()).permute(0, 3, 1, 2) + torch.einsum('brij,rh->bhij', bonds, blk.bond_bias)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(blk.dh) + bias
        att = blk.attn_drop(att.masked_fill(~mask[:, None, None, :], float('-inf')).softmax(-1))
        out = blk.res_drop(capped_linear(blk.proj, (att @ v).transpose(1, 2).reshape(B, N, blk.heads * blk.dh),
                                         _lin_cap(blk.proj)))
        h = h + blk.msg_drop(msg) + out
        y = blk.ln2(h)
        y = capped_linear(blk.ffn[0], y, _lin_cap(blk.ffn[0]))
        y = blk.ffn[2](blk.ffn[1](y))                                                   # GELU -> Dropout
        y = blk.ffn[4](capped_linear(blk.ffn[3], y, _lin_cap(blk.ffn[3])))              # Linear -> Dropout
        return h + y

    def forward(self, b):
        bonds = b.tadj.to(b.x.dtype)
        deg = (b.tadj.sum(1) > 0).sum(-1).to(b.x.dtype)
        dinv = (deg + 1.0).rsqrt()
        a_hat = bonds * dinv[:, None, :, None] * dinv[:, None, None, :]
        m_d = b.mask.unsqueeze(-1).to(b.x.dtype)
        h0 = self.ln_in(capped_linear(self.inp, b.x, _lin_cap(self.inp))) * m_d
        h = h0
        for blk in self.blocks:
            h = self._block(blk, h, a_hat, bonds, b.sp, b.mask)
        delta_d = ln_no_aff((h - h0) * m_d)
        return self.ln_out(ln_no_aff(h0) + self.alpha_d * F.dropout(delta_d, p=self.drop, training=self.training)) * m_d


# ----------------------------------------------------------------------------- protein encoder (309,696 params)
class EquiProteinESMv5(EquiProteinESMv4):
    """v4 protein encoder (frozen ESM table ref, whole-residue token drop, row-normalised w_anc, 3 capped Pre-LN dilated convs)
    with a scale-balanced pre-normalised residual:  h_out = LN(LN0(h_anc) + alpha * LN0((h - h_anc) m)),
    alpha = alpha_max sigmoid(2 raw_alpha) in (0, alpha_max), alpha(0) = 0.35."""

    def __init__(self, esm_dim=480, channels=128, token_drop=0.10, conv_drop=0.15, conv_cap=16.80, alpha_init=0.35,
                 alpha_max=0.55, kernel=5, dilations=(1, 2, 4)):
        super().__init__(esm_dim, channels, token_drop, conv_drop, conv_cap, 0.5, kernel, dilations)
        self.alpha_max = alpha_max
        self.raw_alpha = nn.Parameter(torch.full((channels,), 0.5 * math.log(alpha_init / (alpha_max - alpha_init))))

    @property
    def alpha(self):
        return self.alpha_max * torch.sigmoid(2.0 * self.raw_alpha)

    def forward(self, v):
        pid, tok = v[:, 0], v[:, 1:]
        L = min(tok.size(1), self.table.size(1))
        lens = (tok != 0).sum(1).clamp(max=L)
        mask = torch.arange(L, device=v.device)[None] < lens[:, None]
        m = mask.unsqueeze(-1).to(torch.float32)
        e = self.ln_in(self.table[pid, :L].float()) * m
        if self.training and self.token_drop > 0.0:                                     # whole-residue inverted dropout [B, L, 1]
            keep = (torch.rand(e.shape[:2], device=e.device) >= self.token_drop).to(e.dtype).unsqueeze(-1) / (1.0 - self.token_drop)
            e = e * keep
        w_eff = F.normalize(self.w_anc.weight.view(self.channels, self.esm_dim), dim=-1, eps=1e-6).view(self.channels, self.esm_dim, 1)
        h_anc = F.conv1d(e.transpose(1, 2), w_eff).transpose(1, 2) * m                   # [B, L, C]
        h = h_anc
        for ln, conv, d in zip(self.lns, self.convs, self.dilations):
            x = (ln(h) * m).transpose(1, 2)
            z = F.gelu(F.conv1d(x, frob_cap(conv.weight, self.conv_cap), conv.bias, padding=conv.padding[0], dilation=d))
            z = F.dropout(z, p=self.conv_drop, training=self.training).transpose(1, 2) * m
            h = (h + z) * m
        a_n = ln_no_aff(h_anc)
        d_n = ln_no_aff((h - h_anc) * m)
        h_mix = a_n + self.alpha * d_n
        h_out = self.ln_out(h_mix) * m
        with torch.no_grad():
            a, o = a_n.detach(), h_mix.detach()
            cos = (a * o).sum(-1) / (a.norm(dim=-1) * o.norm(dim=-1)).clamp(min=1e-12)
            self.last_anchor_cos = (cos * m.squeeze(-1)).sum(1) / m.sum((1, 2)).clamp(min=1.0)          # [B]
        return h_out, mask


# ----------------------------------------------------------------------------- pocket BAN (266,616 params)
def _seq_center2(x, pmask):
    """Explicit fp32 2-pass masked sequence-centring over L (dim 2): residual mean -> ~1e-7."""
    xf = x.float()
    pm = pmask[:, None, :, None].float()
    Lb = pm.sum(dim=2, keepdim=True).clamp(min=1.0)
    xf = (xf - (xf * pm).sum(dim=2, keepdim=True) / Lb) * pm
    xf = (xf - (xf * pm).sum(dim=2, keepdim=True) / Lb) * pm
    return xf.to(x.dtype)


class EquiPocketBANv5(nn.Module):
    """Untied bias-free capped W_q/W_k/W_u/W_v, per-head active pocket measure pi_h(j) over uncentred h_p, soft-ball (c = 8)
    q/u/k/v, sequence-centred k/v, beta-scaled Langmuir sink, first-order readout."""
    BETA_LO, BETA_SPAN, MU_MAX, BALL_C = 2.0, 20.0, 0.60, 8.0

    def __init__(self, d_atom=128, d_prot=128, heads=8, d_head=64, site_tau=2.5, out_drop=0.15):
        super().__init__()
        self.heads, self.d_head, self.site_tau = heads, d_head, site_tau
        self.c_ban = 1.25 * math.sqrt(float(heads * d_head))                            # 28.28427125
        self.W_q, self.W_u = (nn.Linear(d_atom, heads * d_head, bias=False) for _ in range(2))
        self.W_k, self.W_v = (nn.Linear(d_prot, heads * d_head, bias=False) for _ in range(2))
        for lin in (self.W_q, self.W_k, self.W_u, self.W_v):
            nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(d_atom))
        self.site_fc1 = nn.Linear(d_prot, 32)
        self.site_ln = nn.LayerNorm(32)
        self.site_fc2 = nn.Linear(32, heads)
        nn.init.normal_(self.site_fc2.weight, 0.0, 0.25 / math.sqrt(32))
        nn.init.zeros_(self.site_fc2.bias)
        beta0, mu0 = torch.linspace(7.0, 13.0, heads), torch.linspace(0.08, 0.14, heads)          # beta(0), mu(0)
        self.raw_beta = nn.Parameter(_inv_sigmoid_k((beta0 - self.BETA_LO) / self.BETA_SPAN, 4.0))
        self.raw_mu = nn.Parameter(_inv_sigmoid_k(mu0 / self.MU_MAX, 6.0))
        self.out_drop = nn.Dropout(out_drop)
        self.last_gamma = self.last_gamma_bar = self.last_f_norm = self.last_pi_eff_frac = self.last_eff_frac = None

    @property
    def last_post_eff_frac(self):                                                       # name used by the v4 trainer
        return self.last_eff_frac

    @property
    def beta(self):
        return self.BETA_LO + self.BETA_SPAN * torch.sigmoid(4.0 * self.raw_beta)

    @property
    def mu(self):
        return self.MU_MAX * torch.sigmoid(6.0 * self.raw_mu)

    def project(self, h_d, h_p, pmask):
        """-> q_tilde, u_tilde [B, H, N, 64]; k_check, v_check [B, H, L, 64]; log_pi [B, H, L]."""
        B, N, _ = h_d.shape
        L, H, dh = h_p.size(1), self.heads, self.d_head
        s_site = self.site_fc2(F.silu(self.site_ln(self.site_fc1(h_p)))).transpose(1, 2)           # [B, H, L]
        site_logits = (self.site_tau * torch.tanh(s_site)).masked_fill(~pmask[:, None, :], float('-inf'))
        log_pi = F.log_softmax(site_logits, dim=-1)
        c = self.BALL_C
        lin = lambda W, x, T: F.linear(x, frob_cap(W.weight, self.c_ban)).view(B, T, H, dh).transpose(1, 2)
        q_tilde = soft_ball(lin(self.W_q, h_d, N), c)                                   # soft_ball channel-centres first
        u_tilde = soft_ball(lin(self.W_u, h_d, N), c)
        k_tilde = soft_ball(lin(self.W_k, h_p, L), c)
        v_tilde = soft_ball(lin(self.W_v, h_p, L), c)
        return q_tilde, _seq_center2(k_tilde, pmask), u_tilde, _seq_center2(v_tilde, pmask), log_pi

    def interact(self, q_tilde, k_check, u_tilde, v_check, log_pi, dmask, pmask, return_attn=False, store=None):
        """-> (f [B, 512], gamma_bar [B], gamma_h [B, H], p [B, H, N, L] | None)."""
        B, H, N, dh = u_tilde.shape
        beta = self.beta
        e_pair = torch.matmul(q_tilde, k_check.transpose(-1, -2))                        # [B, H, N, L]
        a = (log_pi[:, :, None, :] + beta.view(1, H, 1, 1) * e_pair).masked_fill(~pmask[:, None, None, :], float('-inf'))
        log_z = (beta * self.mu).view(1, H, 1, 1).expand(B, H, N, 1)                    # beta-scaled Langmuir sink
        p = torch.exp(a - torch.logsumexp(torch.cat([a, log_z], dim=-1), dim=-1, keepdim=True)) * pmask[:, None, None, :].to(a.dtype)
        dm = dmask[:, None, :].to(p.dtype)
        theta = p.sum(dim=-1) * dm                                                       # [B, H, N]
        ctx = torch.matmul(p, v_check)
        z_atom = math.sqrt(dh) * u_tilde * ctx                                           # sqrt(64) = 8
        f = self.out_drop(((z_atom * dm.unsqueeze(-1)).sum(dim=2) / (4.0 + theta.sum(dim=-1, keepdim=True))).reshape(B, H * dh))
        n_atoms = dmask.sum(dim=-1).clamp(min=1).to(p.dtype)
        gamma_h = theta.sum(dim=-1) / n_atoms[:, None]                                   # [B, H]
        gamma_bar = gamma_h.mean(dim=-1)
        if (not self.training) if store is None else store:
            with torch.no_grad():
                L_b = pmask.sum(-1).clamp(min=1).to(p.dtype)                             # [B]
                pi_p = log_pi.exp()                                                      # [B, H, L]
                ent_pi = -torch.where(pmask[:, None, :], pi_p * log_pi, torch.zeros_like(pi_p)).sum(-1)    # [B, H]
                self.last_pi_eff_frac = (ent_pi.exp() / L_b[:, None]).mean(dim=-1)       # [B]
                p_bar = (p * dm.unsqueeze(-1)).sum(dim=(1, 2))                           # [B, L]
                p_bar = p_bar / p_bar.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                ent_post = -torch.where(pmask & (p_bar > 1e-12), p_bar * p_bar.clamp(min=1e-12).log(),
                                        torch.zeros_like(p_bar)).sum(-1)
                self.last_eff_frac = ent_post.exp() / L_b
                self.last_gamma, self.last_gamma_bar = gamma_h.detach(), gamma_bar.detach()
                self.last_f_norm = f.detach().norm(dim=-1)
        return f, gamma_bar, gamma_h, (p if return_attn else None)


# ----------------------------------------------------------------------------- head (163,971 params)
class EquiCalibratedHeadv5(EquiCalibratedHeadv4):
    """v4 head with GAMMA_REF = 0.33:  logit = b0 + w_gam (gamma_bar - gamma_ref) + s <u, w_hat>."""

    def __init__(self, *a, gamma_ref=0.33, **kw):
        super().__init__(*a, **kw)
        self.gamma_ref = float(gamma_ref)                                               # plain float (no buffer)

    def forward(self, f, gamma_bar):
        z = F.linear(self.drop(F.silu(F.linear(f, frob_cap(self.fc1.weight, self.c1)))), frob_cap(self.fc2.weight, self.c2))
        u = z / torch.sqrt(self.r0 ** 2 + (z * z).sum(dim=-1, keepdim=True))
        c = torch.matmul(u, F.normalize(self.w, dim=0, eps=1e-6))
        logit = self.b0 + self.w_gam * (gamma_bar - self.gamma_ref) + self.s * c
        if not self.training:
            self.last_z_norm = z.detach().norm(dim=-1)
        return logit.unsqueeze(-1), u, c, z


# ----------------------------------------------------------------------------- model
class EquiBANv5(EquiBANv4):
    def __init__(self, **cfg):
        nn.Module.__init__(self)
        d, dec, e = cfg["DRUG"], cfg["DECODER"], cfg["EQUIBAN"]
        if e["DRUG_ARCH"] != "equi_gnn":
            raise ValueError(f"EquiBAN_v5 supports EQUIBAN.DRUG_ARCH 'equi_gnn' only, got {e['DRUG_ARCH']!r}")
        self.drug = EquiDrugGNNv5()
        self.protein = EquiProteinESMv5(e["ESM_DIM"], 128, e["TOKEN_DROP"], 0.15, e["CONV_CAP"], e["ALPHA_INIT"], e["ALPHA_MAX"])
        self.ban = EquiPocketBANv5(d["HIDDEN_LAYERS"][-1], 128, site_tau=e["SITE_TAU"], out_drop=e["OUT_DROP"])
        self.head = EquiCalibratedHeadv5(self.ban.heads * self.ban.d_head, 256, dec["OUT_DIM"], e["DEC_DROP"], e["S_MAX"],
                                         e["S_INIT"], e["R0"], e["WGAM_LO"], e["WGAM_HI"], e["WGAM_INIT"],
                                         gamma_ref=e["GAMMA_REF"])
    # forward is inherited (identical call pattern to v4)


# ----------------------------------------------------------------------------- purity weights (floor-aware)
def build_purity_tables_v5(df_tr, smiles_map, pid_map, device, floor=0.40):
    """GPU tables (u_P[pid], u_D[did], norm1, norm0) so that w = (floor + (1-floor) sqrt(uP uD)) * norm[y];
    class normalisers use the same floor => E[w | y=1] = E[w | y=0] = 1 exactly on the training set."""
    u_p, u_d, _, _, _ = _purity_terms(df_tr)
    y = df_tr['Y'].values > 0.5
    wt = floor + (1.0 - floor) * np.sqrt(u_p.reindex(df_tr['Protein'].values).values * u_d.reindex(df_tr['SMILES'].values).values)
    n1 = 1.0 / wt[y].mean() if y.any() else 1.0
    n0 = 1.0 / wt[~y].mean() if (~y).any() else 1.0
    tp, td = torch.ones(len(pid_map)), torch.ones(len(smiles_map))
    for s, v in u_p.items():
        tp[pid_map[s]] = float(v)
    for s, v in u_d.items():
        td[smiles_map[s]] = float(v)
    return tp.to(device), td.to(device), float(n1), float(n0)


# ----------------------------------------------------------------------------- training
def build_optimizer_v5(model, lr, wd):
    """Exactly 2 AdamW groups at uniform LR: G1 weight matrices (wd), G2 everything else incl. w_anc / site_fc* (wd = 0)."""
    g1, g2 = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g1 if p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS_V5) else g2).append(p)
    return torch.optim.AdamW([{"params": g1, "lr": lr, "weight_decay": wd},
                              {"params": g2, "lr": lr, "weight_decay": 0.0}], lr=lr)


class EquiBANv5Trainer(EquiBANv4Trainer):
    """v4 trainer machinery (EMA, probes, 3-seed modality-permutation probe, 3/4/5-tuple-safe test) with floor-0.40 purity
    weights, gradient-matched finite-margin contrast, prior-preserving smoothing and the detached one-sided L_null^(5).
    The inherited _perm_probe shuffles (k_check, v_check, log_pi, pmask) together on Prot-Shuf and (q_tilde, u_tilde, dmask)
    on Drug-Shuf, 3 seeds."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.purity_floor = float(self.e["PURITY_FLOOR"])
        self.contra_margin = float(self.e["CONTRA_MARGIN"])

    def _weights(self, pid, did, y):
        if self.purity is None:
            return torch.ones_like(y)
        tp, td, n1, n0 = self.purity
        wt = self.purity_floor + (1.0 - self.purity_floor) * torch.sqrt(tp[pid] * td[did])
        return wt * torch.where(y > 0.5, wt.new_tensor(n1), wt.new_tensor(n0))

    def _contrast_loss(self, ell, pid, did, y):
        m_pm = ((pid[:, None] == pid[None, :]) | (did[:, None] == did[None, :])) & (y[:, None] > 0.5) & (y[None, :] < 0.5)
        diff = ell[:, None] - ell[None, :]
        hinge = 0.25 * F.relu(self.contra_margin - diff).pow(2) * m_pm.to(ell.dtype)
        cnt = m_pm.sum(dim=1)
        valid_pos = cnt > 0
        if not bool(valid_pos.any()):
            return ell.new_zeros(())
        return (hinge[valid_pos].sum(dim=1) / cnt[valid_pos].to(ell.dtype)).mean()

    def _null_loss_v5(self, m, q, k, u, vc, log_pi, dmask, pmask, pid, did):
        B = pid.size(0)
        pi = random_derangement(B, self.device)
        m_cf = (did != did[pi]) & (pid != pid[pi]) & (~torch.isin(did * PAIR_KEY_BASE + pid[pi], self.train_pos_keys))
        if int(m_cf.sum()) < 1:
            return None
        f_cf, gamma_cf, _, _ = m.ban.interact(q, k[pi], u, vc[pi], log_pi[pi], dmask, pmask[pi])
        _, u_cf, _, _ = m.head(f_cf, gamma_cf)
        u_c, g_c = u_cf[m_cf], gamma_cf[m_cf]
        w_hat_det = F.normalize(m.head.w.detach(), dim=0, eps=1e-6)                     # detached: L_null never moves w
        c_det = torch.matmul(u_c, w_hat_det)
        u_perp = u_c - c_det.unsqueeze(-1) * w_hat_det.unsqueeze(0)
        return (u_perp.pow(2).sum(dim=-1).mean() + F.relu(c_det + 0.05).pow(2).mean()
                + 2.0 * F.relu(g_c - 0.22).pow(2).mean())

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
                l_null = self._null_loss_v5(m, q, k, u, vc, log_pi, bg.mask, pmask, pid, did)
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
