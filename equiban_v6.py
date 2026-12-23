"""EquiBAN v6 (Round 6): minimal two-pillar EquiBAN = length-invariant grand-canonical attention + unit-ball head.

Encoders, head, dataset, collate and probe infrastructure are reused untouched from equiban / equiban_v2.
Zero BatchNorm, zero buffers, uniform 1x LR, exactly two AdamW groups.
Parameter budget: drug 309,800 + protein 309,696 + attention 262,160 + head 163,970 = 1,045,626.

Shapes: h_d [B, N, 128]; h_p [B, L, 128]; q_hat/u_tilde [B, 8, N, 64]; k_hat/v_check [B, 8, L, 64]; f [B, 512]; logits [B, 1].
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from equiban import EquiProteinESM
from equiban_v2 import (NO_DECAY_KEYS_V2, PAIR_KEY_BASE, EquiBANv2Trainer, EquiDrugGNNv2, UnitBallClassifier, _unit,  # noqa: F401
                        build_train_pos_keys, random_derangement)
from models import binary_cross_entropy


def _inv4(sig):                      # raw such that sigmoid(4 raw) = sig
    return 0.25 * torch.log(sig / (1.0 - sig))


def _center(t):                      # channel-centre + unit-normalise along d_h
    return _unit(t - t.mean(dim=-1, keepdim=True))


# ----------------------------------------------------------------------------- attention (262,160 params)
class GrandCanonicalBANv6(nn.Module):
    """P(j|i) = M_j e^{beta <q_i,k_j>} / (L_b e^{beta mu} + sum_j' M_j' e^{beta <q_i,k_j'>}): a length-proportional sink makes
    gamma_bar length-invariant at init.  z_i = sqrt(d_h) u_i sum_j P(j|i) v_check_j,  f_h = sum_i z_i / (4 + sum_i theta_i)."""
    BETA_LO, BETA_HI, MU_MAX = 1.0, 20.0, 0.65

    def __init__(self, d_atom=128, d_prot=128, heads=8, d_head=64, drop=0.15):
        super().__init__()
        self.heads, self.d_head = heads, d_head
        self.W_q, self.W_u = (nn.Linear(d_atom, heads * d_head, bias=False) for _ in range(2))
        self.W_k, self.W_v = (nn.Linear(d_prot, heads * d_head, bias=False) for _ in range(2))
        beta0, mu0 = torch.linspace(6.0, 12.0, heads), torch.linspace(0.08, 0.15, heads)
        self.raw_beta = nn.Parameter(_inv4((beta0 - self.BETA_LO) / (self.BETA_HI - self.BETA_LO)))
        self.raw_mu = nn.Parameter(_inv4(mu0 / self.MU_MAX))
        self.out_drop = nn.Dropout(drop)
        self.last_gamma = self.last_leff_frac = self.last_f_norm = None

    @property
    def beta(self):
        return self.BETA_LO + (self.BETA_HI - self.BETA_LO) * torch.sigmoid(4.0 * self.raw_beta)

    @property
    def mu(self):
        return self.MU_MAX * torch.sigmoid(4.0 * self.raw_mu)

    def _split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.heads, self.d_head).transpose(1, 2)             # [B, H, T, d_h]

    def project(self, h_d, dmask, h_p, pmask):
        """-> q_hat, u_tilde [B,H,N,d_h]; k_hat [B,H,L,d_h] (channel-centred, NOT sequence-centred); v_check (sequence-centred)."""
        dm, pm = dmask[:, None, :, None].to(h_d.dtype), pmask[:, None, :, None].to(h_p.dtype)
        q_hat, u_tilde = (_center(self._split(w(h_d))) * dm for w in (self.W_q, self.W_u))
        k_hat, v_hat = (_center(self._split(w(h_p))) * pm for w in (self.W_k, self.W_v))
        vf, pf = v_hat.float(), pmask[:, None, :, None].float()
        Lb = pf.sum(2, keepdim=True).clamp(min=1.0)
        for _ in range(2):                                                         # 2-pass fp32 masked sequence-centring
            vf = (vf - (vf * pf).sum(2, keepdim=True) / Lb) * pf
        return q_hat, u_tilde, k_hat, vf.to(v_hat.dtype)

    def interact(self, q_hat, u_tilde, dmask, k_hat, v_check, pmask, store=None):
        """-> f [B, H*d_h], gamma_bar [B], gamma_h [B, H].  L_b is recomputed here (never cached) so permutations stay exact."""
        B, H, N, _ = q_hat.shape
        dt = q_hat.dtype
        L_b = pmask.sum(1).clamp(min=1).to(dt)
        a = (self.beta.view(1, H, 1, 1) * torch.matmul(q_hat, k_hat.transpose(-1, -2))).masked_fill(~pmask[:, None, None, :], float('-inf'))
        log_z = (torch.log(L_b)[:, None, None, None] + (self.beta * self.mu).view(1, H, 1, 1)).expand(B, H, N, 1)
        p = torch.exp(a - torch.logsumexp(torch.cat([a, log_z], dim=-1), dim=-1, keepdim=True)) * pmask[:, None, None, :].to(dt)
        dmf = dmask[:, None, :].to(dt)
        theta = p.sum(dim=-1) * dmf                                                # [B, H, N]
        z_atom = (self.d_head ** 0.5) * u_tilde * torch.matmul(p, v_check)         # [B, H, N, d_h]
        f = self.out_drop(((z_atom * dmf.unsqueeze(-1)).sum(dim=2) / (4.0 + theta.sum(dim=-1, keepdim=True))).reshape(B, H * self.d_head))
        gamma_h = theta.sum(dim=-1) / dmask.sum(dim=-1).clamp(min=1).to(dt)[:, None]
        gamma_bar = gamma_h.mean(dim=-1)
        if store:
            with torch.no_grad():
                P = (p * dmf.unsqueeze(-1)).sum(dim=(1, 2))                        # posterior over residues, [B, L]
                P = P / P.sum(-1, keepdim=True).clamp(min=1e-12)
                leff = torch.exp(-(P * torch.log(P.clamp(min=1e-12))).sum(-1))
                self.last_gamma, self.last_leff_frac, self.last_f_norm = gamma_bar.detach(), (leff / L_b).detach(), f.detach().norm(dim=-1)
        return f, gamma_bar, gamma_h


# ----------------------------------------------------------------------------- model (1,045,626 params)
class EquiBANv6(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        p, dec, e = cfg["PROTEIN"], cfg["DECODER"], cfg["EQUIBAN"]
        self.drug = EquiDrugGNNv2()
        self.protein = EquiProteinESM(e["ESM_DIM"], p["NUM_FILTERS"][-1], e["TOKEN_DROP"], 0.15)
        self.ban = GrandCanonicalBANv6(128, p["NUM_FILTERS"][-1])
        self.head = UnitBallClassifier(self.ban.heads * self.ban.d_head, 256, dec["OUT_DIM"], e["DEC_DROP"], s_max=8.0,
                                       r0=e["R0"], s_init=6.0, b_range=0.85)      # ell = b0 + s <w_hat, u>

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        q, u, k, vc = self.ban.project(v_d, bg_d.mask, v_p, pmask)
        f, _, gamma_h = self.ban.interact(q, u, bg_d.mask, k, vc, pmask, store=not self.training)
        score = self.head(f)
        return (v_d, v_p, f, score) if mode == "train" else (v_d, v_p, score, gamma_h)


# ----------------------------------------------------------------------------- training
def build_optimizer_v6(model, lr, wd):
    """Exactly two AdamW groups at uniform 1x LR: G1 weight matrices (wd), G2 everything else (wd = 0)."""
    g1, g2 = [], []
    for name, p in model.named_parameters():
        (g1 if p.ndim >= 2 and not any(k in name for k in NO_DECAY_KEYS_V2) else g2).append(p)
    return torch.optim.AdamW([{"params": g1, "lr": lr, "weight_decay": wd}, {"params": g2, "lr": lr, "weight_decay": 0.0}], lr=lr)


class EquiBANv6Trainer(EquiBANv2Trainer):
    """v2 trainer (EMA, warmup/cosine, Trainer.train, metrics_extended.json) with the v6 null loss, interact API and probe."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.history = {f"val_{k}": [] for k in ("auroc", "auprc", "loss", "ece", "brier", "rms_logit", "s", "b0", "mu_mean",
                                                 "beta_mean", "gamma_pos", "gamma_neg", "z_rms", "L_eff_frac")}

    def _null_loss(self, m, q, u, dmask, k, vc, pmask, did, pid):
        """Non-cognate pairs: no ball component off the (detached) binding axis, no anti-binding overshoot, occupancy <= gamma_0."""
        pi = random_derangement(q.size(0), self.device)
        m_cf = (did != did[pi]) & (pid != pid[pi]) & (~torch.isin(did * PAIR_KEY_BASE + pid[pi], self.train_pos_keys))
        if m_cf.sum() < 1:
            return q.new_zeros(())
        f_cf, gamma_cf, _ = m.ban.interact(q, u, dmask, k[pi], vc[pi], pmask[pi])
        _, u_cf = m.head.forward_with_ball(f_cf)
        u_c, g_c = u_cf[m_cf], gamma_cf[m_cf]
        w_hat = F.normalize(m.head.w.detach(), dim=0, eps=1e-6)
        c_cf = torch.matmul(u_c, w_hat)
        u_perp = u_c - c_cf.unsqueeze(-1) * w_hat.unsqueeze(0)
        return u_perp.pow(2).sum(-1).mean() + F.relu(c_cf + 0.05).pow(2).mean() + 2.0 * F.relu(g_c - self.gamma_0).pow(2).mean()

    def train_epoch(self):
        m = self.train_model
        m.train()
        w_null = self.lambda_null * min(1.0, self.current_epoch / 3.0)
        tot, tot_bce, tot_null = 0.0, 0.0, 0.0
        for bg, vp, labels in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            bg, vp, labels = bg.to(self.device), vp.to(self.device), labels.float().to(self.device)
            self.optim.zero_grad(set_to_none=True)
            v_p, pmask = m.protein(vp)
            q, u, k, vc = m.ban.project(m.drug(bg), bg.mask, v_p, pmask)
            f, _, _ = m.ban.interact(q, u, bg.mask, k, vc, pmask)
            loss_bce = F.binary_cross_entropy_with_logits(m.head(f).squeeze(1), labels)
            loss_null = (self._null_loss(m, q, u, bg.mask, k, vc, pmask, bg.did, vp[:, 0])
                         if self.lambda_null > 0 and vp.size(0) >= 2 else loss_bce.new_zeros(()))
            loss = loss_bce + w_null * loss_null
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.e["CLIP"])
            self.optim.step()
            self.sched.step()
            self._ema_update()
            tot, tot_bce, tot_null = tot + loss.item(), tot_bce + loss_bce.item(), tot_null + loss_null.item()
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
        losses, max_len = [], model.protein.table.size(1)
        for v_d, v_p, labels in loader:
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            score = model(v_d, v_p)[3]
            losses.append(binary_cross_entropy(score, labels)[1].item())
            out["y"].append(labels.cpu()), out["logit"].append(score.squeeze(1).cpu())
            out["n_atoms"].append(v_d.mask.sum(1).cpu())
            out["prot_len"].append((v_p[:, 1:] != 0).sum(1).clamp(max=max_len).cpu())
            for key, val in (("gamma", model.ban.last_gamma), ("f_norm", model.ban.last_f_norm),
                             ("eff", model.ban.last_leff_frac), ("z_norm", model.head.last_z_norm)):
                out[key].append(val.cpu())
        res = {k: np.concatenate([t.numpy() for t in v]) for k, v in out.items()}
        res["loss"] = float(np.mean(losses))
        res["prob"] = 1.0 / (1.0 + np.exp(-res["logit"].astype(np.float64)))
        return res

    def _solvent_stats(self, model, res):
        pos, mean = res["y"] > 0.5, lambda a, mk: float(a[mk].mean()) if mk.any() else None
        return {"s": float(model.head.s.item()), "b0": float(model.head.b0.item()), "mu_mean": float(model.ban.mu.mean().item()),
                "beta_mean": float(model.ban.beta.mean().item()), "gamma_pos": mean(res["gamma"], pos),
                "gamma_neg": mean(res["gamma"], ~pos), "z_rms": float(np.sqrt(np.mean(res["z_norm"].astype(np.float64) ** 2))),
                "L_eff_frac": float(res["eff"].mean())}

    @torch.no_grad()
    def _probe(self, model, loader, seeds=(0, 1, 2)):
        """Test-time modality-permutation probe: AUROC with drugs / proteins shuffled in-batch (3 derangement seeds)."""
        model.eval()
        ys, obs, d_shuf, p_shuf = [], [], [[] for _ in seeds], [[] for _ in seeds]
        gens = [torch.Generator(device=self.device).manual_seed(1000 + s) for s in seeds]
        for bg, vp, labels in loader:
            bg, vp = bg.to(self.device), vp.to(self.device)
            if vp.size(0) < 2:
                continue
            v_p, pmask = model.protein(vp)
            q, u, k, vc = model.ban.project(model.drug(bg), bg.mask, v_p, pmask)
            ys.append(labels.float()), obs.append(model.head(model.ban.interact(q, u, bg.mask, k, vc, pmask)[0]).squeeze(1).cpu())
            for i, g in enumerate(gens):
                pi = random_derangement(vp.size(0), self.device, g)
                f_d = model.ban.interact(q[pi], u[pi], bg.mask[pi], k, vc, pmask)[0]                 # (d_pi(i), p_i)
                f_p = model.ban.interact(q, u, bg.mask, k[pi], vc[pi], pmask[pi])[0]                 # (d_i, p_pi(i))
                d_shuf[i].append(model.head(f_d).squeeze(1).cpu()), p_shuf[i].append(model.head(f_p).squeeze(1).cpu())
        y = torch.cat(ys).numpy()
        auc = lambda s: float(roc_auc_score(y, torch.cat(s).numpy()))
        a_obs, a_d, a_p = auc(obs), float(np.mean([auc(s) for s in d_shuf])), float(np.mean([auc(s) for s in p_shuf]))
        return {"probe_obs_auroc": a_obs, "drug_shuf_auroc": a_d, "prot_shuf_auroc": a_p, "pure_int_gain": a_obs - max(a_d, a_p)}

    def _final_metrics(self, model, prefix):
        res, metrics = super()._final_metrics(model, prefix)
        metrics.update({f"{prefix}_{k}": v for k, v in self._solvent_stats(model, res).items()})
        return res, metrics
