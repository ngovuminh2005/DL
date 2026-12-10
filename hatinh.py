"""HaTinh (HT): incremental improvements over DrugBAN (pure PyTorch). See REPORT.md for results.

Version -> config flags (configs/HaTinh_v*.yaml; each version adds to the previous one unless noted):
  v1.0  dynamic padding + masking (drug nodes / protein residues), protein tensor layout fix
  v1.1  HATINH.RECIPE: AdamW, warmup + cosine LR, gradient clipping, EMA weights   (HaTinhTrainer)
  v1.2  HATINH.LOSS_RANK: BCE + lambda * in-batch pairwise ranking loss             (HaTinhTrainer.loss_fn)
  v1.3  HATINH.AUG_PROT / AUG_ATOM: train-time masking (residue -> 'X', atom feature row -> 0)  (dataloader.py)
  v1.4  HATINH.TYPED_BONDS: R-GCN, one weight matrix per bond type                   (GCNLayerM, featurizer.py)
  v1.5  HATINH.PROT_RES: dilated residual protein CNN                                (ProteinResCNN)
  v1.6  = v1.3 + v1.4 + v1.5
  v2.0  HATINH.ESM: frozen ESM-2 residue embeddings instead of the embedding table   (ProteinESM, esm_embed.py)
        (v2.0 = v1.3 recipe without residue masking, ESM_AUG masks embeddings instead; no R-GCN, no dilated-CNN flag)
Tensor shapes: drug x [B, N, 74], adj [B, N, N] (or [B, 5, N, N] typed), mask [B, N];
               protein tokens [B, L] (v2.0: [B, 1+L], column 0 = protein id), H_d [B, N, 128], H_p [B, L, 128].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.weight_norm import weight_norm
from ban import FCNet
from models import MLPDecoder
from featurizer import ATOM_FEAT_DIM


# ----------------------------------------------------------------------------- data
class DenseDrugBatch(object):
    """Batch of molecules padded to the largest molecule *in the batch* (not to 290)."""

    def __init__(self, x, adj, mask):
        self.x, self.adj, self.mask = x, adj, mask

    @property
    def batch_size(self):
        return self.x.size(0)

    def to(self, device, non_blocking=False):
        return DenseDrugBatch(*(t.to(device, non_blocking=non_blocking) for t in (self.x, self.adj, self.mask)))

    def pin_memory(self):
        return DenseDrugBatch(self.x.pin_memory(), self.adj.pin_memory(), self.mask.pin_memory())


def hatinh_collate(batch, min_prot_len=32, esm=False):
    d, p, y = zip(*batch)
    b = len(d)
    n_max = max(f.shape[0] for f, _ in d)
    x = torch.zeros(b, n_max, ATOM_FEAT_DIM)
    rel = d[0][1].shape[0] if d[0][1].ndim == 3 else 0
    adj = torch.zeros((b, rel, n_max, n_max) if rel else (b, n_max, n_max), dtype=torch.uint8)
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    for i, (f, a) in enumerate(d):
        n = f.shape[0]
        x[i, :n] = torch.from_numpy(f)
        adj[i, ..., :n, :n] = torch.from_numpy(a)
        mask[i, :n] = True
    p = np.stack(p)
    if esm:                                   # column 0 = protein id
        pid, p = p[:, :1], p[:, 1:]
    lens = (p != 0).sum(1)
    l_max = max(int(lens.max()), min_prot_len)
    p = p[:, :l_max]
    if esm:
        p = np.concatenate([pid, p], 1)
    return DenseDrugBatch(x, adj, mask), torch.from_numpy(p).long(), torch.tensor(np.asarray(y))


# ----------------------------------------------------------------------------- layers
class MaskedBN(nn.BatchNorm1d):
    """BatchNorm over valid positions only. x: [B, L, C], mask: [B, L]."""

    def forward(self, x, mask):
        out = torch.zeros_like(x)
        out[mask] = super().forward(x[mask])
        return out


class GCNLayerM(nn.Module):
    """adj: [B,N,N] (plain, one weight matrix) or [B,R,N,N] (one weight matrix per bond type, R-GCN)."""

    def __init__(self, in_feats, out_feats, rel=0):
        super().__init__()
        self.rel = rel
        self.weight = nn.Parameter(torch.empty(max(rel, 1), in_feats, out_feats))
        for w in self.weight.data:
            nn.init.xavier_uniform_(w)
        self.bias = nn.Parameter(torch.zeros(out_feats))
        self.res = nn.Linear(in_feats, out_feats)
        self.bn = MaskedBN(out_feats)

    def forward(self, adj, h, mask):
        if self.rel:
            hw = torch.einsum('bnc,rco->brno', h, self.weight)
            agg = torch.einsum('brnm,brmo->bno', adj, hw)
        else:
            agg = torch.bmm(adj, h @ self.weight[0])
        z = torch.relu(agg + self.bias) + torch.relu(self.res(h))
        return self.bn(z, mask)


class DrugGCN(nn.Module):
    def __init__(self, in_feats, emb, hidden, rel=0):
        super().__init__()
        self.init_transform = nn.Linear(in_feats, emb, bias=False)
        dims, layers = emb, []
        for h in hidden:
            layers.append(GCNLayerM(dims, h, rel))
            dims = h
        self.layers = nn.ModuleList(layers)

    def forward(self, b):
        h = self.init_transform(b.x)
        adj = b.adj.to(h.dtype)
        for l in self.layers:
            h = l(adj, h, b.mask)
        return h * b.mask.unsqueeze(-1)


class ProteinCNNM(nn.Module):
    """Same 3x Conv1d as DrugBAN, but BN ignores padding and output uses a proper transpose."""

    def __init__(self, emb_dim, filters, kernels):
        super().__init__()
        self.embedding = nn.Embedding(26, emb_dim, padding_idx=0)
        chans = [emb_dim] + list(filters)
        self.kernels = list(kernels)
        self.convs = nn.ModuleList([nn.Conv1d(chans[i], chans[i + 1], k) for i, k in enumerate(self.kernels)])
        self.bns = nn.ModuleList([MaskedBN(chans[i + 1]) for i in range(len(self.kernels))])

    def forward(self, v):
        lens = (v != 0).sum(1)
        h = self.embedding(v).transpose(1, 2)                       # [B, C, L]
        for conv, bn, k in zip(self.convs, self.bns, self.kernels):
            h = torch.relu(conv(h)).transpose(1, 2)                 # [B, L', C]
            lens = (lens - (k - 1)).clamp(min=1)
            mask = torch.arange(h.size(1), device=h.device)[None] < lens[:, None]
            h = bn(h, mask)
            h = h.transpose(1, 2)
        return h.transpose(1, 2) * mask.unsqueeze(-1), mask         # [B, L, C]


class ProteinResCNN(nn.Module):
    """v1.5: length-preserving dilated residual CNN.
    Receptive field 1 + 4*(1+2+4) = 29 positions, vs 1 + (3-1) + (6-1) + (9-1) = 16 for DrugBAN's 3-conv stack."""

    def __init__(self, emb_dim, channels, kernel=5, dilations=(1, 2, 4)):
        super().__init__()
        self.embedding = nn.Embedding(26, emb_dim, padding_idx=0)
        self.inp = nn.Conv1d(emb_dim, channels, 1)
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2)
                                    for d in dilations])
        self.bns = nn.ModuleList([MaskedBN(channels) for _ in dilations])

    def forward(self, v):
        mask = v != 0
        h = self.inp(self.embedding(v).transpose(1, 2))                    # [B, C, L]
        for conv, bn in zip(self.convs, self.bns):
            z = conv(h * mask.unsqueeze(1))                                # pads never leak into real positions
            z = bn(torch.relu(z).transpose(1, 2), mask).transpose(1, 2)
            h = h + z
        return h.transpose(1, 2) * mask.unsqueeze(-1), mask


class ProteinESM(nn.Module):
    """ver2.0: frozen ESM-2 residue embeddings (precomputed `table`, set by main.py) -> LayerNorm -> 1x1 projection
    -> dilated residual CNN. Input v: [B, 1+L] = protein id followed by L residue tokens (0 = padding)."""

    def __init__(self, esm_dim, channels, aug=0.0, kernel=5, dilations=(1, 2, 4)):
        super().__init__()
        self.aug = aug
        self.register_buffer("table", torch.zeros(1, 1, esm_dim, dtype=torch.float16), persistent=False)
        self.ln = nn.LayerNorm(esm_dim)
        self.inp = nn.Conv1d(esm_dim, channels, 1)
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2)
                                    for d in dilations])
        self.bns = nn.ModuleList([MaskedBN(channels) for _ in dilations])

    def forward(self, v):
        pid, tok = v[:, 0], v[:, 1:]
        L = min(tok.size(1), self.table.size(1))
        lens = (tok != 0).sum(1).clamp(max=L)
        mask = torch.arange(L, device=v.device)[None] < lens[:, None]
        e = self.table[pid, :L].float()
        if self.training and self.aug > 0:
            e = e * (torch.rand(e.shape[:2], device=e.device) >= self.aug).unsqueeze(-1)
        h = self.inp((self.ln(e) * mask.unsqueeze(-1)).transpose(1, 2))
        for conv, bn in zip(self.convs, self.bns):
            z = conv(h * mask.unsqueeze(1))
            z = bn(torch.relu(z).transpose(1, 2), mask).transpose(1, 2)
            h = h + z
        return h.transpose(1, 2) * mask.unsqueeze(-1), mask


class BANMasked(nn.Module):
    """DrugBAN's BANLayer (low-rank bilinear attention, h_out<=32) with padding masks."""

    def __init__(self, v_dim, q_dim, h_dim, h_out, dropout=0.2, k=3):
        super().__init__()
        self.k, self.h_out = k, h_out
        self.v_net = FCNet([v_dim, h_dim * k], act='ReLU', dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * k], act='ReLU', dropout=dropout)
        self.h_mat = nn.Parameter(torch.empty(1, h_out, 1, h_dim * k).normal_())
        self.h_bias = nn.Parameter(torch.empty(1, h_out, 1, 1).normal_())
        self.bn = nn.BatchNorm1d(h_dim)

    def forward(self, v, q, vmask, qmask):
        v_ = self.v_net(v) * vmask.unsqueeze(-1)                    # zeroed pads contribute nothing
        q_ = self.q_net(q) * qmask.unsqueeze(-1)
        att = torch.einsum('xhyk,bvk,bqk->bhvq', self.h_mat, v_, q_) + self.h_bias
        fused = torch.einsum('bvk,bhvq,bqk->bk', v_, att, q_)       # sum over heads, nodes, residues
        fused = F.avg_pool1d(fused.unsqueeze(1), self.k, stride=self.k).squeeze(1) * self.k
        return self.bn(fused), att


# ----------------------------------------------------------------------------- model
class HaTinh(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        d, p, dec = cfg["DRUG"], cfg["PROTEIN"], cfg["DECODER"]
        self.drug = DrugGCN(ATOM_FEAT_DIM, d["NODE_IN_EMBEDDING"], d["HIDDEN_LAYERS"], 5 if cfg["HATINH"]["TYPED_BONDS"] else 0)
        hh = cfg["HATINH"]
        if hh["ESM"]:
            self.protein = ProteinESM(hh["ESM_DIM"], p["NUM_FILTERS"][-1], hh["ESM_AUG"])
        else:
            self.protein = (ProteinResCNN(p["EMBEDDING_DIM"], p["NUM_FILTERS"][-1]) if hh["PROT_RES"]
                            else ProteinCNNM(p["EMBEDDING_DIM"], p["NUM_FILTERS"], p["KERNEL_SIZE"]))
        self.ban = BANMasked(d["HIDDEN_LAYERS"][-1], p["NUM_FILTERS"][-1], dec["IN_DIM"], cfg["BCN"]["HEADS"])
        self.mlp = MLPDecoder(dec["IN_DIM"], dec["HIDDEN_DIM"], dec["OUT_DIM"], binary=dec["BINARY"])

    def forward(self, bg_d, v_p, mode="train"):
        v_d = self.drug(bg_d)
        v_p, pmask = self.protein(v_p)
        f, att = self.ban(v_d, v_p, bg_d.mask, pmask)
        score = self.mlp(f)
        return (v_d, v_p, f, score) if mode == "train" else (v_d, v_p, score, att)


# ----------------------------------------------------------------------------- training recipe (ver1.1)
import copy, math
from tqdm import tqdm
from trainer import Trainer
from models import binary_cross_entropy, cross_entropy_logits


class HaTinhTrainer(Trainer):
    """Non-DA trainer: AdamW + linear warmup / cosine decay + grad clipping + EMA weights.

    `model` handed to Trainer is the EMA copy, so validation, best-checkpoint selection and testing
    all use EMA weights; `train_model` is the one that receives gradients.
    """

    def __init__(self, train_model, ema_model, optim, device, train_dl, val_dl, test_dl, experiment=None, **cfg):
        super().__init__(ema_model, optim, device, train_dl, val_dl, test_dl, experiment=experiment, **cfg)
        h = cfg["HATINH"]
        self.train_model, self.h = train_model, h
        total = self.epochs * len(train_dl)
        warm = int(h["WARMUP"] * len(train_dl))
        sched = (lambda s: (s + 1) / max(1, warm) if s < warm else
                 (0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) if h["COSINE"] else 1.0))
        self.sched = torch.optim.lr_scheduler.LambdaLR(optim, sched)
        self.ema_params = list(ema_model.parameters())
        self.ema_buffers = list(ema_model.buffers())

    @torch.no_grad()
    def _ema_update(self):
        d = min(self.h["EMA"], (1 + self.step) / (10 + self.step))
        src = list(self.train_model.parameters())
        torch._foreach_mul_(self.ema_params, d)
        torch._foreach_add_(self.ema_params, [p.detach() for p in src], alpha=1 - d)
        for be, b in zip(self.ema_buffers, self.train_model.buffers()):
            be.copy_(b)

    def loss_fn(self, score, labels):
        if self.n_class != 1:
            return cross_entropy_logits(score, labels)
        eps = self.h["LABEL_SMOOTH"]
        logits = score.squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, labels * (1 - eps) + 0.5 * eps)
        if self.h["LOSS_RANK"] > 0:  # in-batch pairwise logistic loss = smooth surrogate of 1 - AUROC
            pos, neg = logits[labels > 0.5], logits[labels <= 0.5]
            if len(pos) and len(neg):
                loss = loss + self.h["LOSS_RANK"] * F.softplus(-(pos[:, None] - neg[None, :])).mean()
        return torch.sigmoid(logits), loss

    def train_epoch(self):
        self.train_model.train()
        loss_epoch, nb = 0.0, len(self.train_dataloader)
        for v_d, v_p, labels in tqdm(self.train_dataloader, mininterval=30):
            self.step += 1
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            self.optim.zero_grad(set_to_none=True)
            _, _, f, score = self.train_model(v_d, v_p)
            _, loss = self.loss_fn(score, labels)
            loss.backward()
            if self.h["CLIP"] > 0:
                torch.nn.utils.clip_grad_norm_(self.train_model.parameters(), self.h["CLIP"])
            self.optim.step()
            self.sched.step()
            self._ema_update()
            loss_epoch += loss.item()
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)
                self.experiment.log_metric("train_step lr", self.sched.get_last_lr()[0], step=self.step)
        loss_epoch /= nb
        print('Training at Epoch ' + str(self.current_epoch) + ' with training loss ' + str(loss_epoch))
        return loss_epoch
