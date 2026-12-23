"""Backbone-Matched Control for the EquiBAN ablation table.

Isolates what EquiBAN's two pillars (GrandCanonicalBANv6 + UnitBallClassifier + null-space grounding) add ABOVE the shared
encoders.  Same drug encoder (EquiDrugGNNv2), same protein encoder (EquiProteinESM over the frozen ESM-2 35M table), same
data / collate / split logic as main.py, same optimiser family / schedule / EMA / seed -- but the interaction head is the
ORIGINAL DrugBAN one: BANLayer(128, 128, h_dim=256, h_out=2) + MLPDecoder(256, 512, 128, 1), plain BCE-with-logits,
no null loss, no unit ball, no grand-canonical reservoir.

Usage:
  python run_backbone_control.py --data biosnap --split cluster --seed 42
  CUDA_VISIBLE_DEVICES='' ESM_CACHE=cache/esm_cache python run_backbone_control.py --data biosnap --split cluster --smoke
"""
import argparse
import copy
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from ban import BANLayer
from configs import get_cfg_defaults
from equiban import _jsonable, expected_calibration_error
from equiban_v2 import EquiDrugGNNv2, EquiV2DTIDataset, equiban_v2_collate, random_derangement
from equiban_v6 import EquiProteinESM, build_optimizer_v6
from esm_embed import build_esm_table
from models import MLPDecoder, binary_cross_entropy
from utils import seed_worker, set_seed

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- model
class BackboneMatchedControl(nn.Module):
    """EquiBANv6 encoders + original DrugBAN BANLayer / MLPDecoder.  Same call signature / return tuple as EquiBANv6."""

    def __init__(self, cfg):
        super().__init__()
        e, dec = cfg["EQUIBAN"], cfg["DECODER"]
        ch = cfg["PROTEIN"]["NUM_FILTERS"][-1]                                   # 128
        self.drug = EquiDrugGNNv2()
        self.protein = EquiProteinESM(e["ESM_DIM"], ch, e["TOKEN_DROP"], 0.15)
        self.ban = BANLayer(v_dim=128, q_dim=ch, h_dim=dec["IN_DIM"], h_out=cfg["BCN"]["HEADS"])   # h_dim=256, h_out=2, weight_norm
        self.head = MLPDecoder(dec["IN_DIM"], dec["HIDDEN_DIM"], dec["OUT_DIM"], binary=dec["BINARY"])

    def encode(self, bg_d, v_p):
        v_d = self.drug(bg_d) * bg_d.mask.unsqueeze(-1)                          # padded atoms exactly zero
        v_p, pmask = self.protein(v_p)
        return v_d, v_p * pmask.unsqueeze(-1)                                    # padded residues exactly zero

    def forward(self, bg_d, v_p, mode="train"):
        v_d, v_p = self.encode(bg_d, v_p)
        f, att = self.ban(v_d, v_p)
        score = self.head(f)
        return (v_d, v_p, f, score) if mode == "train" else (v_d, v_p, score, att)


def param_breakdown(model):
    n = lambda m: sum(p.numel() for p in m.parameters())
    return {"drug_encoder": n(model.drug), "protein_encoder": n(model.protein), "ban_layer": n(model.ban),
            "mlp_decoder": n(model.head), "total": n(model)}


# ----------------------------------------------------------------------------- data (mirrors main.py)
def build_data(args, cfg, smoke):
    folder = os.path.join('./datasets', args.data, args.split)
    seqs = sorted(set(pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(folder, '*.csv'))])['Protein']))
    t0 = time.time()
    pid_map, table = build_esm_table(seqs, DEVICE, model_name=cfg.EQUIBAN.ESM_MODEL)
    print(f"ESM-2 table {tuple(table.shape)} for {len(seqs)} proteins ready in {time.time() - t0:.0f}s")

    if args.split == 'cluster':                       # DA.TASK=true in EquiBAN_v6_cluster.yaml: val == test == target_test
        df_tr = pd.read_csv(os.path.join(folder, 'source_train.csv'))
        df_va = df_te = pd.read_csv(os.path.join(folder, 'target_test.csv'))
    else:
        df_tr, df_va, df_te = (pd.read_csv(os.path.join(folder, f'{s}.csv')) for s in ('train', 'val', 'test'))
    bs = cfg.SOLVER.BATCH_SIZE

    def ids(df, n):                                   # smoke: tiny random row subset (fixed rng) of 2 batches
        idx = df.index.values
        return np.sort(np.random.RandomState(0).choice(idx, min(len(idx), n), replace=False)) if smoke else idx

    mk = lambda df, train: EquiV2DTIDataset(ids(df, 2 * bs), df, cfg.DRUG.MAX_NODES, cfg.EQUIBAN.AUG_ATOM if train else 0.0, pid_map)
    train_ds, val_ds, test_ds = mk(df_tr, True), mk(df_va, False), mk(df_te, False)

    gen = torch.Generator()
    gen.manual_seed(cfg.SOLVER.SEED)
    p = dict(batch_size=bs, shuffle=True, num_workers=0, drop_last=True, collate_fn=equiban_v2_collate,
             worker_init_fn=seed_worker, generator=gen, pin_memory=torch.cuda.is_available())
    train_dl = DataLoader(train_ds, **p)
    p.update(shuffle=False, drop_last=False)
    val_dl, test_dl = DataLoader(val_ds, **p), DataLoader(test_ds, **p)
    df_te = df_te.iloc[test_ds.list_IDs].reset_index(drop=True)                   # rows aligned with test_dl order
    return train_dl, val_dl, test_dl, df_te, table


# ----------------------------------------------------------------------------- eval
def safe_auc(y, s):
    return float('nan') if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def intra_group_auroc(df, prob, key):
    d = pd.DataFrame({"g": df[key].values, "y": df.Y.values, "s": prob})
    a = [roc_auc_score(x.y, x.s) for _, x in d.groupby("g") if len(x) >= 2 and x.y.nunique() == 2]
    return float(np.mean(a)) if a else float('nan')


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, logits, losses = [], [], []
    for bg, vp, y in loader:
        bg, vp, y = bg.to(DEVICE), vp.to(DEVICE), y.float().to(DEVICE)
        score = model(bg, vp)[3]
        losses.append(binary_cross_entropy(score, y)[1].item())                  # mean-over-batches BCE, as Trainer.test
        ys.append(y.cpu()), logits.append(score.squeeze(1).cpu())
    y, lg = torch.cat(ys).numpy(), torch.cat(logits).double().numpy()
    return {"y": y, "prob": 1.0 / (1.0 + np.exp(-lg)), "loss": float(np.mean(losses))}


@torch.no_grad()
def probe(model, loader, seeds=(0, 1, 2)):
    """In-batch derangement of drug / protein encodings before the BAN head (3 seeds), as EquiBANv6Trainer._probe."""
    model.eval()
    gens = [torch.Generator(device=DEVICE).manual_seed(1000 + s) for s in seeds]
    ys, obs, d_sh, p_sh = [], [], [[] for _ in seeds], [[] for _ in seeds]
    score = lambda d, p: model.head(model.ban(d, p)[0]).squeeze(1).cpu()
    for bg, vp, y in loader:
        bg, vp = bg.to(DEVICE), vp.to(DEVICE)
        if vp.size(0) < 2:
            continue
        v_d, v_p = model.encode(bg, vp)
        ys.append(y.float()), obs.append(score(v_d, v_p))
        for i, g in enumerate(gens):
            pi = random_derangement(vp.size(0), DEVICE, g)
            d_sh[i].append(score(v_d[pi], v_p)), p_sh[i].append(score(v_d, v_p[pi]))
    y = torch.cat(ys).numpy()
    auc = lambda s: safe_auc(y, torch.cat(s).numpy())
    a_o, a_d, a_p = auc(obs), float(np.mean([auc(s) for s in d_sh])), float(np.mean([auc(s) for s in p_sh]))
    return {"drug_shuf_auroc": a_d, "prot_shuf_auroc": a_p, "pure_int_gain": a_o - max(a_d, a_p)}


def final_metrics(model, loader, df_te, prefix):
    r = predict(model, loader)
    y, p = r["y"], r["prob"]
    pred = (p >= 0.5).astype(int)
    m = {"auroc": safe_auc(y, p), "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float('nan'),
         "fixed_p05_acc": float(accuracy_score(y, pred)), "fixed_p05_f1": float(f1_score(y, pred, zero_division=0)),
         "test_loss": r["loss"], "ece": expected_calibration_error(p, y), "brier": float(np.mean((p - y) ** 2))}
    m.update(probe(model, loader))
    m["intra_prot_auroc"] = intra_group_auroc(df_te, p, "Protein")
    m["intra_drug_auroc"] = intra_group_auroc(df_te, p, "SMILES")
    return {f"{prefix}_{k}": v for k, v in m.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Backbone-matched control (EquiBAN encoders + original DrugBAN BAN/MLP head)")
    ap.add_argument('--data', required=True, choices=['biosnap', 'bindingdb'])
    ap.add_argument('--split', required=True, choices=['random', 'cluster'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--out', default=None)
    ap.add_argument('--smoke', action='store_true', help='2 train + 2 val/test batches, 1 epoch (use on CPU)')
    ap.add_argument('--no-ema', action='store_true', help='evaluate the raw model instead of the parameter EMA')
    args = ap.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(f"configs/EquiBAN_v6{'_cluster' if args.split == 'cluster' else ''}.yaml")   # bs 64/32, wd .01/.05, lr 5e-5
    cfg.SOLVER.SEED, cfg.SOLVER.MAX_EPOCH, cfg.SOLVER.DETERMINISTIC, cfg.SOLVER.NUM_WORKERS = args.seed, args.epochs, False, 0
    if args.smoke:
        cfg.SOLVER.MAX_EPOCH = args.epochs = 1
    out = args.out or f"result/round6_abl/backbone_control_{args.data}_{args.split}_s{args.seed}.json"
    if args.smoke:
        out = out.replace('.json', '_smoke.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    set_seed(args.seed, False)
    torch.backends.cudnn.benchmark = True
    print(f"device={DEVICE} data={args.data} split={args.split} seed={args.seed} bs={cfg.SOLVER.BATCH_SIZE} "
          f"wd={cfg.EQUIBAN.WD} lr={cfg.SOLVER.LR} epochs={args.epochs} smoke={args.smoke}")

    train_dl, val_dl, test_dl, df_te, table = build_data(args, cfg, args.smoke)
    table = table.to(DEVICE)

    def make():
        m = BackboneMatchedControl(cfg).to(DEVICE)
        m.protein.set_table(table)                                               # shared, never duplicated / in state_dict
        return m
    model = make()
    bd = param_breakdown(model)
    print("Parameter breakdown:\n" + "\n".join(f"  {k:16s} {v:>10,}" for k, v in bd.items()))
    use_ema = not args.no_ema
    ema = make()
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    ev = ema if use_ema else model                                               # the model that is validated / tested

    opt = build_optimizer_v6(model, cfg.SOLVER.LR, cfg.EQUIBAN.WD)               # same two AdamW groups as EquiBANv6
    lr, lr_min = cfg.SOLVER.LR, 1e-6
    total, warm = args.epochs * len(train_dl), int(cfg.EQUIBAN.WARMUP * len(train_dl))

    def sched_fn(s):                                                             # linear warmup (3 ep) + cosine, as EquiBANTrainer
        if s < warm:
            return (s + 1) / max(1, warm)
        return (lr_min + (lr - lr_min) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))) / lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, sched_fn)
    ema_params, tr_params = list(ema.parameters()), list(model.parameters())

    hist = {"train_loss": [], "val_auroc": [], "val_loss": []}
    best_auroc, best_epoch, best_state, step = 0.0, None, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for bg, vp, y in tqdm(train_dl, mininterval=30):
            step += 1
            bg, vp, y = bg.to(DEVICE), vp.to(DEVICE), y.float().to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(bg, vp)[3].squeeze(1), y)   # plain BCE, no smoothing, no null loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.EQUIBAN.CLIP)
            opt.step()
            sched.step()
            if use_ema:
                with torch.no_grad():
                    d = min(cfg.EQUIBAN.EMA, (1 + step) / (10 + step))
                    torch._foreach_mul_(ema_params, d)
                    torch._foreach_add_(ema_params, [p.detach() for p in tr_params], alpha=1 - d)
                    for be, bt in zip(ema.buffers(), model.buffers()):           # BatchNorm running stats follow the train model
                        be.copy_(bt)
            tot += loss.item()
        r = predict(ev, val_dl)
        v_auc = safe_auc(r["y"], r["prob"])
        hist["train_loss"].append(tot / len(train_dl)), hist["val_auroc"].append(v_auc), hist["val_loss"].append(r["loss"])
        print(f"Epoch {epoch}: train_loss {tot / len(train_dl):.4f} val_loss {r['loss']:.4f} val_auroc {v_auc:.4f}", flush=True)
        if v_auc >= best_auroc:                                                  # '>=' exactly as Trainer.train
            best_auroc, best_epoch, best_state = v_auc, epoch, copy.deepcopy(ev.state_dict())

    best_model = make()
    best_model.load_state_dict(best_state)
    res = {"data": args.data, "split": args.split, "seed": args.seed, "epochs": args.epochs, "ema": use_ema,
           "n_params": bd["total"], "param_breakdown": bd, "best_epoch": best_epoch, "val_best_auroc": best_auroc}
    res.update(final_metrics(best_model, test_dl, df_te, "best"))
    ep100 = final_metrics(ev, test_dl, df_te, "ep100")
    res.update({k: v for k, v in ep100.items() if k in ("ep100_auroc", "ep100_auprc", "ep100_fixed_p05_acc", "ep100_fixed_p05_f1",
                                                        "ep100_test_loss", "ep100_ece", "ep100_brier", "ep100_drug_shuf_auroc",
                                                        "ep100_prot_shuf_auroc", "ep100_pure_int_gain", "ep100_intra_prot_auroc",
                                                        "ep100_intra_drug_auroc")})
    res["collapse_gap_auroc"] = res["best_auroc"] - res["ep100_auroc"]
    res["history"] = hist
    with open(out, "w") as fh:
        json.dump(res, fh, default=_jsonable, indent=1)
    print(f"best_epoch={best_epoch} best_auroc={res['best_auroc']:.4f} ep100_auroc={res['ep100_auroc']:.4f} "
          f"gap={res['collapse_gap_auroc']:.4f} pure_int_gain={res['best_pure_int_gain']:.4f}")
    print(f"Saved {out}")


if __name__ == '__main__':
    main()
