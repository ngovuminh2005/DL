"""Shortcut diagnostic for the hypothesis in feedback.png (protein-only / drug-only marginals explain most of the AUROC).

Self-contained: imports (never edits) models / hatinh / trainer / featurizer / utils / configs / esm_embed from this repo.

Stages (--stages, comma separated; default all):
  audit  empirical smoothed marginal baselines (pure data, seconds, no GPU)
  A      BindingDB/random: DrugBAN Full vs Prot-only vs Drug-only (clean unimodal nets ProtOnlyNet / DrugOnlyNet,
         built from DrugBAN's own encoders) + test-time modality permutation probes
  B      BindingDB/full.csv semi-cold splits (Unseen-Protein/Seen-Drug, Unseen-Drug/Seen-Protein) x {DrugBAN, HaTinh v2.0}
  X      extra cells for Panel B: HaTinh on BindingDB/random, DrugBAN + HaTinh on BindingDB/cluster
  plot   3-panel figure from probe_results.json
Finished runs are cached in probe_results.json and skipped on re-launch (use --force to redo). No checkpoints are saved.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("ESM_CACHE", "./cache")     # must be set before esm_embed is imported
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, copy, gc, json, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

torch.set_num_threads(2)
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "datasets")
CFG_DIR = os.path.join(ROOT, "configs")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_PERM, PERM_SEED0 = 5, 1000
EPS = 1e-7


# ============================================================================ helpers
def jdefault(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def safe_auc(y, s):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_ap(y, s):
    y = np.asarray(y)
    return float("nan") if y.min() == y.max() else float(average_precision_score(y, s))


def bce(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ============================================================================ 1. empirical marginal audit
def marginal_score(train, test, key, a=1.0):
    prior = train.Y.mean()
    g = train.groupby(key).Y.agg(["sum", "count"])
    sm = (g["sum"] + a * prior) / (g["count"] + a)
    return test[key].map(sm).fillna(prior).values, prior


def purity(train, key):
    g = train.groupby(key).Y.agg(["mean", "count"])
    pure = (g["mean"] == 0) | (g["mean"] == 1)
    multi = g["count"] >= 2
    rows_in_pure = g.loc[pure, "count"].sum() / g["count"].sum()
    return {"n_unique": int(len(g)), "frac_pure": float(pure.mean()),
            "frac_pure_n_ge2": float(pure[multi].mean()) if multi.any() else float("nan"),
            "frac_singletons": float((~multi).mean()), "frac_rows_in_pure_groups": float(rows_in_pure)}


def audit_one(train, test, name):
    sp, prior = marginal_score(train, test, "Protein")
    sd, _ = marginal_score(train, test, "SMILES")
    sa = logit(sp) + logit(sd) - logit(prior)
    y = test.Y.values
    r = {"name": name, "n_train": len(train), "n_test": len(test), "train_pos_rate": float(prior),
         "test_pos_rate": float(y.mean()),
         "test_rows_protein_seen": float(test.Protein.isin(set(train.Protein)).mean()),
         "test_rows_drug_seen": float(test.SMILES.isin(set(train.SMILES)).mean()),
         "protein_only": {"auroc": safe_auc(y, sp), "auprc": safe_ap(y, sp)},
         "drug_only": {"auroc": safe_auc(y, sd), "auprc": safe_ap(y, sd)},
         "additive": {"auroc": safe_auc(y, sa), "auprc": safe_ap(y, sa)},
         "purity_protein": purity(train, "Protein"), "purity_drug": purity(train, "SMILES")}
    print(f"[audit] {name:22s} Prot AUROC {r['protein_only']['auroc']:.4f} AUPRC {r['protein_only']['auprc']:.4f} | "
          f"Drug {r['drug_only']['auroc']:.4f}/{r['drug_only']['auprc']:.4f} | Add {r['additive']['auroc']:.4f}/"
          f"{r['additive']['auprc']:.4f} | pure P {r['purity_protein']['frac_pure']:.2f} D {r['purity_drug']['frac_pure']:.2f}")
    return r


def run_audit():
    rd = lambda *p: pd.read_csv(os.path.join(DATA, *p))
    out = []
    for ds in ("biosnap", "bindingdb", "human"):
        out.append(audit_one(rd(ds, "random", "train.csv"), rd(ds, "random", "test.csv"), f"{ds}/random"))
    for ds in ("bindingdb", "biosnap"):
        out.append(audit_one(rd(ds, "cluster", "source_train.csv"), rd(ds, "cluster", "target_test.csv"),
                             f"{ds}/cluster (src->tgt_test)"))
    return out


# ============================================================================ data / models
class State:
    """Process-wide caches: featurised graphs/tokens and the (single) frozen ESM-2 table."""
    graphs, toks = {}, {}
    pid_map, esm_table = None, None


def _graph(s):
    from featurizer import smiles_to_graph
    if s not in State.graphs:
        State.graphs[s] = smiles_to_graph(s)
    return State.graphs[s]


def _tok(p):
    from utils import integer_label_protein
    if p not in State.toks:
        State.toks[p] = integer_label_protein(p)
    return State.toks[p]


DUMMY_GRAPH = (np.zeros((1, 74), dtype=np.float32), np.full((1, 1), 2, dtype=np.uint8))   # 1 atom, no bonds, 2 self loops
DUMMY_PROT = "A" * 20


class ProbeDS(torch.utils.data.Dataset):
    """drug_mode / prot_mode: 'real' | 'blind' (constant dummy input). kind: 'drugban' | 'hatinh' (ESM, col 0 = pid)."""

    def __init__(self, smiles, prots, y, kind, train=False, drug_mode="real", prot_mode="real", aug_atom=0.0):
        self.s, self.p, self.y = np.asarray(smiles), np.asarray(prots), np.asarray(y)
        self.kind, self.train, self.dm, self.pm, self.aug_atom = kind, train, drug_mode, prot_mode, aug_atom

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        f, a = DUMMY_GRAPH if self.dm == "blind" else _graph(self.s[i])
        pr = DUMMY_PROT if self.pm == "blind" else self.p[i]
        if self.train and self.aug_atom > 0:
            keep = (np.random.rand(f.shape[0]) >= self.aug_atom).astype(np.float32)[:, None]
            f = f * keep
        v_p = _tok(pr)
        if self.kind == "hatinh":
            v_p = np.concatenate([[State.pid_map[pr]], v_p])
        return (f, a), v_p, self.y[i]


def make_loader(ds, kind, bs, shuffle, seed=42):
    import hatinh, functools
    from utils import graph_collate_func
    coll = functools.partial(hatinh.hatinh_collate, esm=True) if kind == "hatinh" else (lambda b: graph_collate_func(b, 290))
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle, num_workers=0,
                                       collate_fn=coll, generator=g)


def build_esm(all_csvs):
    from esm_embed import build_esm_table
    seqs = sorted(set(pd.concat([pd.read_csv(f, usecols=["Protein"]) for f in all_csvs]).Protein))
    t0 = time.time()
    State.pid_map, State.esm_table = build_esm_table(seqs, device)
    State.esm_table = State.esm_table.to(device)
    print(f"[esm] table {tuple(State.esm_table.shape)} for {len(seqs)} proteins ({time.time() - t0:.0f}s, cache={os.environ['ESM_CACHE']})")


def get_cfg(kind, epochs, seed):
    from configs import get_cfg_defaults
    cfg = get_cfg_defaults()
    cfg.merge_from_file(os.path.join(CFG_DIR, "HaTinh_v2.0.yaml" if kind == "hatinh" else "DrugBAN.yaml"))
    cfg.merge_from_list(["SOLVER.MAX_EPOCH", epochs, "SOLVER.BATCH_SIZE", 64, "SOLVER.LR", 5e-5, "SOLVER.SEED", seed,
                         "SOLVER.NUM_WORKERS", 0, "SOLVER.DETERMINISTIC", False, "RESULT.SAVE_MODEL", False,
                         "WANDB.USE", False, "WANDB.MODE", "disabled"])
    return cfg


def _no_save(self):      # never write checkpoints / tables
    pass


def _safe_test(self, dataloader="test"):
    """Drop-in for Trainer.test: identical to the repo's, except the 'test' branch survives degenerate (saturated)
    score distributions where roc_curve returns <= 5 thresholds (the original `thresholds[5:]` then crashes)."""
    if dataloader != "test":
        from trainer import Trainer
        return Trainer.test(self, dataloader)
    from sklearn.metrics import roc_curve, confusion_matrix, precision_score
    from models import binary_cross_entropy, cross_entropy_logits
    loss_sum, y_label, y_pred = 0.0, [], []
    with torch.no_grad():
        self.best_model.eval()
        for v_d, v_p, labels in self.test_dataloader:
            v_d, v_p, labels = v_d.to(self.device), v_p.to(self.device), labels.float().to(self.device)
            score = self.best_model(v_d, v_p)[3]
            n, loss = binary_cross_entropy(score, labels) if self.n_class == 1 else cross_entropy_logits(score, labels)
            loss_sum += loss.item()
            y_label += labels.cpu().tolist()
            y_pred += n.cpu().tolist()
    y_pred_a = np.asarray(y_pred)
    auroc, auprc = roc_auc_score(y_label, y_pred_a), average_precision_score(y_label, y_pred_a)
    fpr, tpr, thr = roc_curve(y_label, y_pred_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = tpr / (tpr + fpr)
        f1 = 2 * prec * tpr / (tpr + prec + 0.00001)
    k = 5 if len(thr) > 5 else 0                      # fallback: use every threshold
    if k == 0:
        print(f"[warn] only {len(thr)} ROC thresholds (saturated scores); thresholded metrics use all of them")
    f1s = np.nan_to_num(f1[k:], nan=0.0)
    thred = thr[k:][int(np.argmax(f1s))]
    y_hat = (y_pred_a >= thred).astype(int)
    cm = confusion_matrix(y_label, y_hat, labels=[0, 1])
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    sens = cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1)
    spec = cm[1, 1] / max(cm[1, 0] + cm[1, 1], 1)
    return (auroc, auprc, float(f1s.max()), sens, spec, acc, loss_sum / len(self.test_dataloader), thred,
            precision_score(y_label, y_hat, zero_division=0))


class _UniBase(torch.nn.Module):
    """Shared by the unimodal probes: forward(v_d, v_p) -> (v_d, v_p, f, score) like DrugBAN's train mode."""

    def __init__(self, cfg):
        super().__init__()
        from models import MLPDecoder
        self.mlp_classifier = MLPDecoder(128, 256, 128, binary=1)


class ProtOnlyNet(_UniBase):
    """DrugBAN's ProteinCNN -> masked mean over sequence -> MLPDecoder. The drug input is ignored (no constant-graph BN)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        from models import ProteinCNN
        p = cfg["PROTEIN"]
        self.protein_extractor = ProteinCNN(p["EMBEDDING_DIM"], p["NUM_FILTERS"], p["KERNEL_SIZE"], p["PADDING"])
        self.shrink = sum(k - 1 for k in p["KERNEL_SIZE"])       # valid-conv length loss

    def forward(self, bg_d, v_p, mode="train"):
        lens = (v_p != 0).sum(1)
        h = self.protein_extractor(v_p)                           # [B, L', C]
        valid = (lens - self.shrink).clamp(min=1)
        mask = (torch.arange(h.size(1), device=h.device)[None] < valid[:, None]).to(h.dtype).unsqueeze(-1)
        f = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return None, h, f, self.mlp_classifier(f)


class DrugOnlyNet(_UniBase):
    """DrugBAN's MolecularGCN -> mean over real atoms (virtual-node bit x[..., -1] == 0) -> MLPDecoder. Protein ignored."""

    def __init__(self, cfg):
        super().__init__(cfg)
        from models import MolecularGCN
        d = cfg["DRUG"]
        self.drug_extractor = MolecularGCN(in_feats=d["NODE_IN_FEATS"], dim_embedding=d["NODE_IN_EMBEDDING"],
                                           padding=d["PADDING"], hidden_feats=d["HIDDEN_LAYERS"])

    def forward(self, bg_d, v_p, mode="train"):
        h = self.drug_extractor(bg_d)                             # [B, N, C]
        mask = (bg_d.x[..., -1] == 0).to(h.dtype).unsqueeze(-1)
        f = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return h, None, f, self.mlp_classifier(f)


def train_model(kind, tr, va, te, epochs, seed, drug_mode="real", prot_mode="real"):
    """tr/va/te: DataFrames (SMILES, Protein, Y). Returns (best_model, curves). Uses the repo's own Trainer classes."""
    import hatinh
    from trainer import Trainer
    from models import DrugBAN
    from utils import set_seed
    cfg = get_cfg(kind, epochs, seed)
    set_seed(seed, False)
    aug = cfg.HATINH.AUG_ATOM if kind == "hatinh" else 0.0
    mk = lambda df, train: ProbeDS(df.SMILES, df.Protein, df.Y, kind, train, drug_mode, prot_mode, aug if train else 0.0)
    dl_tr = make_loader(mk(tr, True), kind, 64, True, seed)
    dl_va = make_loader(mk(va, False), kind, 64, False, seed)
    dl_te = make_loader(mk(te, False), kind, 64, False, seed)
    if kind == "hatinh":
        class T(hatinh.HaTinhTrainer):
            save_result = _no_save
        model = hatinh.HaTinh(**cfg).to(device)
        model.protein.table = State.esm_table
        ema = hatinh.HaTinh(**cfg).to(device)
        ema.load_state_dict(model.state_dict())
        ema.protein.table = State.esm_table
        for p in ema.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.SOLVER.LR, weight_decay=cfg.HATINH.WD)
        trainer = T(model, ema, opt, device, dl_tr, dl_va, dl_te, experiment=None, **cfg)
    else:
        class T(Trainer):
            save_result = _no_save
            test = _safe_test
        if prot_mode == "real" and drug_mode == "blind":
            model = ProtOnlyNet(cfg).to(device)
        elif drug_mode == "real" and prot_mode == "blind":
            model = DrugOnlyNet(cfg).to(device)
        else:
            model = DrugBAN(**cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.SOLVER.LR)
        trainer = T(model, opt, device, dl_tr, dl_va, dl_te, opt_da=None, discriminator=None, experiment=None, **cfg)
    t0 = time.time()
    trainer.train()
    best = trainer.best_model.eval()
    if kind == "hatinh":
        best.protein.table = State.esm_table
    curves = {"val_auroc": [float(x) for x in trainer.val_auroc_epoch], "val_loss": [float(x) for x in trainer.val_loss_epoch],
              "train_loss": [float(x) for x in trainer.train_loss_epoch], "best_epoch": int(trainer.best_epoch),
              "n_params": int(sum(p.numel() for p in model.parameters())), "train_seconds": time.time() - t0}
    del trainer, model, opt
    return best, curves


@torch.no_grad()
def predict(model, kind, smiles, prots, drug_mode="real", prot_mode="real", bs=256):
    ds = ProbeDS(smiles, prots, np.zeros(len(smiles), dtype=np.int64), kind, False, drug_mode, prot_mode)
    out = []
    model.eval()
    for v_d, v_p, _ in make_loader(ds, kind, bs, False):
        score = model(v_d.to(device), v_p.to(device))[3]
        out.append(torch.sigmoid(score.reshape(-1).float()).cpu().numpy())
    return np.concatenate(out)


def intra_group_auroc(df, probs, key):
    """Mean AUROC within each group `key` (protein or drug) that has >=2 rows and both classes."""
    d = pd.DataFrame({"g": df[key].values, "y": df.Y.values, "s": probs})
    aucs, rows = [], 0
    for _, x in d.groupby("g"):
        if len(x) >= 2 and x.y.nunique() == 2:
            aucs.append(roc_auc_score(x.y, x.s))
            rows += len(x)
    return {"auroc": float(np.mean(aucs)) if aucs else float("nan"), "n_groups": len(aucs), "frac_rows": rows / max(len(d), 1)}


def evaluate(model, kind, df, drug_mode="real", prot_mode="real", do_perm=True):
    df = df.reset_index(drop=True)
    y, S, P = df.Y.values, df.SMILES.values, df.Protein.values
    pr = predict(model, kind, S, P, drug_mode, prot_mode)
    m = {"n": len(df), "pos_rate": float(y.mean()), "auroc": safe_auc(y, pr), "auprc": safe_ap(y, pr), "loss": bce(y, pr),
         "intra_protein": intra_group_auroc(df, pr, "Protein"), "intra_drug": intra_group_auroc(df, pr, "SMILES")}
    if do_perm:
        dp, pp = [], []
        for k in range(N_PERM):
            perm = np.random.RandomState(PERM_SEED0 + k).permutation(len(df))
            dp.append(safe_auc(y, predict(model, kind, S[perm], P, drug_mode, prot_mode)))    # drug shuffled
            pp.append(safe_auc(y, predict(model, kind, S, P[perm], drug_mode, prot_mode)))    # protein shuffled
        m["auroc_drug_shuffled"], m["auroc_drug_shuffled_std"] = float(np.mean(dp)), float(np.std(dp))
        m["auroc_prot_shuffled"], m["auroc_prot_shuffled_std"] = float(np.mean(pp)), float(np.std(pp))
        m["pure_interaction_gain"] = m["auroc"] - max(m["auroc_drug_shuffled"], m["auroc_prot_shuffled"])
    return m


def fmt(m):
    s = f"AUROC {m['auroc']:.4f} AUPRC {m['auprc']:.4f} loss {m['loss']:.4f} intraP {m['intra_protein']['auroc']:.4f}"
    if "pure_interaction_gain" in m:
        s += f" | d_shuf {m['auroc_drug_shuffled']:.4f} p_shuf {m['auroc_prot_shuffled']:.4f} gain {m['pure_interaction_gain']:+.4f}"
    return s


# ============================================================================ run bookkeeping
class Results:
    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}
        self.d.setdefault("runs", {})
        self.d.setdefault("meta", {})

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, indent=1, default=jdefault)
        os.replace(tmp, self.path)


def do_run(R, name, kind, tr, va, te, args, evals, drug_mode="real", prot_mode="real", split_stats=None, do_perm=True):
    """evals: {label: DataFrame}; each is evaluated with the best-val model."""
    if name in R.d["runs"] and not args.force:
        print(f"[skip] {name} (cached)")
        return
    print(f"\n===== {name}  ({kind}, drug={drug_mode}, prot={prot_mode}; train {len(tr)} / val {len(va)} / test {len(te)}) =====", flush=True)
    model, curves = train_model(kind, tr, va, te, args.epochs, args.seed, drug_mode, prot_mode)
    metrics = {}
    blind = drug_mode == "blind" or prot_mode == "blind"
    for lab, df in evals.items():
        metrics[lab] = evaluate(model, kind, df, drug_mode, prot_mode, do_perm and not blind)
        print(f"  [{name}:{lab}] {fmt(metrics[lab])}", flush=True)
    R.d["runs"][name] = {"kind": kind, "drug_mode": drug_mode, "prot_mode": prot_mode, "epochs": args.epochs, "seed": args.seed,
                         "split_stats": split_stats or {}, "curves": curves, "metrics": metrics}
    R.save()
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================================ splits
def rd(*p):
    return pd.read_csv(os.path.join(DATA, *p))


def semi_cold_split(full, key, seed):
    """Split *unique values of `key`* 80/10/10 (disjoint). Returns train/val/test DataFrames."""
    u = np.array(sorted(full[key].unique()))
    u = u[np.random.RandomState(seed).permutation(len(u))]
    n1, n2 = int(0.8 * len(u)), int(0.9 * len(u))
    sets = [set(u[:n1]), set(u[n1:n2]), set(u[n2:])]
    return [full[full[key].isin(s)].reset_index(drop=True) for s in sets]


def build_semi_cold(full, mode, seed):
    """mode 'unseen_prot': (P1,D)->(P2,D); filter val/test to Seen-Drug.  'unseen_drug': (P,D1)->(P,D2); filter to Seen-Protein."""
    key, other = ("Protein", "SMILES") if mode == "unseen_prot" else ("SMILES", "Protein")
    tr, va, te = semi_cold_split(full, key, seed)
    seen = set(tr[other])
    va_f, te_f = va[va[other].isin(seen)].reset_index(drop=True), te[te[other].isin(seen)].reset_index(drop=True)
    assert not (set(tr[key]) & set(te[key])) and not (set(tr[key]) & set(va[key]))
    st = {"mode": mode, "split_key": key, "seed": seed,
          "n_unique_train": int(tr[key].nunique()), "n_unique_val": int(va[key].nunique()), "n_unique_test": int(te[key].nunique()),
          "rows": {"train": len(tr), "val_all": len(va), "val_filtered": len(va_f), "test_all": len(te), "test_filtered": len(te_f)},
          "pos_rate": {"train": float(tr.Y.mean()), "test_all": float(te.Y.mean()), "test_filtered": float(te_f.Y.mean())},
          "frac_test_rows_other_seen": len(te_f) / len(te), "overlap_key_train_test": 0}
    return tr, va_f, te, te_f, st


# ============================================================================ probes
def probe_A(R, args):
    tr, va, te = (rd("bindingdb", "random", f"{s}.csv") for s in ("train", "val", "test"))
    st = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}}
    for name, dm, pm in (("A_DrugBAN_Full", "real", "real"), ("A_DrugBAN_ProtOnly", "blind", "real"),
                         ("A_DrugBAN_DrugOnly", "real", "blind")):
        do_run(R, name, "drugban", tr, va, te, args, {"all": te}, dm, pm, st)


def probe_B(R, args):
    full = rd("bindingdb", "full.csv")[["SMILES", "Protein", "Y"]]
    for mode in ("unseen_prot", "unseen_drug"):
        tr, va_f, te, te_f, st = build_semi_cold(full, mode, args.seed)
        print(f"\n[split:{mode}] {json.dumps(st)}")
        tag = "UnseenP" if mode == "unseen_prot" else "UnseenD"
        for kind, kn in (("drugban", "DrugBAN"), ("hatinh", "HaTinh")):
            do_run(R, f"B_{kn}_{tag}", kind, tr, va_f, te_f, args, {"all": te, "filtered": te_f}, split_stats=st)


def probe_X(R, args):
    tr, va, te = (rd("bindingdb", "random", f"{s}.csv") for s in ("train", "val", "test"))
    do_run(R, "X_HaTinh_random", "hatinh", tr, va, te, args, {"all": te})
    src, tgt = rd("bindingdb", "cluster", "source_train.csv"), rd("bindingdb", "cluster", "target_test.csv")
    st = {"protocol": "repo cluster protocol: train=source_train, val=test=target_test (checkpoint picked on target_test)"}
    for kind, kn in (("drugban", "DrugBAN"), ("hatinh", "HaTinh")):
        do_run(R, f"X_{kn}_cluster", kind, src, tgt, tgt, args, {"all": tgt}, split_stats=st)


# ============================================================================ figure
def plot(R, fig_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    runs = R.d["runs"]
    BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
    nan = float("nan")

    def g(name, lab, *path):
        try:
            m = runs[name]["metrics"][lab]
            for p in path:
                m = m[p]
            return m
        except KeyError:
            return nan

    fig = plt.figure(figsize=(19, 5.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.1, 1.0], hspace=0.12, wspace=0.28, left=0.06, right=0.985, top=0.88, bottom=0.12)

    # ---- Panel A
    ax = fig.add_subplot(gs[:, 0])
    emp = next((a["protein_only"]["auroc"] for a in R.d.get("audit", []) if a["name"] == "bindingdb/random"), nan)
    items = [("Empirical Prot-Only\n(smoothed train marginal)", emp, GREY),
             ("DrugBAN Prot-Only\n(drug-blind)", g("A_DrugBAN_ProtOnly", "all", "auroc"), ORANGE),
             ("DrugBAN Drug-Only\n(protein-blind)", g("A_DrugBAN_DrugOnly", "all", "auroc"), ORANGE),
             ("DrugBAN Full", g("A_DrugBAN_Full", "all", "auroc"), BLUE),
             ("Full, Drug-Shuffled\n(protein-marginal reliance)", g("A_DrugBAN_Full", "all", "auroc_drug_shuffled"), VERM),
             ("Full, Prot-Shuffled\n(drug-marginal reliance)", g("A_DrugBAN_Full", "all", "auroc_prot_shuffled"), VERM),
             ("Full, Intra-Protein AUROC\n(immune to protein shortcut)", g("A_DrugBAN_Full", "all", "intra_protein", "auroc"), GREEN)]
    ypos = np.arange(len(items))[::-1]
    for y, (lab, v, c) in zip(ypos, items):
        ax.barh(y, 0 if np.isnan(v) else v, color=c, height=0.62)
        ax.text((0 if np.isnan(v) else v) + 0.01, y, "n/a" if np.isnan(v) else f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(ypos)
    ax.set_yticklabels([i[0] for i in items], fontsize=8)
    ax.axvline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Test AUROC (BindingDB, random split)")
    ax.set_title("A  Unimodal shortcut ceiling", loc="left", fontweight="bold")

    # ---- Panel B
    ax = fig.add_subplot(gs[:, 1])
    cells = [("Seen-D / Seen-P\n(random)", ("A_DrugBAN_Full", "all"), ("X_HaTinh_random", "all")),
             ("Unseen-D / Seen-P\n(P, D1)->(P, D2)", ("B_DrugBAN_UnseenD", "filtered"), ("B_HaTinh_UnseenD", "filtered")),
             ("Seen-D / Unseen-P\n(P1, D)->(P2, D)", ("B_DrugBAN_UnseenP", "filtered"), ("B_HaTinh_UnseenP", "filtered")),
             ("Unseen-D / Unseen-P\n[cluster]", ("X_DrugBAN_cluster", "all"), ("X_HaTinh_cluster", "all"))]
    # Known baselines, used (and labelled "(ref)") only when the corresponding run is missing, e.g. stage X skipped.
    REF = {0: (0.9631, 0.9631), 3: (0.575, 0.6652)}      # cell index -> (DrugBAN, HaTinh v2.0)
    w, x = 0.38, np.arange(len(cells))
    for off, j, col, lab in ((-w / 2, 1, BLUE, "DrugBAN"), (w / 2, 2, ORANGE, "HaTinh v2.0 (ESM-2)")):
        vals, is_ref = [], []
        for ci, c in enumerate(cells):
            v = g(c[j][0], c[j][1], "auroc")
            r = np.isnan(v) and ci in REF
            vals.append(REF[ci][j - 1] if r else v)
            is_ref.append(r)
        bars = ax.bar(x + off, [0 if np.isnan(v) else v for v in vals], w, color=col, label=lab)
        for b, r in zip(bars, is_ref):
            if r:
                b.set_alpha(0.55)
                b.set_hatch("//")
                b.set_edgecolor("white")
        for xi, v, r in zip(x + off, vals, is_ref):
            txt = "n/a" if np.isnan(v) else (f"{v:.3f}\n(ref)" if r else f"{v:.3f}")
            ax.text(xi, (0 if np.isnan(v) else v) + 0.012, txt, ha="center", fontsize=8.5)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cells], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test AUROC (BindingDB)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    ax.set_title("B  Semi-cold generalization matrix", loc="left", fontweight="bold")

    # ---- Panel C
    ax1, ax2 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2], sharex=None)
    series = [("B_DrugBAN_UnseenP", BLUE, "-"), ("B_HaTinh_UnseenP", ORANGE, "-"),
              ("B_DrugBAN_UnseenD", BLUE, "--"), ("B_HaTinh_UnseenD", ORANGE, "--")]
    for n, c, ls in series:
        if n in runs:
            cv = runs[n]["curves"]
            e = np.arange(1, len(cv["val_auroc"]) + 1)
            ax1.plot(e, cv["val_auroc"], color=c, ls=ls, lw=1.8)
            ax2.plot(e, cv["val_loss"], color=c, ls=ls, lw=1.8)
    ax1.set_ylabel("Val AUROC")
    ax2.set_ylabel("Val loss (BCE)")
    ax2.set_xlabel("Epoch")
    ax1.tick_params(labelbottom=False)
    ax1.set_title("C  Validation curves", loc="left", fontweight="bold")
    ax1.legend(handles=[Line2D([], [], color=BLUE, lw=2, label="DrugBAN"), Line2D([], [], color=ORANGE, lw=2, label="HaTinh v2.0"),
                        Line2D([], [], color="k", ls="-", lw=2, label="Unseen-P (Seen-D)"),
                        Line2D([], [], color="k", ls="--", lw=2, label="Unseen-D (Seen-P)")],
               frameon=False, fontsize=8, loc="best", ncol=2)
    fig.suptitle("feedback.png shortcut audit — BindingDB", x=0.06, ha="left", fontsize=12, fontweight="bold")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"[plot] saved {fig_path}")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="result/feedback_probe")
    ap.add_argument("--fig-path", default="research_rounds/round_1/figures/feedback_shortcut_audit.png")
    ap.add_argument("--stages", default="audit,A,B,X,plot")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="recompute runs already stored in probe_results.json")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    os.makedirs(args.out_dir, exist_ok=True)
    R = Results(os.path.join(args.out_dir, "probe_results.json"))
    R.d["meta"] = {"epochs": args.epochs, "batch_size": 64, "lr": 5e-5, "seed": args.seed, "deterministic": False,
                   "n_permutations": N_PERM, "esm_cache": os.environ["ESM_CACHE"], "smoothing": "m-estimate a=1 toward train prior"}
    if "audit" in stages:
        R.d["audit"] = run_audit()
        R.save()
    if stages & {"A", "B", "X"}:
        if "B" in stages or "X" in stages:
            csvs = [os.path.join(DATA, "bindingdb", p) for p in ("full.csv", "random/train.csv", "random/val.csv", "random/test.csv",
                                                                  "cluster/source_train.csv", "cluster/target_test.csv")]
            build_esm(csvs)
        if "A" in stages:
            probe_A(R, args)
        if "B" in stages:
            probe_B(R, args)
        if "X" in stages:
            probe_X(R, args)
    if "plot" in stages:
        plot(R, args.fig_path)
    print(f"[done] results -> {R.path}")


if __name__ == "__main__":
    main()
