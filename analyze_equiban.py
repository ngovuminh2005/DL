"""Publication figures for EquiBAN Round 1 (300-DPI PNGs).

Example:
  python analyze_equiban.py --out-dir research_rounds/round_1/figures \
      --equiban result/EquiBAN-v1.0_biosnap_random_seed42_X \
      --ablation A1=result/..A1.. A2=result/..A2.. A3=result/EquiBAN-v1.0_biosnap_random_seed42_X \
      --curves results/curves_biosnap.json --ht-key v2.0 \
      --bindingdb-dir result/EquiBAN-v1.0_bindingdb_random_seed42_Y --bindingdb-test datasets/bindingdb/random/test.csv

Inputs per run directory: metrics_extended.json, test_diagnostics.npz (rows follow the test CSV order).
Panels whose inputs are missing are skipped with a note rather than failing.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3 (light surface)
INK, INK2, GRID = "#191919", "#666666", "#efefef"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})


def load_run(path):
    with open(os.path.join(path, "metrics_extended.json")) as f:
        m = json.load(f)
    d = dict(np.load(os.path.join(path, "test_diagnostics.npz")))
    return m, d


def _panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=INK)


def _note(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color=INK2)
    ax.set_axis_off()


# ----------------------------------------------------------------------------- diag 1
def fig_diag1(diag, out):
    n, L = diag["n_atoms"].astype(float), diag["prot_len"].astype(float)
    y, fn, g, eff = diag["y_true"], diag["f_norm"], diag["gamma"].mean(1), diag["eff_pocket_len"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    # (a) intensiveness: ||f|| vs N*L
    nl = n * L
    ok = np.isfinite(fn)
    if ok.any():
        rho = spearmanr(nl[ok], fn[ok])[0]
        ax[0].scatter(nl[ok], fn[ok], s=5, alpha=0.25, color=BLUE, linewidths=0, rasterized=True)
        edges = np.quantile(nl[ok], np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(nl[ok], edges[1:-1]), 0, 9)
        ax[0].plot([np.median(nl[ok][idx == b]) for b in range(10)], [np.median(fn[ok][idx == b]) for b in range(10)],
                   color=INK, lw=2, label="decile median")
        ax[0].set_xscale("log")
        ax[0].set_xlabel("$N_b \\cdot L_b$ (atoms $\\times$ residues)")
        ax[0].set_ylabel("$\\|f_b\\|_2$")
        ax[0].legend(loc="upper right")
        _panel_title(ax[0], f"Intensive readout (Spearman $\\rho$ = {rho:.2f})")
    else:
        _note(ax[0], "no f_norm (run uses ban_ln)")
    # (b) bound occupancy by label
    if np.isfinite(g).any():
        data = [g[y == 0], g[y == 1]]
        bp = ax[1].boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": INK, "lw": 2})
        for patch, c in zip(bp["boxes"], (ORANGE, BLUE)):
            patch.set(facecolor=c, alpha=0.8, edgecolor=c)
        ax[1].set_xticks([1, 2], [f"y = 0 (n={len(data[0])})", f"y = 1 (n={len(data[1])})"])
        ax[1].set_ylabel("bound occupancy $\\gamma_b$ (mean over heads)")
        _panel_title(ax[1], "Solvent sink separates binders")
    else:
        _note(ax[1], "no gamma (run uses ban_ln)")
    # (c) effective pocket length by protein-length quartile
    if np.isfinite(eff).any():
        q = np.quantile(L, [0.25, 0.5, 0.75])
        grp = np.digitize(L, q)
        data = [eff[grp == k] for k in range(4)]
        bp = ax[2].boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": INK, "lw": 2})
        for patch in bp["boxes"]:
            patch.set(facecolor=AQUA, alpha=0.8, edgecolor=AQUA)
        ax[2].set_xticks(range(1, 5), [f"Q{k + 1}\n$\\leq${int(v)}" if k < 3 else f"Q4\n>{int(q[-1])}"
                                      for k, v in enumerate(list(q) + [0])])
        ax[2].set_xlabel("protein length quartile")
        ax[2].set_ylabel("effective pocket size $L_{eff}$")
        _panel_title(ax[2], "Pocket size vs. protein length")
    else:
        _note(ax[2], "no eff_pocket_len (run uses ban_ln)")
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- diag 2
def fig_diag2(runs, curves, ht_key, out):
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    panels = [("val_auroc", "validation AUROC"), ("val_loss", "validation loss (BCE)"),
              ("val_rms_logit", "RMS logit"), ("val_ece", "ECE (15 bins)")]
    colors = [BLUE, AQUA, ORANGE]
    ht = curves.get(ht_key) if curves else None
    for a, (key, label) in zip(ax.ravel(), panels):
        if ht is not None and key in ht:
            a.plot(range(1, len(ht[key]) + 1), ht[key], color=INK2, lw=2, ls="--", label=f"HT {ht_key}")
        for (name, m), c in zip(runs.items(), colors):
            h = m["history"][key]
            if any(v is not None for v in h):
                a.plot(range(1, len(h) + 1), h, color=c, lw=2, label=name)
        a.set_ylabel(label)
        _panel_title(a, label)
    for a in ax[1]:
        a.set_xlabel("epoch")
    ax[0, 0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- diag 3
def congeneric_stats(df, prob, min_ligands=10, sim_thr=0.7):
    """Same-target statistics on one test CSV (rows aligned with `prob`).

    Returns per-target AUROCs (targets with >= min_ligands and both classes) and activity-cliff pair accuracy:
    pairs of ligands for the same target with Morgan-Tanimoto >= sim_thr and opposite labels, scored correct when
    the active gets the higher probability.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    y = df["Y"].values
    aurocs, hits, total = [], 0, 0
    for _, idx in df.groupby("Protein").indices.items():
        if len(idx) < min_ligands or len(set(y[idx])) < 2:
            continue
        aurocs.append(roc_auc_score(y[idx], prob[idx]))
        fps = []
        for i in idx:
            mol = Chem.MolFromSmiles(df["SMILES"].values[i])
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) if mol is not None else None)
        for a in range(len(idx)):
            if fps[a] is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fps[a], [f for f in fps[a + 1:] if f is not None])
            rest = [b for b in range(a + 1, len(idx)) if fps[b] is not None]
            for b, s in zip(rest, sims):
                if s >= sim_thr and y[idx[a]] != y[idx[b]]:
                    pos, neg = (idx[a], idx[b]) if y[idx[a]] == 1 else (idx[b], idx[a])
                    hits += prob[pos] > prob[neg] + 0.5 * (prob[pos] == prob[neg])
                    total += 1
    return np.array(aurocs), (hits / total if total else float("nan")), total


def fig_diag3(ablation, bdb_runs, bdb_test, out):
    import pandas as pd
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    names = list(ablation)
    x = np.arange(len(names))
    for off, key, label, c in ((-0.2, "auroc", "AUROC", BLUE), (0.2, "auprc", "AUPRC", ORANGE)):
        vals = [ablation[n]["test_metrics"][key] for n in names]
        ax[0].bar(x + off, vals, 0.36, color=c, label=label)
        for xi, v in zip(x + off, vals):
            ax[0].text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    lo = min(ablation[n]["test_metrics"][k] for n in names for k in ("auroc", "auprc"))
    ax[0].set_ylim(max(0.0, lo - 0.05), 1.0)
    ax[0].set_xticks(x, names)
    ax[0].legend(loc="upper left", ncol=2)
    ax[0].set_ylabel("test metric at best-val epoch")
    _panel_title(ax[0], "Cumulative ablation (truncated axis)")
    if bdb_runs and bdb_test:
        df = pd.read_csv(bdb_test)
        stats = {}
        for name, d in bdb_runs.items():
            stats[name] = congeneric_stats(df, d["y_prob"])
        colors = [BLUE, AQUA, ORANGE]
        bp = ax[1].boxplot([s[0] for s in stats.values()], widths=0.5, patch_artist=True, showfliers=False,
                           medianprops={"color": INK, "lw": 2})
        for patch, c in zip(bp["boxes"], colors):
            patch.set(facecolor=c, alpha=0.8, edgecolor=c)
        ax[1].set_xticks(range(1, len(stats) + 1), [f"{k}\n(n={len(v[0])} targets)" for k, v in stats.items()])
        ax[1].set_ylabel("per-target AUROC")
        _panel_title(ax[1], "Same-target AUROC (BindingDB)")
        vals = [s[1] for s in stats.values()]
        ax[2].bar(range(len(stats)), np.nan_to_num(vals), 0.5, color=colors[:len(stats)])
        for i, (v, s) in enumerate(zip(vals, stats.values())):
            label = f"{v:.3f}\n(n={s[2]} pairs)" if s[2] else "no qualifying\npairs"
            ax[2].text(i, (v if s[2] else 0.0) + 0.01, label, ha="center", fontsize=7)
        ax[2].set_xticks(range(len(stats)), list(stats))
        ax[2].set_ylim(0, 1.1)
        ax[2].axhline(0.5, color=INK2, lw=1, ls="--")
        ax[2].set_ylabel("cliff-pair ranking accuracy")
        _panel_title(ax[2], "Congeneric cliffs (Tanimoto $\\geq$ 0.7, opposite labels)")
    else:
        _note(ax[1], "no BindingDB run / test csv given")
        _note(ax[2], "no BindingDB run / test csv given")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--equiban", required=True, help="full EquiBAN (A3) run dir, used for diag1 / diag2")
    ap.add_argument("--ablation", nargs="*", help="LABEL=run_dir pairs for the ablation bars, e.g. A1=... A2=... A3=...")
    ap.add_argument("--curves", default="results/curves_biosnap.json", help="HT baseline curves json")
    ap.add_argument("--ht-key", default="v2.0")
    ap.add_argument("--bindingdb-dir", nargs="*", help="LABEL=run_dir pairs of BindingDB random runs")
    ap.add_argument("--bindingdb-test", default="datasets/bindingdb/random/test.csv")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    main_m, main_d = load_run(args.equiban)
    curves = json.load(open(args.curves)) if args.curves and os.path.exists(args.curves) else None
    fig_diag1(main_d, os.path.join(args.out_dir, "diag1_intensiveness_and_solvent_sink.png"))
    fig_diag2({"EquiBAN": main_m}, curves, args.ht_key,
              os.path.join(args.out_dir, "diag2_calibration_and_stability_curves.png"))
    abl = {k: load_run(v)[0] for k, v in parse_kv(args.ablation).items()} or {"A3": main_m}
    bdb = {k: load_run(v)[1] for k, v in parse_kv(args.bindingdb_dir).items()}
    fig_diag3(abl, bdb, args.bindingdb_test if bdb else None,
              os.path.join(args.out_dir, "diag3_ablation_and_congeneric_cliffs.png"))
    print(f"wrote 3 figures to {args.out_dir}")


if __name__ == "__main__":
    main()
