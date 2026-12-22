# Interim Research Diagnostic: Marginal Shortcut Pathology (`feedback.png`) & Observed Server Model Behavior

**Timestamp**: 2026-12-22 12:34 UTC  
**Scope**: Empirical verification of the shortcut hypothesis in `feedback.png` across all DTI benchmarks, paired with quantitative training/validation/diagnostic observations of the models trained on this H100 server so far (`EquiBAN A3` completed on `BioSNAP random`, live mid-run on `BindingDB random`, plus `feedback_probe.py` audit).

![Interim Shortcut Audit & Model Behavior](figures/interim_biosnap_behavior.png)

---

## 1. Confirmed Root Problem (`feedback.png`): Severe Unimodal Marginal Shortcuts in DTI Benchmarks

A zero-ML empirical lookup audit (fitting smoothed training positive rates $\hat{p}_{\text{prot}}(p)$, $\hat{p}_{\text{drug}}(d)$, and non-interactive additive log-odds $\text{logit}\,\hat{p}_{\text{prot}}(p) + \text{logit}\,\hat{p}_{\text{drug}}(d)$ strictly on `train.csv` and scoring `test.csv`) **confirms `feedback.png` to the second decimal place**:

| Dataset & Split | Protein-Only AUROC *(0 ML, Drug ignored!)* | Protein-Only AUPRC | Drug-Only AUROC | Additive D+P AUROC *(0 interaction!)* | Pure `0/1` Proteins in Train | Pure `0/1` Drugs in Train |
|---|---:|---:|---:|---:|---:|---:|
| **BindingDB random** | **0.9031** | **0.8705** | 0.3675 | 0.8515 | **64.8%** | 36.0% |
| **BioSNAP random** | **0.8099** | **0.8377** | 0.6525 | **0.8234** | 17.5% | 27.9% |
| **Human random** | **0.9078** | **0.8795** | **0.9307** | **0.9878** | **88.1%** | **99.5%** |
| **BindingDB cluster** (`src → tgt_test`) | 0.5000 | 0.4643 | 0.5000 | 0.5000 | **66.9%** *(824/1231)* | **65.3%** *(4885/7476)* |
| **BioSNAP cluster** (`src → tgt_test`) | 0.5000 | 0.5017 | 0.5000 | 0.5000 | 30.6% *(392/1279)* | 35.3% *(897/2541)* |

### Core Causal Mechanism Explaining DrugBAN & HaTinh v2.0 Failure Modes
1. **Why in-domain (`random`) looks artificially solved (`0.96` BindingDB / `0.99` Human)**:
   - On **BindingDB random**, `86.4%` of test proteins appear in train and **64.8% of training proteins are 100% pure-positive or pure-negative**. Ignoring the drug completely already gives **0.9031 AUROC**.
   - On **Human random**, additive unimodal marginals alone reach **0.9878 AUROC** without modeling a single atom–residue interaction.
2. **Why `BindingDB cluster` collapses catastrophically (ep 1 in DrugBAN, ep 10 in HT v2.0) while `BioSNAP cluster` partially survives**:
   - In `BindingDB cluster source_train`, **66.9%** of proteins and **65.3%** of drugs are pure `0/1` (**more than 2× as skewed** as `BioSNAP cluster`'s `30.6%` pure proteins!).
   - Under standard i.i.d. pairwise BCE, SGD immediately follows the steepest shortcut gradient $f(d, p) \approx g_P(p) + g_D(d)$ rather than learning true biophysical interaction physics $h_{\text{int}}(d, p)$.
   - Adding frozen **ESM-2** (`HT v2.0`) makes memorizing protein/subfamily label priors *even easier* on `source_train`, explaining why `HT v2.0` peaks at epoch 10 (`0.6664`) on `BindingDB cluster` and then collapses to `0.6033` by epoch 100 as source-protein memorization takes over!

---

## 2. Observed Behavior of Models Trained on This Server So Far

### 2.1 `EquiBAN A3` on `BioSNAP random` (Completed — 100 Epochs, `seed=42`, `LR=5e-5`, `1,047,978` Params, `0` BatchNorm)

| Method | AUROC | AUPRC | Accuracy | F1 | Sensitivity | Specificity | Precision | Test Loss | Best Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DrugBAN (repro) | 0.9091 | 0.9126 | 0.8389 | – | – | – | – | 0.7399 | 89 |
| HaTinh v2.0 | **0.9288** | 0.9272 | 0.8667 | – | – | – | – | 0.6264 | 61 |
| **EquiBAN A3 (R1)** | 0.9281 | **0.9293** | **0.8671** | **0.8663** | **0.8729** | **0.8614** | **0.8715** | **0.3977** | 29 |
| *EquiBAN A3 (Ep 100)* | *0.9217* | *0.9099* | *0.8640 (p=0.5)* | *0.8672 (p=0.5)* | – | – | – | *0.4420* | *100* |

#### Epoch-by-Epoch Trajectory (`EquiBAN A3`, `BioSNAP random`)
| Epoch | Train Loss | Val Loss | Val AUROC | Val AUPRC | Val ECE₁₅ | RMS Logit | Scale $s$ | $\bar{\mu}_{\text{solv}}$ | $\bar{\tau}$ | $\gamma_{\text{pos}}$ | $\gamma_{\text{neg}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6318 | 0.5688 | 0.7612 | 0.7954 | 0.0377 | 1.113 | 5.005 | 0.500 | 8.00 | 0.430 | 0.398 |
| 5 | 0.4776 | 0.4495 | 0.8705 | 0.8847 | 0.0327 | 2.039 | 5.053 | 0.500 | 8.06 | 0.404 | 0.335 |
| 10 | 0.3802 | 0.3949 | 0.9081 | 0.9172 | 0.0462 | 2.510 | 5.127 | 0.500 | 8.16 | 0.406 | 0.341 |
| 15 | 0.3104 | **0.3785** | 0.9221 | 0.9276 | 0.0545 | 2.842 | 5.205 | 0.500 | 8.24 | 0.404 | 0.340 |
| 25 | 0.2285 | 0.3880 | 0.9288 | **0.9316** | 0.0763 | 3.313 | 5.342 | 0.501 | 8.37 | 0.408 | 0.351 |
| **29** | 0.2045 | 0.3956 | **0.9295** | 0.9304 | 0.0820 | 3.423 | 5.379 | 0.501 | 8.42 | 0.413 | 0.356 |
| 45 | 0.1619 | 0.4277 | 0.9264 | 0.9234 | 0.0977 | 3.552 | 5.430 | 0.501 | 8.56 | 0.425 | 0.368 |
| 60 | 0.1411 | 0.4478 | 0.9224 | 0.9173 | 0.1023 | 3.560 | 5.445 | 0.502 | 8.61 | 0.426 | 0.371 |
| 100 | **0.1281** | 0.4536 | 0.9235 | 0.9190 | 0.1013 | 3.551 | 5.451 | 0.502 | 8.64 | 0.420 | 0.369 |

#### Deep Diagnostic Audit of `EquiBAN A3` (`BioSNAP random`)
1. **What Worked Brilliantly (Architectural & Calibration Claims Verified)**:
   - **Calibration / Logit-Norm Bound**: `Test Loss` dropped **−36.5% vs HT v2.0** (`0.6264 → 0.3977`) and **−46.3% vs DrugBAN** (`0.7399 → 0.3977`). `Val Loss` never exploded (saturating cleanly at `0.4536` at epoch 100 vs `0.7125` in HT v2.0), with RMS logit stabilized at `3.55`.
   - **Exact Size Invariance**: `Spearman(||f||, N·L) = 0.0546`, `Spearman(|logit|, N·L) = 0.0692`; mean `||f||` stays nearly flat from short proteins `[0, 300)` (`5.49`) to very long proteins `[900, 1200)` (`5.58`).
   - **Spontaneous Bound-Occupancy Separation**: $\gamma_{\text{pos}} = 0.4180 \pm 0.1202 > \gamma_{\text{neg}} = 0.3583 \pm 0.1314$ (`+0.0597` gap without any pocket supervision).
2. **Three Concrete Failure Modes Exposed by Internal Diagnostics**:
   - **Failure Mode A — Residual Protein-Marginal Shortcut Under i.i.d. BCE**:
     - Overall AUROC = `0.9281`, `Intra-Drug AUROC` = **`0.9153`** (`n=732` mixed drugs), but **`Intra-Protein AUROC`** (zero protein-shortcut!) drops by **`−0.089` to `0.8390`** (`n=645` mixed proteins).
     - **`Counter-Marginal Accuracy`** (927 test pairs where the true label *opposes* the training protein's majority label) collapses from `86.71%` down to **`60.73%`**.
     - `Spearman(logit, emp_prot_rate) = 0.6592` vs `Spearman(logit, emp_drug_rate) = 0.2538`.
   - **Failure Mode B — Frozen Thermodynamic Scalars & Diffuse Attention (`L_eff ≈ 49.4%`)**:
     - Over 100 epochs at `LR=5e-5`, $\bar{\mu}_{\text{solv}}$ moved only `0.500 → 0.502` and $\bar{\tau}$ moved only `8.00 → 8.64`.
     - Consequently, attention remained diffuse over **~49.4% of the protein sequence** (median `L_eff = 223.7` / `480` residues; `425.1` on `[900, 1200)` proteins) rather than localizing to a 15–30 residue pocket—making it easy for attention to act as a global protein-identity readout!
   - **Failure Mode C — Early Memorization of `EquiDrugGNN` (Peak at Epoch 29)**:
     - `train_loss` collapsed to `0.1281` (nearly touching the theoretical minimum $H(0.025) = 0.1169$ for $\varepsilon=0.05$), while `val_auroc` peaked at epoch 29 (`0.9295`) and slipped by `−0.006` through epoch 100. Notably, `EquiDrugGNN` (`507K` params) currently has **zero attention dropout and zero residual dropout** on `h = h + msg + out`, and `GrandCanonicalBAN` has zero dropout on `f`.

---

### 2.2 `EquiBAN A3` on `BindingDB random` (Live Mid-Run Snapshot — Epoch 42/100)
- **Observed Trajectory So Far**:
  - Ep 4: `val_loss 0.4250`, `val_auroc 0.8795`, `val_auprc 0.8412`
  - Ep 22: `val_loss 0.2698`, `val_auroc 0.9560`, `val_auprc 0.9412`
  - **Ep 36 (current peak)**: **`val_loss 0.2597`** (far better calibrated than HT v2.0's `0.3437`!), `val_auroc 0.9597`, `val_auprc 0.9440`
  - Ep 37–42: drifting slightly down (`val_auroc 0.9597 → 0.9585`, `val_auprc 0.9440 → 0.9397`, `val_loss 0.2597 → 0.2620`)
- **Early Warning Signal**: Mirrors the exact same early-epoch saturation pattern as `BioSNAP random`! `EquiBAN A3` drastically improves calibration (`val_loss 0.2597` vs `0.3437`), **but** is peaking early (~ep 36) at `~0.9597` val AUROC (currently below `DrugBAN`/`HT v2.0`'s `0.9631` / `0.9664` val peak!). We will inspect its finished `test_diagnostics.npz` (especially `Intra-Protein AUROC` vs `Overall AUROC`!) as well as `BioSNAP cluster` and `BindingDB cluster` once the suite completes.

---

### 2.3 Active GPU Jobs & Next Steps
1. **`task-166` (Running)**: Finishing `EquiBAN A3` on `BindingDB random` (~ep 42/100), followed sequentially by `BioSNAP cluster` and `BindingDB cluster` (`seed=42`, `LR=5e-5`, `100` epochs).
2. **`task-195` (`feedback_probe.py`, Running on ~2.5 GB VRAM)**: Completing neural **Probe A** (`DrugBAN` Full vs Protein-Only vs Drug-Only + 5× Modality Permutation Probe on `BindingDB random`) and **Probe B** (exact `feedback.png` 2×2 Semi-Cold Matrix: `Unseen-Protein / Seen-Drug` vs `Unseen-Drug / Seen-Protein` for both `DrugBAN` and `HaTinh v2.0`).
3. **Round 2 Research Direction (Synthesis)**:
   - Round 1 (`EquiBAN`) already demonstrated how to solve **size invariance & logit calibration** (`Test Loss` slashed by 37–46%).
   - Once Round 1 + `feedback_probe.py` finish, **Fresh Critic #2 (`Gemini Carbon (High)`)** will audit every metric, loss curve, and shortcut breakdown so **Round 2** directly resolves both:
     1. **The `feedback.png` Marginal Shortcut Pathology** (preventing $g_P(p) + g_D(d)$ memorization so `Intra-Protein AUROC`, `Counter-Marginal Accuracy`, and `BindingDB/BioSNAP cluster` surge cleanly), and
     2. **Round 1's Optimization & Localization Bottlenecks** (unfreezing $\mu_{\text{solv}}, \tau$ learning dynamics for true pocket sparsity $L_{\text{eff}} \ll 20\%$, fixing `EquiDrugGNN` early overfitting, and breaking the `0.9631` `BindingDB random` ceiling).
