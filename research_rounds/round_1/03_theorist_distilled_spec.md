# Final Distilled Round 1 Specification: **EquiBAN** (*Grand-Canonical Solvent-Sink Bilinear Attention with Bounded Hyperspherical Calibration*)

All blocking items from **Fresh Critic #1** ([02_critic_theory_review.md](02_critic_theory_review.md) & [02b_critic_equiban_review.md](02b_critic_equiban_review.md)) have been resolved with zero compromises:
- **Single clean loss** ($\mathcal{L}_{\text{BCE}}^{(\varepsilon)}$, `DECODER.BINARY = 1` everywhere — zero loss soup).
- **Strict apples-to-apples controls**: `SOLVER.LR = 5e-5`, `MAX_EPOCH = 100`, `BATCH_SIZE = 64` (random) / `32` (cluster), `SEED = 42`, **`1,047,978` (`1.048M ≤ 1.08M`) verified trainable parameters** (fewer than both `DrugBAN` `1.072M` and `HaTinh v2.0` `1.081M`), **0 `BatchNorm` layers**.
- **Exact input parity**: exact `74-dim` canonical atoms from `featurizer.py` + existing `4` bond types + pure-graph RWSE & BFS distances computed solely from $\mathbf{A}$ (zero extra RDKit descriptors, zero `GasteigerCharge` NaN risk); exact `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`) single cached table via zero-copy `FrozenTableRef`.
- **Repaired math**: first-order $\mathcal{O}(\gamma)$ solvent scaling (no $\omega^2$ dead sink), unit-variance zero-mean $\text{LN}_{\text{no-aff}}$ readout (no $1/\sqrt{d}$ collapse), Solvent-Pole Lifting (`W_1 f + b_1` before `LN1`), and honest, exact Propositions 1–3.

---

## 1. Whiteboard Formulation & Repaired Theoretical Guarantees

### Core Insight (3 Sentences)
`DrugBAN` (*Nature Machine Intelligence*, 2023) pools an unnormalized, positive-orthant (`ReLU`), quartic sum $\sum_{i=1}^{N_b}\sum_{j=1}^{L_b} \mathbf{v}'_i (\mathbf{h}^\top(\mathbf{v}'_i \odot \mathbf{q}'_j) + b) \mathbf{q}'_j$ across all $N_b \times L_b$ atom–residue pairs, passing it through 10 `BatchNorm` layers into an unbounded linear logit head. This conflates localized pocket binding with extensive macromolecular size ($N_b L_b$), integrates $>90\%$ non-pocket bulk sequence noise, drifts under cross-domain cluster shifts, and drives unbounded logit growth ($\|\mathbf{w}\| \to \infty$) that blows up test cross-entropy (`0.74 → 1.14` in `HT v2.0`). **EquiBAN** replaces unnormalized bilinear pooling with a **Grand-Canonical (Langmuir) Solvent-Sink Attention** on `LayerNorm`-stabilized, zero-centered features feeding a **Bounded Hyperspherical Log-Odds Classifier** under a **single label-smoothed BCE loss**, while upgrading `DrugGCN` within the exact `1.08M` parameter budget using pure-graph topology and shared bond modulation.

### Repaired Mathematical Equations

#### A. Grand-Canonical (Solvent-Sink) Intensive Bilinear Attention (`GrandCanonicalBAN`)
Given atom embeddings $\mathbf{H}_d \in \mathbb{R}^{B \times N \times 128}$ (mask $M_d$, $N_b = \sum_i M_{d,b,i}$) and residue embeddings $\mathbf{H}_p \in \mathbb{R}^{B \times L \times 128}$ (mask $M_p$, $L_b = \sum_j M_{p,b,j}$), across $H = 4$ heads of dimension $d_h = 64$ ($H d_h = 256$):

1. **Unit-Sphere Query/Key & Zero-Centered Unit-Variance Values** (all projections bias-free):
   $$\hat{\mathbf{q}}_{b,h,i} = \frac{\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}}{\|\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}\|_2 + \epsilon} \in \mathbb{S}^{63}, \qquad \hat{\mathbf{k}}_{b,h,j} = \frac{\mathbf{W}_{k,h}\mathbf{h}_{p,b,j}}{\|\mathbf{W}_{k,h}\mathbf{h}_{p,b,j}\|_2 + \epsilon} \in \mathbb{S}^{63},$$
   $$\tilde{\mathbf{u}}_{b,h,i} = \text{LN}_{\text{no-aff}}(\mathbf{W}_{u,h}\mathbf{h}_{d,b,i}) \in \mathbb{R}^{64}, \qquad \tilde{\mathbf{v}}_{b,h,j} = \text{LN}_{\text{no-aff}}(\mathbf{W}_{v,h}\mathbf{h}_{p,b,j}) \in \mathbb{R}^{64},$$
   where $\text{LN}_{\text{no-aff}}$ is `nn.LayerNorm(64, elementwise_affine=False)` (exact mean `0`, exact std `1`, $\|\tilde{\mathbf{u}}\|_2 = \|\tilde{\mathbf{v}}\|_2 = \sqrt{d_h} = 8$).

2. **Langmuir Partition Function Against Unbound Bulk Solvent**:
   With bounded inverse temperature $\tau_h = \tau_{\max}\,\sigma(2\tilde{\tau}_h) \in (0, 20]$ and pairwise cosine $s_{b,h,i,j} = \langle \hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j} \rangle \in [-1, 1]$:
   $$P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(\tau_h\, s_{b,h,i,j})}{Z_{\text{solv}}(L_b, \mu_h) + \sum_{j'=1}^{L} M_{p,b,j'}\exp(\tau_h\, s_{b,h,i,j'})}, \qquad \omega_{b,h,i} = \sum_{j=1}^{L} P_{b,h}(j \mid i) \in (0, 1),$$
   where default `solvent_mode="length"` uses $Z_{\text{solv}} = L_b \exp(\mu_h)$ (strictly length-invariant null-binding occupancy and exact $\omega^{(0)} = 0.50$ at step 0 for all $L_b$; optional ablation toggle `solvent_mode="const"` uses $L_0 \exp(\mu_h)$ with $L_0 = 400$ to empirically compare null-invariance vs. pocket-invariance in Diagnostic #1).

3. **First-Order Intensive Readout (Zero $\omega^2$ Dead Sink)**:
   Let $\bar{\mathbf{v}}_{b,h,i} = \sum_{j=1}^{L} P_{b,h}(j \mid i)\,\tilde{\mathbf{v}}_{b,h,j}$, $\mathbf{r}_{b,h} = \sum_{i=1}^{N} M_{d,b,i}(\tilde{\mathbf{u}}_{b,h,i} \odot \bar{\mathbf{v}}_{b,h,i})$, and mean bound ligand occupancy $\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N} M_{d,b,i}\,\omega_{b,h,i} \in (0, 1)$:
   $$\mathbf{f}_{b,h} = \gamma_{b,h}\cdot \text{LN}_{\text{no-aff}}(\mathbf{r}_{b,h}) \in \mathbb{R}^{64}, \qquad \mathbf{f}_b = \big\|_{h=1}^{4} \mathbf{f}_{b,h} \in \mathbb{R}^{256}.$$

- **Exact Initialization**: $\tau_h^{(0)} = \sqrt{d_h} = 8.0$ ($\tilde{\tau}_h^{(0)} = \frac{1}{2}\text{logit}(8/20) = -0.2027$), $\mu_h^{(0)} = \mu_0 = 0.50$ $\implies \omega_{b,h,i}^{(0)} \approx 0.50$ and coordinate std $\approx 0.50$ uniformly for all $(N_b, L_b)$.

> **Proposition 1 (Intensive Output Bound & Length-Invariant Null-Binding Occupancy).**
> *(a) For all $(N_b, L_b) \in \mathbb{N}^2$, $\|\mathbf{f}_{b,h}\|_2 \le \sqrt{d_h}\,\gamma_{b,h} < \sqrt{d_h}$, eliminating `BANLayer`'s extensive $\mathcal{O}(N_b L_b \|\mathbf{v}'\|^2 \|\mathbf{q}'\|^2)$ variance. As $\gamma_{b,h} \to 0$ on non-binders, $\|\mathbf{f}_{b,h}\|_2$ vanishes linearly at first order $\mathcal{O}(\gamma_{b,h})$ with $\mathcal{O}(1)$ non-vanishing gradient $\frac{\partial \mathbf{f}_{b,h}}{\partial \gamma_{b,h}} = \text{LN}_{\text{no-aff}}(\mathbf{r}_{b,h})$.*
> *(b) Under $Z_{\text{solv}} = L_b e^{\mu_h}$, on any non-binding protein of length $L_b$ with empirical background moment $\frac{1}{L_b}\sum_{j=1}^{L_b} e^{\tau_h s_{b,h,i,j}} = c_0$, null-binding occupancy $\omega_{\text{null}} = \frac{c_0}{e^{\mu_h} + c_0}$ is strictly independent of $L_b$, while an active $K$-residue pocket with alignment $s^*$ achieves $\omega \to 1$ whenever $K e^{\tau_h s^*} \gg L_b(e^{\mu_h} + c_0)$.*

#### B. Solvent-Pole Lifted Hyperspherical Classifier & Single Calibrated Loss (`HypersphericalClassifier`)
Linear projection with non-zero learnable solvent bias $\mathbf{b}_1$ happens **before** any `LayerNorm` (Solvent-Pole Lifting, so $\mathbf{f}_b \to \mathbf{0}$ maps smoothly to a deterministic unbound solvent pole $\hat{\mathbf{z}}(\mathbf{0}) \in \mathbb{S}^{127}$ instead of amplifying zero-mean noise!):
$$\mathbf{h}_{1,b} = \text{Drop}\!\left(\text{GELU}\!\left(\text{LN}_1(\mathbf{W}_1 \mathbf{f}_b + \mathbf{b}_1)\right)\right) \in \mathbb{R}^{256}, \qquad \hat{\mathbf{z}}_b = \frac{\mathbf{W}_2 \mathbf{h}_{1,b} + \mathbf{b}_2}{\|\mathbf{W}_2 \mathbf{h}_{1,b} + \mathbf{b}_2\|_2 + \epsilon} \in \mathbb{S}^{127},$$
$$\ell_b = s \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle + b_0, \qquad s = s_{\max}\,\sigma(2\tilde{s}) \in (0, 10] \quad (\tilde{s}^{(0)} = 0 \implies s^{(0)} = 5.0),$$
$$\mathcal{L} = \frac{1}{B}\sum_{b=1}^{B} \text{BCEWithLogits}\!\left(\ell_b,\, (1 - \varepsilon)y_b + \frac{\varepsilon}{2}\right).$$

> **Proposition 2 (Finite Log-Odds Minimizer & Deterministic OOD Test-Loss Bound).**
> *(a) For any $\varepsilon \in (0, 1)$, on linearly separable data ($c_b = \pm 1, b_0 = 0$), $\mathcal{L}_{\text{BCE}}^{(\varepsilon)}$ is strictly convex in $s$ with unique finite minimizer $s^* = \min\!\big(s_{\max}, \ln\frac{2-\varepsilon}{\varepsilon}\big)$ ($3.66$ at $\varepsilon=0.05$; $2.94$ at $\varepsilon=0.10$), unlike `MLPDecoder`'s $\|\mathbf{w}\|\|\mathbf{z}\| \to \infty$ divergence.*
> *(b) Under arbitrary domain shift, worst-case per-sample test NLL is deterministically bounded above by $\ln(1 + \exp(s_{\max} + |b_0|))$.*

> **Proposition 3 (Elimination of `BANLayer` Positive-Mean & Size-Coupled Shortcut Bias).**
> *Removing `BANLayer`'s `ReLU` positive-orthant constraint and $+b_h$ bias (which injects $N_b L_b b_h (\bar{\mathbf{v}}' \odot \bar{\mathbf{q}}')$ at step 0) in favor of zero-mean $\text{LN}_{\text{no-aff}}$ values and intensive $\gamma_{b,h} \in (0, 1)$ eliminates both extensive $N_b L_b$ leakage and initialization-time positive-mean marginal bias.*

---

## 2. Exact Implementation Blueprint (`1,047,978` Params `≤ 1.08M`)

| Module | Exact Specification | Params |
|---|---|---|
| **`EquiDrugGNN`** (`DRUG_ARCH="equi_gnn"`) | `74-dim` canonical atoms + `6-dim` pure-graph RWSE `[(D^-1 A)^k_vv]` (`k=2..7`) = `80` $\to$ `Linear(80,128)` + `LN(128)` + inverted atom drop `0.10`. **4 Pre-LN blocks**: `LN1` + Shared-Basis 4-Bond MPNN (`g_bond[4,128]` + `W_bond[128,128]`, degree-normed $\hat{A}_r = D_+^{-1/2} A_r D_+^{-1/2}$) + 4-Head Geodesic Self-Attn (`qkv[128,384]`, `proj[128,128]`, `dist_bias: Embedding(10,4)` for BFS $d_{\text{sp}} \in \{0..8,\ge 9\}$, `bond_bias[4,4]`, masked for padded atoms) + `LN2` + GELU FFN (`128→160→128`, Drop `0.10`) + `LN_out(128)`. *(Ablation toggle `DRUG_ARCH="gcn_ln"`: 3-layer `DrugGCN` with `LayerNorm` replacing `MaskedBN`.)* | **`507,872`** |
| **`EquiProteinESM`** | Exact `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`, `[N,L,480]` fp16) in non-buffer `FrozenTableRef` (`__deepcopy__` returns `self`). `LN_in(480)` $\to$ inverted token drop $\frac{\xi}{1-p}$ (`p=0.10`) $\to$ `Conv1d(480,128,k=1)` $\to$ **3 Pre-LN Dilated Residual Conv1d blocks** (`k=5, d=(1,2,4)`, `GELU`, `Drop=0.15`, pads strictly zeroed before conv) $\to$ `LN_out(128)`. | **`309,696`** |
| **`GrandCanonicalBAN`** (`ATTN_MODE="grand_canonical"`) | $H=4, d_h=64$: bias-free `W_q, W_k, W_u, W_v` (`Linear(128,256,bias=False)`), `raw_tau[4]` (init `-0.2027`), `mu_solv[4]` (init `mu_0=0.50`). *(Ablation toggle `ATTN_MODE="ban_ln"`: `BANMasked` with `LayerNorm(256)` replacing `BatchNorm1d`.)* | **`131,080`** |
| **`HypersphericalClassifier`** | `fc1: Linear(256,256)` + `LN1(256)` + `GELU` + `Drop(0.20)` $\to$ `fc2: Linear(256,128)` $\to$ $\ell_2$-norm $\hat{\mathbf{z}} \in \mathbb{S}^{127}$; `w[128]`, `raw_s[1]` (init `0.0`), `bias[1]` (init `0.0`). Always `DECODER.BINARY = 1`. | **`99,330`** |
| **TOTAL** | **0 `BatchNorm` layers** (vs. `1,071,555` DrugBAN & `1,081,285` HaTinh v2.0) | **`1,047,978`** |

### Optimization & Config Hygiene
- `SOLVER.LR = 5e-5`, `BATCH_SIZE = 64` (`random`) / `32` (`cluster`), `MAX_EPOCH = 100`, `SEED = 42`, `DECODER.BINARY = 1` on ALL splits.
- `WARMUP = 3` epochs + cosine decay to `1e-6`, grad clip `2.0`, `EMA = 0.999` (parameter-only update, zero BN buffer mismatch).
- Decoupled `AdamW`: `WD = 0.01` (`random`) / `0.05` (`cluster`) on weight matrices (`ndim >= 2`, excluding `dist_bias`, `g_bond`, `bond_bias`); `WD = 0.0` on all biases, `LayerNorm`, `dist_bias`, `g_bond`, `bond_bias`, `raw_tau`, `mu_solv`, `w`, `raw_s`.
- Single loss: `F.binary_cross_entropy_with_logits(logits, labels * (1 - eps) + 0.5 * eps)` (default `eps = 0.05`).
- Tuning axes (kept minimal & principled; never grid-searched on `target_test`): `mu_0 ∈ {0.25, 0.50, 1.00}`, `eps ∈ {0.03, 0.05}` (random) / `{0.05, 0.10}` (cluster), plus `solvent_mode ∈ {"length", "const"}` mechanistic comparison.

---

## 3. Dual Reporting, 4-Step Ablation & 3 Mechanistic Diagnostic Plots

1. **Dual Metrics (`metrics_extended.json`)**:
   - Exact untouched `Trainer.test()` best-val-AUROC metrics (`AUROC, AUPRC, F1, Sens, Spec, Acc, Threshold, Test_loss, Precision, Best_Epoch`).
   - Epoch-100 metrics (`ep100_auroc, ep100_auprc, ep100_test_loss, ep100_ece`), Collapse Gap ($\Delta\text{AUROC}_{\text{best}-100}$), `ECE_15`, `Brier`, fixed `p=0.5` Acc/F1, and per-epoch curves (`train_loss, val_loss, val_auroc, val_auprc, val_ece, val_rms_logit, val_s, val_gamma_pos, val_gamma_neg`).
2. **4-Step Cumulative Ablation** (`A0: HT-v2.0` $\to$ `A1: +LN & Hyperspherical Head` $\to$ `A2: +GrandCanonicalBAN [EquiBAN-Core]` $\to$ `A3: +EquiDrugGNN [Full EquiBAN]`) on `BioSNAP random` & `BindingDB cluster`, plus **Full EquiBAN** on all 4 benchmarks (`BioSNAP random`, `BindingDB random`, `BioSNAP cluster`, `BindingDB cluster`).
3. **3 Publication-Grade PNG Analysis Figures** (`research_rounds/round_1/figures/`):
   - `diag1_intensiveness_and_solvent_sink.png`: $\|\mathbf{f}_b\|_2$ vs. $N_b \cdot L_b$ slope/Spearman $\rho$, plus bound occupancy $\gamma_b$ on $y=1$ vs $y=0$ & effective pocket size $L_{\text{eff}}$ across protein-length quartiles.
   - `diag2_calibration_and_stability_curves.png`: 100-epoch trajectories (`val_auroc`, `val_loss`, RMS logit norm, `ECE_15`) comparing `HT v2.0` vs. `EquiBAN`.
   - `diag3_ablation_and_congeneric_cliffs.png`: 4-step ablation bars + stratified same-target congeneric ligand AUROC/AUPRC on BindingDB random.
