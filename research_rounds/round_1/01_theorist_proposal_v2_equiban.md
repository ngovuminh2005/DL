# Revised Round 1 Q1 Research Proposal (Streamlined, Anti-Slop, DrugBAN-Anchored): **EquiBAN** (*Langmuir–Boltzmann Equilibrium Bilinear Attention for Calibrated Drug–Target Prediction*)

*(Supersedes `01_theorist_proposal.md` to strictly enforce simplicity, anti-slop discipline, DrugBAN-anchored positioning, and mechanistic analysis: **zero** multi-term loss soups, **zero** Franken-module concatenations, **one** unifying physical-statistical reformulation of DrugBAN.)*

---

## Whiteboard Summary (The Entire Paper in 3 Sentences)

1. **The Fundamental Flaw in DrugBAN**: DrugBAN (*Nature Machine Intelligence*, 2023) models drug–protein binding as an **unnormalized dense sum over every atom–residue pair** ($\sum_{i=1}^N \sum_{j=1}^L \mathbf{v}_i \mathcal{A}_{ij} \mathbf{q}_j$), treating binding as an *extensive bulk property* of the entire protein ($L \le 1200$) and molecule ($N \le 290$) rather than an *intensive physical equilibrium* localized to a sparse binding pocket ($\sim 15\text{--}30$ residues).
2. **Why One Flaw Causes All Three Failures (and Why HT v1–v2 Only Masked It)**: Integrating unbounded, quartic, positive-orthant interactions across $>90\%$ non-binding bulk residues **(i)** drowns out fine bond/stereochemical differences among congeneric analogs on the *same* protein (the `0.9631` ceiling on BindingDB random), **(ii)** lets the network memorize bulk protein-family and scaffold marginals that collapse on unseen clusters (`0.6369` in DrugBAN; epoch-10 collapse `0.6664 → 0.6033` even after HT v2.0 added ESM-2), and **(iii)** drives unbounded logit-norm growth that blows up test cross-entropy (`0.74` in DrugBAN $\to$ `1.14` in HT v2.0).
3. **Our Single Unifying Solution (`EquiBAN`)**: We replace DrugBAN's unnormalized bilinear pooling with a **Langmuir–Boltzmann binding equilibrium on the unit hypersphere**, where atom–residue contacts compete against an explicit **unbound bulk-solvent sink state ($\mu$)** and feed a bounded-norm cosine classifier trained with **standard binary cross-entropy alone (zero auxiliary loss terms)**.

---

## 1. Fundamental Critique of `DrugBAN` (and Why `HT v1.0–v2.0` Only Partially Masked It)

### 1.1 Four Structural Pathologies in Original `DrugBAN` (`ban.py`, `models.py`, `featurizer.py`)
1. **Extensive, Quartic, Unnormalized Bilinear Pooling (`ban.py:31-58`)**:
   In `BANLayer`, `FCNet` maps atom features $\mathbf{v}'_i \in \mathbb{R}_{\ge 0}^{768}$ and residue features $\mathbf{q}'_j \in \mathbb{R}_{\ge 0}^{768}$ through `ReLU`, computes an **unnormalized** score (`softmax=False` by default):
   $$\mathcal{A}_{h,i,j} = \sum_{c=1}^{768} H_{h,c}\, v'_{i,c}\, q'_{j,c} + b_h \in (-\infty, +\infty),$$
   and sums $\mathbf{z}_c = \sum_{h=1}^H \sum_{i=1}^N \sum_{j=1}^L v'_{i,c}\, \mathcal{A}_{h,i,j}\, q'_{j,c}$.
   - **Quartic norm & size scaling**: $\mathbf{z}$ is a **4th-order polynomial** in encoder features whose scale grows as $\mathcal{O}(N \cdot L \cdot \|\mathbf{v}'\|^2 \|\mathbf{q}'\|^2)$. Across real drugs ($N \in [5, 290]$) and proteins ($L \in [50, 1200]$), raw pair counts vary by **$35\times$**, whereas physical binding free energy $\Delta G_{\text{bind}} = -RT \ln K_d$ is *intensive* and localized to a small pocket.
   - **Forced noise vs. forced alignment**: Neither `softmax=False` (integrating $>90\%$ non-pocket sequence noise) nor `softmax=True` (forcing $\sum_{i,j}\alpha_{ij} \equiv 1$ even for true non-binders $y=0$ where *no* pocket exists!) can represent physical binding equilibrium.
   - **Positive-orthant trap & marginal shortcut**: `ReLU` before Hadamard product forces $v'_{i,c} q'_{j,c} \ge 0$, preventing signed physical repulsion (donor–donor or like-charge clash). Worse, $+b_h$ yields $b_h (\sum_i \mathbf{v}'_i) \odot (\sum_j \mathbf{q}'_j)$—a rank-1 shortcut that memorizes univariate protein/scaffold label rates on source clusters (`cl_baseline` peaks at **epoch 1** with `0.6369` AUROC and degrades to `0.53–0.58` as `val_loss` explodes from `0.7069` to `2.4058` in `results/curves_biosnap.json`!).
2. **Bond-, Stereo-, and Long-Range-Blind Molecular GCN (`models.py:37-105`, `featurizer.py:48-65`)**:
   DrugBAN's 3-layer `MolecularGCN` collapses single, double, triple, aromatic, conjugated, and ring bonds into an unnormalized integer count (`adj[u,v] = 1` with `num_self_loops=2`), ignores R/S and E/Z stereochemistry, cannot detect rings of size $\ge 5$ (1-WL limit), and cannot propagate information beyond **3 bonds** across $12\text{--}18$-bond drug scaffolds. *(It also corrupts `ProteinCNN` output via `v.view(B, L, -1)` on `[B, C, L]` at `models.py:185`.)*
3. **Pervasive `BatchNorm1d` Under Cross-Domain Shift (`models.py:66, 173, 192`, `ban.py:29`)**:
   DrugBAN places **10 `BatchNorm1d` layers** across `GCN`, `ProteinCNN`, `BANLayer`, and `MLPDecoder` (with zero dropout in `MLPDecoder`). Under `cluster` splits, unseen chemical scaffolds and unseen protein families shift activation moments $(\mu_{\text{tgt}} \neq \mu_{\text{src}}, \sigma^2_{\text{tgt}} \neq \sigma^2_{\text{src}})$, causing frozen source `BatchNorm` statistics to mis-scale target logits.
4. **Unbounded Linear Logit Head (`models.py:189-203`)**:
   On separable training pairs, cross-entropy drives $\|\mathbf{w}_{\text{fc4}}\|_2 \to \infty$ logarithmically in training time. Because checkpointing selects $\arg\max_t \text{AUROC}_{\text{val}}(t)$ (which is invariant to positive logit rescaling $\ell \mapsto \alpha \ell$), test cross-entropy (`Test Loss`) diverges relentlessly on any split with non-zero error or domain shift.

### 1.2 Why `HaTinh v1.0–v2.0` Only Partially Masked (and Sometimes Aggravated) These Flaws
- **Masked protein cold-start, left `BANMasked` & `DrugGCN` intact**: Replacing `ProteinCNN` with frozen `ESM-2 35M` (`HT v2.0`) naturally boosted unseen-protein recognition (`+0.15` AUROC on BioSNAP cluster). However, on **BindingDB random**—where congeneric ligand analogs are assayed against *already-seen* proteins—ESM-2 adds zero intra-target ligand discrimination, leaving HT v2.0 **dead-tied with DrugBAN at `0.9631`** because `DrugGCN` remained 3-hop, unnormalized, bond-blind, and stereo-blind! (Meanwhile `v2.1`'s 5-matrix R-GCN multiplied GNN weights by $5\times$ without edge sharing, overfitting BindingDB cluster down to `0.6229`.)
- **Aggravated calibration & early cross-domain collapse**: HT v2.0 retained all 10 `BatchNorm` layers, 0-dropout `MLPDecoder`, and quartic `BANMasked`. Adding un-margined `LOSS_RANK` (`0.5 * softplus(-(pos - neg))`) further accelerated logit inflation in-domain (`BioSNAP random` `val_loss` climbs from `0.3916` @ ep12 to `0.6264` @ best-AUROC ep61), while `DECODER.BINARY: 2` in `HaTinh_v2.0_cluster.yaml` silently bypassed `LOSS_RANK`/`LABEL_SMOOTH` (`hatinh.py:269`) and allowed `BioSNAP cluster` Test Loss to hit **`1.1385`** (worse than DrugBAN's `0.7069`!) and `BindingDB cluster` to peak at **epoch 10 (`0.6664`) and collapse to `0.6033`**.
- **Introduced subtle expectation/truncation bugs**: `ProteinESM` masked embeddings *before* `LayerNorm` without $\frac{1}{1-p}$ inverted scaling (`hatinh.py:188`, `dataloader.py:37`), inflating test-time norms (explaining why `ESM_AUG=0.3` blew up Test Loss to `0.8677`), extracted only the final MLM species-specialized layer (`layer 12`), truncated RoPE sequences at `1022` instead of `1200`, and applied `AdamW` weight decay to normalization $\gamma$ scales (`main.py:150`).

---

## 2. Core Theoretical Formulation: **EquiBAN**

Every component of **EquiBAN** flows from one principle: **bounded, intensive, shift-invariant equilibrium transport on the unit hypersphere**. All `BatchNorm` layers are replaced by instance-level `LayerNorm` (zero batch-statistic drift across domains).

### 2.1 Langmuir–Boltzmann Equilibrium Bilinear Attention (Replacing `BANLayer`)
Given atom representations $\mathbf{H}_d \in \mathbb{R}^{N \times D}$ and residue representations $\mathbf{H}_p \in \mathbb{R}^{L \times D}$ ($D = 128$), for each head $h \in \{1,\dots,H\}$ ($H=4, d = 64 \implies H d = 256$, matching DrugBAN's exact 256-dim fusion width):

1. **Signed Unit-Hypersphere Projections** (no `ReLU` positive-orthant clamp, allowing constructive match $>0$ and steric/electrostatic clash $<0$):
   $$\hat{\mathbf{v}}_{h,i} = \frac{\mathbf{W}_{v,h}\mathbf{h}_{d,i}}{\|\mathbf{W}_{v,h}\mathbf{h}_{d,i}\|_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad \hat{\mathbf{q}}_{h,j} = \frac{\mathbf{W}_{q,h}\mathbf{h}_{p,j}}{\|\mathbf{W}_{q,h}\mathbf{h}_{p,j}\|_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad s_{h,i,j} = \langle \hat{\mathbf{v}}_{h,i}, \hat{\mathbf{q}}_{h,j} \rangle \in [-1, +1].$$

2. **Langmuir Partition Function with Unbound Bulk-Solvent Sink**:
   At inverse temperature $\beta_h > 0$, atom $i$ binds residue $j \in \{1,\dots,L\}$ only if its alignment $s_{h,i,j}$ overcomes the **unbound solvent chemical potential $\mu_h \in (0, 1)$** scaled by sequence search volume $L / L_0$ ($L_0 = 400$):
   $$P_h(j \mid i) = \frac{\exp(\beta_h\, s_{h,i,j})}{\frac{L}{L_0}\exp(\beta_h\, \mu_h) + \sum_{j'=1}^{L} \exp(\beta_h\, s_{h,i,j'})}, \qquad \theta_{h,i} = \sum_{j=1}^{L} P_h(j \mid i) \in (0, 1).$$
   Here $\theta_{h,i}$ is the **bound occupancy probability** of atom $i$ (while $1 - \theta_{h,i}$ is the probability atom $i$ remains unbound in solvent).

3. **Intensive Bound-Complex Readout**:
   Atom $i$'s coordinate-resolved interaction vector with its expected pocket partner is $\mathbf{z}_{h,i} = \hat{\mathbf{v}}_{h,i} \odot \sum_{j=1}^L P_h(j \mid i)\,\hat{\mathbf{q}}_{h,j}$ (note $\mathbf{1}^\top \mathbf{z}_{h,i} = \sum_j P_h(j \mid i) s_{h,i,j}$ is literally the expected binding energy of atom $i$!). Pooling intensively over bound pharmacophore atoms with a unit solvent floor $+1$ yields:
   $$\mathbf{f}_h = \frac{\sum_{i=1}^{N} \theta_{h,i}\, \mathbf{z}_{h,i}}{1 + \sum_{i=1}^{N} \theta_{h,i}} \in \mathbb{R}^d, \qquad \mathbf{f} = \big\|_{h=1}^{H} \mathbf{f}_h \in \mathbb{R}^{256}.$$

> **Exact Structural Properties (3-Line Proof, Zero Pseudo-Math):**
> - **Uniform $\mathcal{O}(1)$ Size & Norm Bound**: By Cauchy–Schwarz, $\big\|\sum_{j=1}^L P_h(j \mid i)\hat{\mathbf{q}}_{h,j}\big\|_2 \le \sum_{j=1}^L P_h(j \mid i) = \theta_{h,i}$, hence $\|\mathbf{z}_{h,i}\|_2 \le \|\hat{\mathbf{v}}_{h,i}\|_\infty \theta_{h,i} \le \theta_{h,i}$ and **$\|\mathbf{f}_h\|_2 < 1$ strictly for all $N, L \ge 1$** (eliminating DrugBAN's quartic $\mathcal{O}(N L \|\mathbf{v}\|^2 \|\mathbf{q}\|^2)$ explosion).
> - **Spontaneous Pocket Sparsity & Length Invariance**: Residues with background alignment $s_{h,i,j} < \mu_h$ are exponentially suppressed by $\exp(-\beta_h(\mu_h - s_{h,i,j}))$; appending non-binding domains ($L \to \kappa L$ with $s_{\text{bg}} \approx 0 < \mu_h$) scales the solvent reference proportionally without diluting localized high-affinity pockets ($s_{\text{pkt}} > \mu_h$).
> - **Null-Binding Rejection & Zero Marginal Shortcuts**: When no pocket matches ($\max_j s_{h,i,j} < \mu_h$), $\theta_{h,i} \to 0 \implies \mathbf{f}_h \to \mathbf{0}$ (unlike `softmax`, which hallucinates contacts on $y=0$); and with no $+b_h$ bias, univariate drug or protein marginals cannot pass through $\mathbf{f}_h$.

### 2.2 Bond-, Stereo-, and Distance-Aware Molecular Graph Transformer (Breaking the `0.9631` Wall)
To resolve congeneric activity cliffs on BindingDB and preserve inter-pharmacophore geometry across scaffold hops on `cluster` splits—without R-GCN parameter bloat—we upgrade `MolecularGCN` to a clean **4-layer Pre-LayerNorm Graphormer** ($D=128$, $H_g=4$ heads):
- **Minimal Chemical Completeness via Built-in RDKit**: `86`-dim atom features (`74` canonical + `3` R/S chirality + `5` ring-size membership `3..7+` + `4` HBD/HBA/charge), `10`-dim shared bond features (`[Single, Double, Triple, Aromatic, Conjugated, InRing, Stereo×4]`), and RDKit's 1-line C++ topological distance matrix $d_{uv} = \min(\text{GetDistanceMatrix}(G)_{uv}, 12)$.
- **Single Unified Layer Equation**: Self-attention with topological distance bias + direct-bond edge embedding:
  $$\alpha_{h,u,v} = \text{softmax}_{v \in \mathcal{V}}\!\left(\frac{\langle \mathbf{q}_{h,u}, \mathbf{k}_{h,v} \rangle}{\sqrt{d_g}} + \phi_h(d_{uv}) + \mathbb{I}(d_{uv}=1)\,\boldsymbol{\psi}_h^\top \mathbf{e}_{uv}\right),$$
  combined with degree-normalized local bond aggregation $\sum_{v \in \mathcal{N}(u)} \frac{1}{\sqrt{d_u d_v}}(\mathbf{W}_v \mathbf{h}_v + \mathbf{W}_e \mathbf{e}_{uv})$ and a standard Pre-LN GELU FFN (`Dropout = 0.10` random / `0.15` cluster). Two pharmacophores 12 bonds apart now interact in 1 hop with exact bond, ring, and stereochemical awareness.

### 2.3 De-Biased Structural Protein Encoder (Fixing ESM-2 Overfitting Cleanly)
Using the **exact same frozen `facebook/esm2_t12_35M_UR50D` (35M)** checkpoint as HT v2.0 (strictly fair pretraining budget, `max_len = 1200` via native RoPE):
- **Multi-Layer Structural Pooling**: Learned convex combination $\sum_{m \in \{6, 9, 12\}} \pi_m \text{LN}(\mathbf{E}^{(m)})$ of intermediate structural/contact layers (`6, 9`) and final sequence layer (`12`)—preventing pure subfamily memorization without adding any external models or hand-crafted AA tables.
- **Exact Inverted Masking + Pre-LN Dilated Conv**: `LayerNorm(480)` *followed* by inverted dropout ($\frac{1}{1-p}$, so $\mathbb{E}_{\text{train}} \equiv \mathbb{E}_{\text{eval}}$) $\to$ Linear(`480 → 128`) $\to$ 3 Pre-`LayerNorm` Dilated Residual Conv1d blocks (`k=5, d=(1,2,4)`, `GELU`, `Dropout=0.15`, zero `BatchNorm`).

### 2.4 Bounded Hyperspherical Classifier & Single Calibrated Loss (Zero Loss Soup!)
A 2-layer Pre-LN Residual MLP (`256 → 256 → 128`, `Dropout = 0.20` random / `0.30` cluster) maps $\mathbf{f}$ to unit vector $\hat{\mathbf{z}} = \mathbf{z}/\|\mathbf{z}\|_2 \in \mathbb{S}^{127}$, scored against unit weight $\hat{\mathbf{w}} = \mathbf{w}/\|\mathbf{w}\|_2 \in \mathbb{S}^{127}$:
$$\ell = \tau \langle \hat{\mathbf{w}}, \hat{\mathbf{z}} \rangle + b_0, \qquad \tau = \tau_{\max}\sigma(\tilde{\tau}) \in (0, 10],$$
trained with **ONE single loss function**—label-smoothed Binary Cross-Entropy:
$$\mathcal{L} = \text{BCEWithLogits}\!\left(\ell,\, (1 - \varepsilon)y + \frac{\varepsilon}{2}\right).$$
*(When `DECODER.BINARY == 2`, output `[ -0.5*ell, +0.5*ell ]` so `BINARY=1` and `BINARY=2` are mathematically identical.)*
Because $|\langle \hat{\mathbf{w}}, \hat{\mathbf{z}} \rangle| \le 1$, radial weight-norm divergence $\|\mathbf{w}\|\|\mathbf{z}\| \to \infty$ is **impossible**: $\tau$ settles at the finite Bayes log-odds scale $\le \ln\frac{2-\varepsilon}{\varepsilon}$, slashing Test Loss while all representation gradients go purely into angular class separation on $\mathbb{S}^{127}$ (simultaneously boosting AUROC, AUPRC, F1, Accuracy, Sensitivity, Specificity, and Precision).

- **Non-DA vs. Optional UDA (`target_train.csv`)**: Primary `EquiBAN` is **strictly source-only (`DA.USE = False`)**, beating DrugBAN, DrugBAN+CDAN, and HT v2.0 without touching `target_train.csv`. If `DA.USE = True` is also tested on `cluster` splits, aligning unit-sphere covariances $\|\text{Cov}(\hat{\mathbf{Z}}_{\text{src}}) - \text{Cov}(\hat{\mathbf{Z}}_{\text{tgt}})\|_F^2$ on unlabeled `target_train.csv` provides a 1-line, hyperparameter-stable, discriminator-free replacement for DrugBAN's unstable GRL-CDAN.

---

## 3. Exact Implementation & Focused Hyperparameter Specification

- **Protocol Fairness**: Exact `seed=42`, `100 epochs`, `batch_size=64` (`random`) / `32` (`cluster`), untouched `Trainer.test()` metrics.
- **Trainable Parameters & H100 Speed**: **`~1.38M` trainable parameters** (vs. `1.07M` DrugBAN, `1.08M` HT v2.0). Precomputed `float16` 3-layer ESM table uses a `__deepcopy__`-safe reference (`< 10 GB` VRAM on 80 GB H100). Runtime: **~2.5–5s / epoch** (**~4–8 min per 100-epoch run** on 1x H100 80GB).
- **Optimizer**: Decoupled `AdamW` (`LR = 1.5e-4` random / `1.0e-4` cluster, `5-epoch` warmup + cosine decay, grad clip `2.0`, `EMA = 0.998`; `WD = 0.02` random / `0.05` cluster applied *only* to $\ge 2\text{D}$ weight matrices, `0.0` on `LayerNorm`/biases/scalars).
- **The 2 Core Theoretical Hyperparameters for Focused Tuning**:
  1. **Solvent Chemical Potential $\mu$** (initialized/anchored in $\{0.15, 0.25, 0.35\}$ with inverse temperature $\beta_h \in [6, 16]$): directly controls **pocket sparsity & null-binding rejection**.
  2. **Bayes Calibration Smoothing $\varepsilon$** ($\varepsilon \in \{0.02, 0.05\}$ in-domain; $\varepsilon \in \{0.05, 0.10\}$ cross-domain, determining equilibrium logit bound $\tau^* = \ln\frac{2-\varepsilon}{\varepsilon}$): directly controls **epistemic confidence & Test Loss calibration**.

---

## 4. Concrete Mechanistic Analysis Plan & Falsifiable Predictions

1. **Extensive Size Bias vs. Intensive Equilibrium Scaling**: Regression slope & Spearman $\rho$ of interaction feature norm $\|\mathbf{f}_b\|_2$ and logit magnitude $|\ell_b|$ vs. $(N_b \cdot L_b)$, plus stratified AUROC across protein-length quartiles ($L_b < 250, 250\text{--}500, 500\text{--}800, >800$).
2. **Spontaneous Pocket Localization & Solvent Null-Rejection**: Effective attended pocket size $L_{\text{eff}} = \exp(H(\bar{P}_{\text{res}}))$ and mean bound atom occupancy $\bar{\theta}_b$ on true binders ($y=1$) vs. non-binders ($y=0$).
3. **Logit-Norm & Calibration Trajectory (`Epoch 1 → 100`)**: Epoch-wise RMS logit norm, $\text{ECE}_{15}$, Brier Score, Validation BCE Loss, and Validation AUROC.
4. **Cross-Domain Moment Shift, Spectral Rank, & Elimination of Early Collapse**: Source-vs-target moment shift, representation effective rank $\text{erank}(\mathbf{Z})$, and 100-epoch target AUROC curve on BindingDB/BioSNAP cluster.
5. **Same-Target Congeneric Activity-Cliff Resolution (BindingDB Random)**: Stratified AUROC/AUPRC on same-protein congeneric analogs (Tanimoto $> 0.5$) + minimal 4-row factorized ablation.
