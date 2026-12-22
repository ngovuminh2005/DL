# Round 1 Pre-Implementation Theory Review (Fresh Critic #1 — Q1 Area Chair Audit)

**Proposal Reviewed:** [01_theorist_proposal.md](01_theorist_proposal.md) (*ThermoBAN*) & [01_theorist_proposal_v2_equiban.md](01_theorist_proposal_v2_equiban.md) (*EquiBAN*)
**Cross-Checked Against Codebase:** `models.py`, `ban.py`, `hatinh.py`, `featurizer.py`, `esm_embed.py`, `dataloader.py`, `trainer.py`, `main.py`, `REPORT.md`, `README.md`, `results/curves_biosnap.json`, `configs/*.yaml`.

---

## Executive Verdict: **MAJOR REVISION (BLOCK IMPLEMENTATION IN CURRENT FORM)**

There is **a genuine Q1 paper trapped inside Section 1**, buried beneath an over-engineered Franken-architecture, **broken propositions & equations**, a **9.1 GB ESM VRAM/disk bomb + RDKit `NaN` risk**, and **experimental confounding** (tripling LR against `REPORT.md`'s strict `5e-5` rule, inflating parameters by `+36%`, and injecting extra hand-engineered features).

**Do NOT proceed to Claude Code implementation** until the Theorist strips out all bloat, fixes the broken math, restores strict apples-to-apples scientific controls (`LR = 5e-5`, `≤ 1.08M` params, exact `74-dim` canonical atoms, exact `esm_embed.py` 35M table, single loss), and delivers a razor-sharp distilled spec.

---

## 1. Clarity, Conceptual Elegance & Anti-AI-Slop Discipline
- **Franken-model bloat called out**: Stacking 100-dim RDKit features + RWSE + BFS geodesics + Edge-Gated MPNN + parallel Graph Transformer + SwiGLU + 3-layer ESM `{6,9,12}` at `max_len=1200` + 8-D static AA table + Gated Dilated Conv + 656-dim concatenated interaction soup + 16 heuristic scalars + 4-term loss soup + 2-term CORAL/IM UDA is classic AI slop / kitchen-sink engineering.
- **Buzzword audit**:
  - Drop **"Transport"**: $P^{\text{d}\to\text{p}}$ and $P^{\text{p}\to\text{d}}$ normalize independently (not doubly-stochastic Sinkhorn OT). Name it accurately: **Grand-Canonical / Langmuir Solvent-Sink Bilinear Attention**.
  - Drop **8-D static AA lookup table**: already spanned by the 480-dim ESM-2 residue embedding.
  - Drop **multi-term loss soup** ($\mathcal{L}_{\text{rank}}, \mathcal{L}_{\text{align}}, \mathcal{L}_{\text{pkt}}$): replace with **ONE** single, clean, fully defined loss ($\mathcal{L}_{\text{BCE}}^{(\varepsilon)}$).
- **The 2 Genuine Q1 Core Ideas Worth Keeping**:
  1. **Grand-Canonical (Solvent-Sink) Intensive Bilinear Attention**: Replaces `DrugBAN`'s unnormalized, positive-orthant (`ReLU`), extensive quartic bilinear sum (`BANLayer`, variance $\propto N_b^2 L_b^2$, $+b_h$ marginal shortcut) with signed hyperspherical interaction competing against an unbound solvent reference state—enabling null-binding rejection ($\omega^{\text{bound}} \to 0$ on true negatives) and $\mathcal{O}(1)$ intensive pocket readout.
  2. **Bounded Hyperspherical Log-Odds Head (`LayerNorm`-only, zero `BatchNorm`)**: Replaces `DrugBAN`'s 10 `BatchNorm` layers and unbounded `MLPDecoder` with $\ell_b = s \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle + b_0$ ($s \in (0, s_{\max}]$), structurally eliminating Soudry-style $\|\mathbf{w}\| \to \infty$ Test Loss explosion under AUROC checkpointing.
  3. **Minimal Supporting Component**: Lightweight bond- & topology-aware GNN strictly on the **exact 74-dim canonical atom features** + `featurizer.py`'s existing 4 bond types (shared low-rank edge projection, degree-normalized message passing + pure-graph RWSE computed solely from $\mathbf{A}$), keeping total trainable parameters **`≤ 1.08M`**.

---

## 2. Mathematical, Logical & Systems Flaws Found

1. **Quadratic $\omega^2$ Double-Multiplication Dead-Sink Bug** (present in BOTH `ThermoBAN` and `EquiBAN`):
   Since $\sum_j P(j|i) = \omega_i \in (0,1)$, the weighted partner vector $\bar{\mathbf{u}}$ (or $\mathbf{z}_{h,i}$) *already* scales linearly with $\omega$. Multiplying by $\omega$ a **second time** in the numerator ($\sum \omega \cdot \mathbf{z} / (1 + \sum \omega)$) makes the readout scale as $\omega^2$ and creates a vanishing-gradient dead zone when $\omega$ is small.
   - **Exact Fix**: Drop the duplicate outer $\omega$ factor: $\mathbf{f} = \frac{\sum (\tilde{\mathbf{v}} \odot \bar{\mathbf{u}})}{1 + \sum \omega}$ (first-order linear vanishing as $\omega \to 0$, exact $\mathcal{O}(1)$ intensiveness for any pocket size $K$).
2. **False Asymptotics in Proposition 1(c) & Length-Leaking Scalars**:
   In $P_{i,\mathcal{S}^*} = \frac{KA}{e^{\mu}(L_b/L_0)^{\beta} + KA + (L_b - K)c_0}$, setting $\beta = 1$ does **NOT** stabilize the pocket-to-background ratio as $L_b \to \infty$ (both bulk sum and solvent sink grow as $\mathcal{O}(L_b)$). What $\beta=1$ *actually* stabilizes is **null-binding bulk-noise occupancy** $\omega_{\text{null}} = \frac{c_0}{e^\mu/L_0 + c_0}$ independent of $L_b$, while an active pocket of size $K$ dominates whenever $K e^{\tau s^*} \gg L_b c_0$. Also delete the length-leaking scalars $\frac{1}{L_b}\sum_j \omega_j^{\text{pocket}}$ and $\text{LSE}(S) - \ln(N_b L_b)$.
3. **Proposition 2 Chain-Rule Tautology**:
   $\frac{\partial \mathcal{L}_{\text{rank}}}{\partial s} = 0$ does not decouple ranking from calibration when $\mathcal{L}_{\text{rank}}$ collapses $c^+ \to +1, c^- \to -1$ (driving $s \to s_{\max}$ through BCE). Drop $\mathcal{L}_{\text{rank}}$ and prove the **exact finite-minimizer & OOD worst-case NLL upper bound** of label-smoothed BCE on bounded cosine logits ($s^* \le \ln\frac{2-\varepsilon}{\varepsilon}$, worst-case NLL $\le \ln(1 + e^{s_{\max}+|b_0|})$) vs. `MLPDecoder`'s unbounded divergence.
4. **Proposition 3 Is Mathematically False**:
   With affine `LayerNorm` shifts ($\gamma=0, \beta=1$) or constant coordinates in $\hat{\mathbf{g}}_d \odot \hat{\mathbf{g}}_p$, multiplicative fusion followed by linear projection *can* construct exact additive univariate shortcuts $w_1\psi_p(p) + w_2\psi_d(d)$. Also InfoNCE suffers false-negative collisions in BindingDB congeneric series. Delete Prop 3 and $\mathcal{L}_{\text{align}}$; instead use bias-free, zero-centered value projections (no `ReLU`, no `+h_bias`) to eliminate `DrugBAN`'s initialization-time positive-mean shortcut bias.
5. **RDKit `GasteigerCharge` `NaN`/`Inf` Crash**:
   `featurizer.py` contains 43 elements including metals/metalloids (`Pt, Fe, Zn, As, Hg, ...`) where `ComputeGasteigerCharges` returns `NaN`/`Inf`. Stick to exact 74-dim `featurizer.py` features.
6. **9.1 GB ESM-2 `{6,9,12} × 1200` Bomb + Pre-LN Scale Bug + RoPE Extrapolation**:
   `EsmModel` only applies `emb_layer_norm_after` to layer 12 (not layers 6/9), `max_position_embeddings=1026` (untrained RoPE angles above 1022), and 3 layers × 1200 explodes table size to 9.1 GB. Reuse exact `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`) and exclude the frozen `table` buffer from `deepcopy`!

---

## 3. Scientific Fairness & Protocol Violations
1. **Disqualifying LR Inflation**: Primary runs MUST use **`SOLVER.LR = 5e-5`** (matching `REPORT.md` §1's golden rule), `BATCH_SIZE = 64` (random) / `32` (cluster), `MAX_EPOCH = 100`, `SEED = 42`.
2. **Parameter Budget Inflation**: Cap trainable parameters at **`≤ 1.08M`** (matching `DrugBAN` 1.07M / `HaTinh v2.0` 1.08M).
3. **Input Feature Confounding**: Exact `74-dim` `featurizer.py` atoms + existing 4 bond types + pure-graph RWSE from $\mathbf{A}$, and exact `esm_embed.py` 35M table.
4. **Dual Cluster Reporting**: Keep exact `Trainer.test()` metrics untouched (`DECODER.BINARY: 1` everywhere), AND additionally report **Last-Epoch (Epoch 100) AUROC/AUPRC/Test Loss**, **Late-Training Stability** (`AUROC_best - AUROC_ep100`), **ECE / Brier Score**, and **fixed `p=0.5` Acc/F1**.

---

## 4. Mandatory Blocking Checklist Before Implementation
- [ ] Ruthless anti-slop pruning: single loss $\mathcal{L}_{\text{BCE}}^{(\varepsilon)}$, exact `74-dim` atoms, exact `esm_embed.py` 35M (`max_len=1022`), zero UDA in Round 1.
- [ ] Parameter-matched architecture **`≤ 1.08M` trainable params**, 0 `BatchNorm` layers, `SOLVER.LR = 5e-5`.
- [ ] Fix $\omega^2$ dead-sink bug + verify $O(1)$ Hadamard feature variance (watch $1/\sqrt{d}$ shrinkage on unit-sphere Hadamard products!).
- [ ] Fix Propositions 1, 2, 3 honestly and state every exact hyperparameter & initialization (including $\mu_h^0$ so initial $\omega \approx 0.5$).
- [ ] Include the 3 concrete mechanistic diagnostics (size-invariance & null-binding occupancy, 100-epoch calibration trajectory, 4-step cumulative ablation).
