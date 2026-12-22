# Round 1 Pre-Implementation Review of Revised Proposal: **EquiBAN (`v2`)** (Fresh Critic #1 Addendum)

**Reviewed File:** [01_theorist_proposal_v2_equiban.md](01_theorist_proposal_v2_equiban.md)

## Executive Verdict: **CONDITIONAL GO — Fix 5 Surgical Mathematical & Protocol Traps Before Coding**

`EquiBAN` (`v2`) is a night-and-day conceptual leap over `v1` (zero loss soup, crisp 3-sentence whiteboard story anchored on `DrugBAN`, clean 5-part mechanistic analysis plan). However, hand-checking Section 2.1 & 2.4 uncovered **three critical mathematical bugs** and **fairness/memory traps** that MUST be fixed before implementation:

---

## 1. Bug #1: $\frac{L}{L_0}\exp(\beta_h \mu_h)$ Doubles Down on Length Dilution!
For a fixed $K$-residue binding pocket ($K \approx 15$) inside a protein of length $L$:
$$P_h(\mathcal{S}^* \mid i) = \frac{K e^{\beta_h s_{\text{pkt}}}}{\frac{L}{L_0} e^{\beta_h \mu_h} + K e^{\beta_h s_{\text{pkt}}} + (L - K)\cdot 1}.$$
Because the solvent barrier scales linearly with $L$, increasing protein length $100 \to 1200$ drops pocket occupancy from `0.946` to `0.591` (**−36% length dilution!**).
- **Exact Physical & Mathematical Fix**: In Langmuir adsorption, bulk-water solvent chemical potential is an **intensive constant** independent of non-binding receptor domains:
  $$Z_{\text{solv},h} = L_0 \exp(\beta_h \mu_h) \qquad (L_0 = 400 \text{ fixed constant, NOT } L_b!).$$
  With $\beta = 12, \mu = 0.25, K=15, s_{\text{pkt}}=0.65$: pocket occupancy is **`0.818`** at $L=100$ and **`0.799`** at $L=1200$ (**invariant within 1.9% across a $12\times$ length span!**), while non-binders ($y=0$) are strongly rejected ($\theta_{\text{null}} = 0.012$ at $L=100$, $0.130$ at $L=1200$).

## 2. Bug #2: $\theta^2$ Vanishing Gradient, $1/\sqrt{d}$ Collapse, & `LayerNorm` Erasing Null-Binding Rejection
1. **Remove duplicate $\theta_{h,i}$**: Since $\sum_j P_h(j|i) = \theta_{h,i}$, multiplying $\mathbf{z}_{h,i}$ by $\theta_{h,i}$ again yields $\propto \theta^2$ vanishing gradients.
2. **Restore $\mathcal{O}(1)$ variance with $\sqrt{d}$**: For $\hat{\mathbf{v}}, \hat{\mathbf{q}} \in \mathbb{S}^{d-1}$, $\|\hat{\mathbf{v}} \odot \hat{\mathbf{q}}\|_2 \approx 1/\sqrt{d}$. Use:
   $$\mathbf{z}_{h,i} = \sqrt{d}\,\tilde{\mathbf{v}}_{h,i} \odot \sum_{j=1}^{L_b} P_h(j \mid i)\,\tilde{\mathbf{q}}_{h,j}, \qquad \mathbf{f}_h = \frac{\sum_{i=1}^{N_b} M_{d,i}\,\mathbf{z}_{h,i}}{m_0 + \sum_{i=1}^{N_b} M_{d,i}\,\theta_{h,i}} \quad (m_0 = 4.0).$$
3. **Solvent-Pole Lifting (CRITICAL!)**: Applying `LayerNorm` directly to $\mathbf{f}$ (or projecting directly onto $\mathbb{S}^{127}$) is scale-invariant: $\text{LN}(\alpha \tilde{\mathbf{f}}) \equiv \text{LN}(\tilde{\mathbf{f}})$, which **amplifies tiny non-binder noise ($\mathbf{f} \to \mathbf{0}$) back to unit norm**, completely destroying null-binding rejection!
   - **Fix**: Never apply `LayerNorm` directly to $\mathbf{f}$. Lift through $\mathbf{h}_0 = \mathbf{W}_0 \mathbf{f} + \mathbf{b}_{\text{solv}}$ (learnable solvent pole bias $\mathbf{b}_{\text{solv}}$!) *before* residual `LayerNorm` blocks, so $\mathbf{f} \to \mathbf{0}$ maps every non-binder cleanly to a deterministic **Unbound Solvent Pole** $\hat{\mathbf{z}}_{\text{solv}} \in \mathbb{S}^{127}$.
4. **Fix `BINARY == 2` loss**: Recover `ell = score[:, 1] - score[:, 0]` in `loss_fn` so label smoothing $\varepsilon$ is active on cluster runs.

## 3. Fairness, Parameter Parity (`≤ 1.08M`), & Systems Fixes
- **Strict Controls**: Anchor primary benchmark at **`SOLVER.LR = 5e-5`**, **`≤ 1.08M` trainable params**, **exact `74-dim` canonical atoms** (no `GasteigerCharge` NaN risk, no duplicate `FormalCharge`), and **exact `1-layer ESM-2 35M` (`max_len=1022`)** (`esm_embed.py` cached table, zero-copy shared pointer across `train_model` / `ema_model` / `best_model`).
- **Zero Target-Test Peeking**: Never grid-search $(\mu, \varepsilon)$ on `cluster` splits where `val == target_test`. Use staggered multi-head initialization $\boldsymbol{\mu}^{(0)} = [0.15, 0.22, 0.30, 0.38]$, $\boldsymbol{\beta}^{(0)} = [6, 8, 10, 12]$, fixed $\varepsilon = 0.05$, and report **BOTH `Best-Epoch` AND `Epoch-100` stability + ECE**.
- **Clean Factorized Isolation**:
  - **Row 1 (`EquiBAN-Core` @ `LR=5e-5`, `74-dim`, `1-layer ESM 1022`)**: Isolates `EquiBAN` attention + Solvent-Pole Hyperspherical Head + `LayerNorm`-only hygiene.
  - **Row 2 (`EquiBAN + Bond/Dist Molecular Encoder` @ `LR=5e-5`, `≤ 1.08M` params)**: Isolates breaking the BindingDB random `0.9631` ceiling via bond/topological expressivity.
  - *(Note: If multi-layer ESM `{6,9,12}` is ever tested later, apply offline per-layer `F.layer_norm` before fp16 and deduplicate cache per dataset.)*
