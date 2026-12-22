# Round 1 Q1 Research Proposal: **ThermoBAN** (*Thermodynamically Calibrated Hyperspherical Pocket–Pharmacophore Transport Network*, `HaTinh-v3.0`)

---

## 1. Unified Theoretical Diagnosis of Failure Modes in `DrugBAN` and `HaTinh v2.0`

A line-by-line mathematical and code audit of `/home/exouser/DL` (`models.py`, `ban.py`, `hatinh.py`, `featurizer.py`, `dataloader.py`, `esm_embed.py`, `trainer.py`, `main.py`, `configs/*.yaml`, and `results/curves_biosnap.json`) reveals that the seemingly disparate empirical failures of `DrugBAN` and `HaTinh v2.0`—**(i)** the `0.9631` in-domain ceiling on **BindingDB random**, **(ii)** the epoch-10 overfitting collapse (`0.6664 → 0.6033` AUROC) on **BindingDB cluster**, and **(iii)** the severe probabilistic miscalibration / Test Loss explosion (`1.1385` on **BioSNAP cluster**, `0.7975` on **BindingDB cluster**, `0.6264` on **BioSNAP random**)—are NOT independent quirks. They are direct mathematical consequences of **six coupled structural pathologies**:

### Pathology 1: Unnormalized Quartic Positive-Orthant Bilinear Pooling & Extensive Size Variance (`ban.py:31-58`, `hatinh.py:199-219`)
In `BANMasked.forward` (`hatinh.py:210-218`):
1. **Quartic Norm Explosion**: `FCNet([128, 768], act='ReLU')` maps drug atoms $\mathbf{v}'_{b,i} \in \mathbb{R}_{\ge 0}^{768}$ and protein residues $\mathbf{q}'_{b,j} \in \mathbb{R}_{\ge 0}^{768}$, computes an **unnormalized** bilinear map (`softmax=False`, no $1/\sqrt{d}$ scaling, and in `BANMasked` not even `weight_norm` on `h_mat`, initialized $\mathcal{N}(0,1)$ so $\|\mathbf{h}_{\text{mat}}\|_2 \approx \sqrt{768} \approx 27.7$):
   $$\mathcal{A}_{b,h,i,j} = \sum_{c=1}^{768} H_{h,c}\, v'_{b,i,c}\, q'_{b,j,c} + b_h \in (-\infty, +\infty)$$
   and then multiplies $\mathcal{A}_{b,h,i,j}$ **a second time** by $v'_{b,i,c}$ and $q'_{b,j,c}$:
   $$z_{b,c} = \sum_{h=1}^{H} \sum_{i=1}^{N_b} \sum_{j=1}^{L_b} v'_{b,i,c}\, \mathcal{A}_{b,h,i,j}\, q'_{b,j,c}.$$
   Thus `fused` is a **4th-order (quartic) polynomial** in encoder activations whose variance scales as $\mathcal{O}(H^2 N_b^2 L_b^2 \|\mathbf{v}'\|^4 \|\mathbf{q}'\|^4)$.
2. **Extensive Size Variance $\propto N_b \cdot L_b$ vs. Intensive Binding Free Energy $\Delta G_{\text{bind}}$**: Dynamic masking (`vmask`, `qmask`) sums over $N_b \in [5, 290]$ atoms and $L_b \in [50, 1200]$ residues—introducing up to a **$35\times$ raw scale variance** purely from macromolecular size. Biophysically, $\Delta G_{\text{bind}} = -RT \ln K_d$ is an *intensive* thermodynamic quantity governed by a sparse binding pocket ($|\mathcal{S}^*| \approx 10\text{--}30$ contacting residues, i.e., $2\text{--}8\%$ of the protein), NOT an extensive sum over all $N_b \times L_b$ pairs.
3. **90%+ Non-Pocket Bulk Noise & `+ self.h_bias` Marginal Shortcut**: Summing unnormalized $\mathcal{A}_{b,h,i,j}$ across all $L_b$ residues integrates $>90\%$ non-binding bulk protein sequence noise. Worse, the scalar `+ self.h_bias` term (`hatinh.py:213`) produces $b_h (\sum_{i=1}^{N_b} v'_{b,i,c})(\sum_{j=1}^{L_b} q'_{b,j,c})$: whenever `FCNet` develops a quasi-constant positive channel on one modality, `BANMasked` degenerates into a **univariate protein/drug marginal shortcut** that memorizes source-cluster label rates within 10 epochs.
4. **Positive-Orthant ReLU Trap**: Ending `FCNet` with `ReLU` restricts $\mathbf{v}', \mathbf{q}' \in \mathbb{R}_{\ge 0}^{768}$, making coordinatewise bilinear products $v'_{i,c} q'_{j,c} \ge 0$ strictly non-negative and unable to represent signed physical chemistry (e.g., electrostatic $+ / -$ attraction vs. $+ / +$ repulsion, H-bond donor/acceptor complementarity vs. donor/donor clash).

### Pathology 2: Silent Config/Loss Bug (`DECODER.BINARY: 2`) & Logit-Norm Divergence Driving Catastrophic Test Loss (`hatinh.py:268-277`, `models.py:189-203`, `configs/HaTinh_v2.0_cluster.yaml`)
1. **Silent Bypass of `LOSS_RANK` and `LABEL_SMOOTH` in All Cluster Runs**: `HaTinh_v2.0_cluster.yaml` (and `v2.1/v2.2_cluster.yaml`) specifies `LOSS_RANK: 0.5` alongside `DECODER.BINARY: 2`. Yet `HaTinhTrainer.loss_fn` (`hatinh.py:269`) begins with:
   ```python
   if self.n_class != 1:
       return cross_entropy_logits(score, labels)
   ```
   Consequently, **`LOSS_RANK` and `LABEL_SMOOTH` were dead code (100% bypassed) in every cross-domain experiment**.
2. **Antagonism Between Unbounded Logits, Ranking Loss, and Test Loss (Calibration)**:
   - In `MLPDecoder` (`models.py:189-203`), 3 hidden layers (`256 → 512 → 512 → 128 → 1/2`) use `BatchNorm1d` with **zero dropout**. On separable training batches, unsmoothed cross-entropy has no finite minimizer ($\|\mathbf{w}_4\|_2 \to \infty$, Soudry et al., *JMLR* 2018).
   - In-domain (`BINARY: 1`), `LOSS_RANK` adds $0.5\,\text{softplus}(-(\ell_i^+ - \ell_j^-))$, which has **no finite margin** and actively accelerates logit norm inflation $|\ell| \to \infty$.
   - As verified in `results/curves_biosnap.json`: on **BioSNAP random (`v2.0`)**, `train_loss` drops to `0.0431`, `val_loss` hits its minimum `0.3916` at **epoch 12** (`val_auroc = 0.9100`), and then **diverges upward to `0.6252` at best-AUROC epoch 61 (`test_loss = 0.6264`) and `0.7125` at epoch 100**. On **BioSNAP cluster (`cl_v2.0`)**, `val_loss` explodes from `0.6235` (epoch 7) to **`1.1385` at best-AUROC epoch 49** (`1.5048` at epoch 100)—far worse than random guessing ($\ln 2 = 0.6931$)! Because AUROC is scale-invariant ($\ell \mapsto \alpha \ell$, $\alpha > 0$) while NLL (Test Loss) scales linearly with $\alpha$ on misclassified/shifted examples, unconstrained logit heads inevitably destroy calibration when checkpoints are selected by AUROC.

### Pathology 3: 1-WL Myopia, Unnormalized Adjacency, & Chemical Physics Blindness in `DrugGCN` (`featurizer.py:48-79`, `hatinh.py:86-120`) — Explaining the `0.9631` Ceiling on BindingDB Random!
1. **Why `HaTinh v2.0` Gained `+0.0000` AUROC on BindingDB Random (`0.9631` vs `0.9631`)**: BindingDB consists of medicinal chemistry **congeneric series**—dozens of structurally analogous ligands assayed against the *exact same* target protein. In a random split, target proteins in `test.csv` are already seen in `train.csv`; replacing `ProteinCNN` with `ESM-2` adds zero discriminating information among 40 analogs tested on the *same* kinase! Discrimination depends entirely on fine-grained molecular pharmacophore & stereochemical differences, yet `HaTinh v2.0` (`TYPED_BONDS: False`) used the exact same blind 3-layer `DrugGCN` as `DrugBAN`:
   - **Bond-Type & Stereo Erasure**: Single, double, triple, aromatic, conjugated, ring, and E/Z bonds are all collapsed to `adj[u,v] = 1`. A C–C single bond and a C=O carbonyl acceptor are indistinguishable!
   - **Stereochemistry & Ring-Cycle Blindness**: R/S chirality (often $100\text{--}1000\times$ $K_i$ cliff!) is ignored; a 3-layer 1-WL GNN provably cannot detect or count rings of size $\ge 5$ (cyclopentyl, phenyl, indole, quinazoline) and cannot pass messages beyond **3 bonds** (whereas drug diameters span $10\text{--}18$ bonds, e.g., kinase hinge warhead to allosteric tail).
   - **Missing Causal Binding Physics**: Explicit H-bond donor/acceptor roles, partial charges, atomic LogP/hydrophobicity, molar refractivity, and TPSA are absent.
   - **Unnormalized Adjacency (`num_self_loops=2`)**: `agg = bmm(adj, h @ W)` lacks degree normalization ($\mathbf{D}^{-1/2}\tilde{\mathbf{A}}\mathbf{D}^{-1/2}$), amplifying high-degree atoms exponentially across layers.
2. **Why `R-GCN` (`v2.1`) Dropped BindingDB Cluster AUROC (`0.6664 → 0.6229`)**: Allocating 5 independent $128 \times 128$ dense matrices (`GCNLayerM`, $5\times$ GNN parameters) without edge-feature sharing starves rare bond types (e.g., triple bonds) of gradients and overfits to source-cluster bond compositions while remaining 3-hop myopic.

### Pathology 4: ESM-2 Final-Layer Subfamily Overfitting, Unscaled Masking Expectation Shift, & C-Terminal Truncation (`esm_embed.py:6-28`, `hatinh.py:169-196`, `dataloader.py:37`)
1. **Expectation-Mismatch Bug in `ESM_AUG` & `AUG_ATOM`**: In `ProteinESM.forward` (`hatinh.py:187-189`), `e = e * (rand >= aug)` masks tokens **without inverted dropout scaling $\frac{1}{1 - p}$** and applies `self.ln(e)` *after* zeroing (turning masked vectors into non-zero bias $\boldsymbol{\beta}$). `dataloader.py:37` similarly omits $\frac{1}{1 - p_{\text{atom}}}$. At test time, feature norms jump by $\frac{1}{1-p}$ (for `ESM_AUG = 0.3`, $1.428\times$), which inside the quadratic-in-$q$ `BANMasked` inflates test logits by $(1.428)^2 \approx 2.04\times$—**directly explaining why `ESM_AUG = 0.3` blew up BindingDB cluster Test Loss from `0.7975` to `0.8677` (`REPORT.md` §3.3)**!
2. **Final-Layer Phylogenetic Memorization**: `esm_embed.py` extracts only `last_hidden_state` (layer 12 in 35M; layer 30 in 150M `v2.2`), which is specialized for MLM token reconstruction and encodes fine taxonomic/subfamily identity rather than conserved intermediate-layer 3D structural contact geometry—explaining why larger `ESM-2 150M` (`v2.2`) overfit by epoch 5 (`0.6306` vs `0.6664`).
3. **Unnecessary 1022 Truncation**: `esm_embed.py` truncates sequences at `max_len=1022` even though ESM-2 uses **Rotary Position Embeddings (RoPE)** and `integer_label_protein` uses `max_length=1200`, cutting off C-terminal catalytic/kinase domains in proteins of length $1023\text{--}1200$.

### Pathology 5: Pervasive `BatchNorm` Covariate Shift, Unfiltered `AdamW` Decay, & `deepcopy` VRAM Bloat (`hatinh.py:67-74, 265`, `main.py:150`, `trainer.py:133`)
1. **10 `BatchNorm1d` Layers Under Cluster Shift**: `HaTinh v2.0` uses `MaskedBN` (6 layers) + `BatchNorm1d` (4 layers in `BANMasked` & `MLPDecoder`). At `eval()`, frozen source-domain running moments $(\mu_{\text{src}}, \sigma^2_{\text{src}})$ mis-center and mis-scale target-cluster molecules and proteins, shifting decision thresholds and inflating Test Loss. Moreover, `HaTinhTrainer._ema_update()` (`hatinh.py:265`) copies raw online BN buffers onto smooth EMA weights.
2. **Weight Decay on Normalization Scales**: `AdamW(model.parameters(), weight_decay=WD)` (`main.py:150`) decays `LayerNorm`/`BatchNorm` $\gamma$ weights and biases toward zero (explaining why `WD = 0.05` degraded AUROC from `0.6664` to `0.6500`).
3. **Systems Bug**: `copy.deepcopy(self.model)` (`trainer.py:133`) clones the GPU-resident `esm_table` buffer every best epoch.

---

## 2. Core Theoretical Contribution & Mathematical Formulation: **ThermoBAN**

We propose **ThermoBAN** (*Thermodynamically Calibrated Hyperspherical Pocket–Pharmacophore Transport Network*), a unified architecture and learning objective in which **every module is derived from statistical mechanics of ligand–pocket binding and hyperspherical statistical learning**:

```
SMILES ──► Physicochemical + Stereo + Ring + RWSE + BFS Geodesics
           └──► PharmGT (4-Layer Edge-Gated Geodesic Graph Transformer, LN) ──► H_d [B, N, D]
                                                                                     │
                                                                                     ▼
                                                                   ThermoAttention (Boltzmann Solvent-Sink
                                                                   Hyperspherical Cross-Transport on S^{d_h-1})
                                                                                     ▲
                                                                                     │
Protein ─► Frozen ESM-2 35M Multi-Layer {6,9,12} + 8-D AA Physics                    │
           └──► StructESM (LayerMix + InvertedDrop + Multi-Scale Gated Conv, LN) ► H_p [B, L, D]
                                                                                     │
                                                                                     ▼
                                                     Intensive Pocket + Ligand + Multiplicative Context f [B, 256]
                                                                                     │
                                                                                     ▼
                                                     HypersphericalCalibratedDecoder (z_hat, w_hat in S^{127})
                                                     Angular Cosine c_b = <w_hat, z_hat_b>  ──► L_rank(c) [AUROC]
                                                     Bounded Logit  l_b = s * c_b + b_0     ──► L_BCE^eps(l) [Calib]
```

### 2.1 Scaffold-Invariant Pharmacophore & Geodesic Graph Transformer (`PharmGT`)
For a molecular graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with $|\mathcal{V}| = N_b$:
- **Causal Physicochemical & Topological Node Features ($\mathbf{x}_v \in \mathbb{R}^{100}$)**:
  1. Canonical 74-dim atom representation (`featurizer.py`).
  2. **6-dim Pharmacophore Role Vector** (RDKit chemical features / SMARTS): `[HBondDonor, HBondAcceptor, AcidicNegIonizable, BasicPosIonizable, Hydrophobic, AromaticAtom]`. Unlike raw scaffold IDs, these physical binding primitives are **domain-invariant across scaffold clusters**.
  3. **6-dim Ring-Cycle Profile & 3-dim Chirality**: `[IsInRing, InRing3, InRing4, InRing5, InRing6, InRing7Plus]` + `[ChiralCW, ChiralCCW, ChiralUnspecified]` (resolving R/S enantiomer activity cliffs on BindingDB).
  4. **5-dim Continuous Atomic Biophysics** (clamped & standardized): `[GasteigerCharge, CrippenLogP, CrippenMR, TPSA_Contrib, LabuteASA_Contrib]`.
  5. **6-dim Random-Walk Structural Encoding (RWSE)**: $\mathbf{r}_v = \big[(\mathbf{D}^{-1}\mathbf{A})^k_{vv}\big]_{k=1}^6$, provably exceeding 1-WL expressivity by counting all closed walks / fused ring cycles of lengths $3\dots 6$ through atom $v$.
- **Bond Physics ($\mathbf{e}_{uv} \in \mathbb{R}^{10}$)** & **Geodesic Matrix ($\mathbf{D}_{\text{sp}} \in \{0,\dots,16\}^{N_b \times N_b}$)**:
  `[Single, Double, Triple, Aromatic, IsConjugated, IsInRing, StereoNone, StereoAny, StereoZ, StereoE]`, plus exact all-pairs shortest-path topological distances $d_{\text{sp}}(u,v) = \min(\text{dist}(u,v), 15)$ ($16$ if disconnected).
- **4-Layer Parallel Local Edge-Gated MPNN + Global Geodesic Attention (`PharmGT`)**:
  With symmetric degree normalization $\hat{A}_{vu} = \frac{A_{vu}}{\sqrt{(\text{deg}(v)+1)(\text{deg}(u)+1)}}$ and shared low-parameter edge embeddings $\mathbf{E}_{vu} = \mathbf{W}_e \mathbf{e}_{vu} \in \mathbb{R}^D$:
  $$\mathbf{m}_v^{\text{loc},(l)} = \sum_{u \in \mathcal{N}(v)} \hat{A}_{vu}\, \sigma\!\left(\mathbf{W}_{g1}^{(l)}\mathbf{h}_v^{(l-1)} + \mathbf{W}_{g2}^{(l)}\mathbf{h}_u^{(l-1)} + \mathbf{E}_{vu}\right) \odot \left(\mathbf{W}_{\text{val}}^{(l)}\mathbf{h}_u^{(l-1)} + \mathbf{E}_{vu}\right),$$
  $$\alpha_{v,u}^{(l,h)} = \text{softmax}_{u \in \mathcal{V}}\!\left(\frac{\langle \mathbf{q}_{v}^{(l,h)}, \mathbf{k}_{u}^{(l,h)} \rangle}{\sqrt{d_g}} + \psi^{\text{sp}}_{h}\!\big(d_{\text{sp}}(v,u)\big) + \boldsymbol{\psi}^{\text{bond},\top}_{h}\mathbf{e}_{vu}\right), \quad \mathbf{m}_v^{\text{geo},(l)} = \mathbf{W}_O^{(l)}\Big\|_{h=1}^{H_g} \sum_{u \in \mathcal{V}} \alpha_{v,u}^{(l,h)} \mathbf{v}_u^{(l,h)},$$
  $$\tilde{\mathbf{h}}_v^{(l)} = \text{LN}\!\left(\mathbf{h}_v^{(l-1)} + \text{Drop}(\mathbf{m}_v^{\text{loc},(l)}) + \text{Drop}(\mathbf{m}_v^{\text{geo},(l)})\right), \quad \mathbf{h}_v^{(l)} = \text{LN}\!\left(\tilde{\mathbf{h}}_v^{(l)} + \text{Drop}\!\left(\text{SwiGLU}^{(l)}(\tilde{\mathbf{h}}_v^{(l)})\right)\right).$$

### 2.2 Multi-Layer Structural ESM-2 + Biophysical Gated Encoder (`StructESM`)
Using the **exact same frozen 35M checkpoint** (`facebook/esm2_t12_35M_UR50D`, RoPE-enabled up to `max_len = 1200` so C-terminal domains are never truncated):
1. **Structural LayerMix + Physicochemical Anchor**: Pre-extract per-layer LayerNorm'd representations from intermediate-to-final layers $\mathcal{M} = \{6, 9, 12\}$ ($\mathbf{E}_{b,j,m} \in \mathbb{R}^{480}$), form learnable convex combination $\bar{\mathbf{e}}_{b,j} = \sum_{m \in \mathcal{M}} \pi_m \mathbf{E}_{b,j,m}$ ($\boldsymbol{\pi} = \text{softmax}(\tilde{\boldsymbol{\pi}})$), and concatenate an **8-dim standardized AA biophysical vector** $\boldsymbol{\phi}_{\text{aa}}(r_{b,j})$ (`[Hydropathy, NetCharge, Polarity, Volume, HBD, HBA, Aromatic, BackboneFlex]`) $\implies \mathbb{R}^{488}$.
2. **Expectation-Exact Inverted Masking**: Apply `LayerNorm(488)` *first*, then during training apply inverted residue-token dropout $\mathbf{u}_{b,j} = \frac{\xi_{b,j}}{1 - p_{\text{tok}}} \text{LN}(\tilde{\mathbf{e}}_{b,j})$ ($\xi_{b,j} \sim \text{Bernoulli}(1 - p_{\text{tok}})$), guaranteeing $\mathbb{E}_{\text{train}}[\mathbf{u}_{b,j}] \equiv \mathbf{u}_{b,j}^{\text{eval}}$ with zero test-time norm jump.
3. **Multi-Scale Gated Dilated Residual Conv Stack**: Project $488 \to 128$ and apply 3 zero-pad-masked **Gated Dilated Conv1d** blocks (`kernel=5`, `dilations=(1, 3, 9)` $\implies$ receptive field = **53 residues**, `SiLU` multiplicative gate, `Dropout(0.15)`, `LayerNorm(128)`), suppressing disordered background loops while capturing complete 3D pocket motifs.

### 2.3 Thermodynamic Boltzmann Solvent-Sink Hyperspherical Transport (`ThermoAttention`)
Let $\mathbf{H}_d \in \mathbb{R}^{B \times N \times D}$ and $\mathbf{H}_p \in \mathbb{R}^{B \times L \times D}$ ($D=128$). Across $H = 4$ interaction heads ($d_h = 64$, total interaction width $H d_h = 256$):
1. **Bipolar Hyperspherical Query/Key & Zero-Centered Value Projections**:
   $$\hat{\mathbf{u}}_{b,h,i} = \frac{\mathbf{W}_{u,h}\mathbf{H}_{d,b,i}}{\|\mathbf{W}_{u,h}\mathbf{H}_{d,b,i}\|_2 + \epsilon} \in \mathbb{S}^{d_h - 1}, \qquad \hat{\mathbf{v}}_{b,h,j} = \frac{\mathbf{W}_{v,h}\mathbf{H}_{p,b,j}}{\|\mathbf{W}_{v,h}\mathbf{H}_{p,b,j}\|_2 + \epsilon} \in \mathbb{S}^{d_h - 1},$$
   $$\tilde{\mathbf{u}}_{b,h,i} = \text{LN}_u(\mathbf{V}_{u,h}\mathbf{H}_{d,b,i}) \in \mathbb{R}^{d_h}, \qquad \tilde{\mathbf{v}}_{b,h,j} = \text{LN}_v(\mathbf{V}_{v,h}\mathbf{H}_{p,b,j}) \in \mathbb{R}^{d_h}.$$
2. **Bounded Pairwise Affinity & Length-Calibrated Solvent Reference Sink**:
   With smooth bounded inverse-temperature $\tau_h = \tau_{\max}\sigma(\tilde{\tau}_h) \in (0, 16]$:
   $$S_{b,h,i,j} = \tau_h \langle \hat{\mathbf{u}}_{b,h,i},\, \hat{\mathbf{v}}_{b,h,j} \rangle \in [-\tau_h, +\tau_h].$$
   $$P_{b,h,i,j}^{\text{d}\to\text{p}} = \frac{M_{p,b,j}\exp(S_{b,h,i,j})}{\exp\!\big(\mu_h^{\text{solv}} + \beta_h \ln(L_b / L_0)\big) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(S_{b,h,i,j'})}, \qquad \omega_{b,h,i}^{\text{bound}} = \sum_{j=1}^{L_b} P_{b,h,i,j}^{\text{d}\to\text{p}} \in (0, 1),$$
   $$P_{b,h,j,i}^{\text{p}\to\text{d}} = \frac{M_{d,b,i}\exp(S_{b,h,i,j})}{\exp(\mu_h^{\text{apo}}) + \sum_{i'=1}^{N_b} M_{d,b,i'}\exp(S_{b,h,i',j})}, \qquad \omega_{b,h,j}^{\text{pocket}} = \sum_{i=1}^{N_b} P_{b,h,j,i}^{\text{p}\to\text{d}} \in (0, 1).$$
3. **Dual Intensive Pocket–Pharmacophore Bilinear Readout & Multiplicative Context**:
   Let $\bar{\mathbf{v}}_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h,i,j}^{\text{d}\to\text{p}} \tilde{\mathbf{v}}_{b,h,j}$ and $\bar{\mathbf{u}}_{b,h,j} = \sum_{i=1}^{N_b} P_{b,h,j,i}^{\text{p}\to\text{d}} \tilde{\mathbf{u}}_{b,h,i}$:
   $$\mathbf{f}_{b,h}^{\text{lig}} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\left(\tilde{\mathbf{u}}_{b,h,i} \odot \bar{\mathbf{v}}_{b,h,i}\right), \qquad \mathbf{f}_{b,h}^{\text{pkt}} = \frac{1}{1 + \sum_{j=1}^{L_b} \omega_{b,h,j}^{\text{pocket}}}\sum_{j=1}^{L_b} M_{p,b,j}\,\omega_{b,h,j}^{\text{pocket}}\left(\tilde{\mathbf{v}}_{b,h,j} \odot \bar{\mathbf{u}}_{b,h,j}\right).$$
   Occupancy-weighted global unit embeddings $\hat{\mathbf{g}}_{d,b}, \hat{\mathbf{g}}_{p,b} \in \mathbb{S}^{127}$, multiplicative context $\mathbf{f}_b^{\text{ctx}} = \hat{\mathbf{g}}_{d,b} \odot \hat{\mathbf{g}}_{p,b} \in \mathbb{R}^{128}$, and 4 thermodynamic scalars per head $\mathbf{t}_{b,h} = \big[\bar{\omega}_{b,h}^{\text{bound}},\, \frac{1}{L_b}\sum_j \omega_{b,h,j}^{\text{pocket}},\, \max_j \omega_{b,h,j}^{\text{pocket}},\, \text{LSE}_{i,j}(S_{b,h,i,j}) - \ln(N_b L_b)\big]$. Projecting $[\mathbf{f}_b^{\text{lig}} \,\|\, \mathbf{f}_b^{\text{pkt}} \,\|\, \mathbf{f}_b^{\text{ctx}} \,\|\, \mathbf{t}_b] \in \mathbb{R}^{656} \to \text{LN}(\mathbf{W}_f(\cdot)) \in \mathbb{R}^{256}$.

> **Proposition 1 (Intensive Size Invariance, Null-Binding Rejection, & Bulk-Noise Suppression).**
> *(a) Every component of $\mathbf{f}_b$ satisfies $\|\mathbf{f}_{b,h}^{\text{lig}}\|_2 = \mathcal{O}(1)$ and $\|\mathbf{f}_{b,h}^{\text{pkt}}\|_2 = \mathcal{O}(1)$ uniformly for all $(N_b, L_b) \in \mathbb{N}^2$.*
> *(b) For non-binding pairs ($S_{b,h,i,j} \ll \mu_h^{\text{solv}}, \mu_h^{\text{apo}}$), $\omega_{b,h,i}^{\text{bound}} \to 0$ and $\omega_{b,h,j}^{\text{pocket}} \to 0$, smoothly driving $\mathbf{f}_{b,h}^{\text{lig}}, \mathbf{f}_{b,h}^{\text{pkt}} \to \mathbf{0}$.*
> *(c) For a protein of length $L_b$ with fixed active pocket $\mathcal{S}^*$ and bulk noise $\mathbb{E}[\exp(S_{\text{bg}})] = c_0$, $\beta_h = 1$ stabilizes the pocket-to-background partition ratio as $L_b \to \infty$.*

### 2.4 Orthogonalized Hyperspherical Ranking & Calibration Head (`HypersphericalCalibratedDecoder`)
A 2-block LayerNorm-SwiGLU Residual MLP with Dropout maps $\mathbf{f}_b \in \mathbb{R}^{256} \to \mathbf{z}_b \in \mathbb{R}^{128}$, projected onto $\mathbb{S}^{127}$:
$$\hat{\mathbf{z}}_b = \frac{\mathbf{z}_b}{\|\mathbf{z}_b\|_2 + \epsilon} \in \mathbb{S}^{127}, \qquad \hat{\mathbf{w}} = \frac{\mathbf{w}}{\|\mathbf{w}\|_2 + \epsilon} \in \mathbb{S}^{127}, \qquad c_b = \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle \in [-1, +1],$$
$$\ell_b = s \cdot c_b + b_0, \qquad s = s_{\max}\sigma(\tilde{s}) \in (0, 10].$$

Unified four-term objective:
$$\mathcal{L}_{\text{ThermoBAN}} = \mathcal{L}_{\text{BCE}}^{(\varepsilon)}(\boldsymbol{\ell}, \mathbf{y}) + \lambda_{\text{rank}}\,\mathcal{L}_{\text{rank}}(\mathbf{c}, \mathbf{y}) + \lambda_{\text{align}}\,\mathcal{L}_{\text{align}}(\hat{\mathbf{G}}_d, \hat{\mathbf{G}}_p, \mathbf{y}) + \lambda_{\text{pkt}}\,\mathcal{L}_{\text{pkt}}(\boldsymbol{\omega}^{\text{pocket}}).$$

> **Proposition 2 (Exact Orthogonalization of Ranking and Probability Calibration).**
> *Because $\mathcal{L}_{\text{rank}}$ depends solely on angular cosines $c_b \in [-1, 1]$, $\frac{\partial \mathcal{L}_{\text{rank}}}{\partial s} \equiv 0$ and $\frac{\partial \mathcal{L}_{\text{rank}}}{\partial b_0} \equiv 0$, separating ranking sharpness from Bayes-calibrated log-odds scaling.*

> **Proposition 3 (Invariance Against Univariate Marginal Shortcuts).**
> *Additive marginal shortcuts $g(d,p) = \psi_d(d) + \psi_p(p)$ cancel in the denominators of $\mathcal{L}_{\text{align}}$ and cannot be formed by purely multiplicative cross-modal fusion.*

### 2.5 Non-DA vs. Principled UDA (`target_train.csv`)
- **Primary (`ThermoBAN`, `DA.USE = False`)**: Strictly source-only, zero access to `target_train.csv`.
- **Optional (`ThermoBAN-UDA`, `DA.USE = True`)**: Closed-form Hyperspherical CORAL + Margin-Filtered Information Maximization on `target_train.csv`.

---

## 3. Exact Implementation Specification
- **Drug**: 100-dim atom + 10-dim bond + BFS shortest paths $\to$ 4-layer `PharmGT` (`~525K` params).
- **Protein**: Frozen ESM-2 35M layers `{6,9,12}` (`max_len=1200`) + 8-dim AA physics $\to$ `StructESM` (`~395K` params).
- **Interaction**: `ThermoAttention` ($H=4, d_h=64$, `~340K` params).
- **Decoder**: `HypersphericalCalibratedDecoder` (`~205K` params).
- **Total**: `~1.46M` trainable params, 0 `BatchNorm` layers.
- **Optimization**: Decoupled AdamW (`WD=0.02` random / `0.05` cluster; `0.0` on norms/biases/scales), Peak `LR = 1.5e-4` (random) / `1.0e-4` (cluster), 5-epoch warmup + cosine to `1e-6`, clip `2.0`, `EMA = 0.998`, 100 epochs, seed 42.

---

## 4. Falsifiable Hypotheses & Ablation Predictions
- **H1**: `PharmGT` breaks BindingDB random `0.9631` ceiling $\to \ge 0.968\text{--}0.974$ AUROC.
- **H2**: Orthogonalized hyperspherical head slashes Test Loss across all 4 benchmarks (`BioSNAP cluster: 1.1385 → <0.56`, `BindingDB cluster: 0.7975 → <0.62`, `BioSNAP random: 0.6264 → <0.36`, `BindingDB random: 0.3437 → <0.25`).
- **H3**: Eliminating BN shift + marginal shortcuts + final-layer ESM memorization stops BindingDB cluster epoch-10 collapse (`0.6664 → >= 0.720–0.765` AUROC) and boosts BioSNAP cluster (`0.7895 → >= 0.825–0.855`).
- **H4**: Solvent-sink concentrates $>75\%$ protein attention on $<12\%$ residues and drives $\omega^{\text{bound}} \ll 0.3$ on negatives.
- **H5**: Multi-layer ESM `{6,9,12}` learns $\pi_6 + \pi_9 > 0.4$ and improves cluster AUROC by $\ge 0.015$.
- **H6**: Balanced Sensitivity/Specificity and uniform superiority across Acc/F1/Prec/Sens/Spec.
- **H7**: Optional `ThermoBAN-UDA` adds $+0.010\text{--}0.025$ AUROC on cluster splits without CDAN oscillation.
