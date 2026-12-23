# Đặc Tả Chốt Vòng 1: **EquiBAN** (*Bilinear Attention Bể Dung Môi Chính Tắc Lớn Với Hiệu Chuẩn Siêu Cầu Chuẩn Chặn*)

Toàn bộ yêu cầu chặn từ **Phản Biện Độc Lập #1** ([02_critic_theory_review.md](02_critic_theory_review.md) & [02b_critic_equiban_review.md](02b_critic_equiban_review.md)) đã được giải quyết dứt điểm:

- **Một hàm mất mát duy nhất** ($`\mathcal{L}_{\text{BCE}}^{(\varepsilon)}`$, thống nhất `DECODER.BINARY = 1` ở mọi split — không trộn loss phụ).
- **Đối chứng công bằng**: `SOLVER.LR = 5e-5`, `MAX_EPOCH = 100`, `BATCH_SIZE = 64` (random) / `32` (cluster), `SEED = 42`, **`1,047,978` (`1.048M ≤ 1.08M`) tham số huấn luyện** (ít hơn cả `DrugBAN` `1.072M` và `HaTinh v2.0` `1.081M`), **`0` tầng `BatchNorm`**.
- **Đầu vào ngang nhau**: đúng `74-D` nguyên tử chuẩn từ `featurizer.py` + `4` loại liên kết sẵn có + RWSE & khoảng cách BFS tính thuần từ ma trận kề $`\mathbf{A}`$ (không thêm descriptor RDKit, không rủi ro `NaN` từ `GasteigerCharge`); đúng bảng `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`) qua tham chiếu không sao chép `FrozenTableRef`.
- **Toán học đã sửa hoàn chỉnh**: tỷ lệ dung môi bậc nhất $`\mathcal{O}(\gamma)`$ (loại bỏ lỗi suy giảm bậc hai $`\omega^2`$), readout tâm 0 phương sai đơn vị $`\text{LN}_{\text{no-aff}}`$ (loại bỏ suy giảm $`1/\sqrt{d}`$), Nâng Cực Dung Môi (`W_1 f + b_1` trước `LN1`), và 3 Mệnh đề chính xác, trung thực.

---

## 1. Tóm Tắt Ý Tưởng & Các Đảm Bảo Lý Thuyết Đã Sửa

### Cốt Lõi Trong 3 Câu

`DrugBAN` (*Nature Machine Intelligence*, 2023) gộp tổng bậc 4 không chuẩn hóa trong miền không âm (`ReLU`) $`\sum_{i=1}^{N_b}\sum_{j=1}^{L_b} \mathbf{v}'_i (\mathbf{h}^\top(\mathbf{v}'_i \odot \mathbf{q}'_j) + b) \mathbf{q}'_j`$ trên mọi cặp nguyên tử–residue $`N_b \times L_b`$, đưa qua 10 tầng `BatchNorm` tới đầu logit tuyến tính không chặn. Cách làm này đánh đồng gắn kết túi cục bộ với kích thước toàn phân tử ($`N_b L_b`$), tích hợp > 90% nhiễu chuỗi nền, trượt phân phối khi đổi cụm và làm chuẩn logit phình vô hạn ($`\lVert\mathbf{w}\rVert \to \infty`$) khiến Test Loss tăng vọt (`0.74 → 1.14` ở `HT v2.0`). **EquiBAN** thay bilinear pooling không chuẩn hóa bằng **Grand-Canonical (Langmuir) Solvent-Sink Attention** trên đặc trưng `LayerNorm` tâm 0, dẫn vào **Bộ Phân Loại Siêu Cầu Chuẩn Chặn** dưới **duy nhất 1 hàm BCE làm mượt nhãn**, đồng thời nâng cấp `DrugGCN` trong đúng ngân sách `1.08M` tham số bằng tô-pô đồ thị thuần và điều chế liên kết chia sẻ.

### Công Thức Toán Học Hoàn Chỉnh

#### A. Bilinear Attention Bể Dung Môi Chính Tắc Lớn (`GrandCanonicalBAN`)

Cho biểu diễn nguyên tử $`\mathbf{H}_d \in \mathbb{R}^{B \times N \times 128}`$ (mask $`M_d`$, $`N_b = \sum_i M_{d,b,i}`$) và biểu diễn residue $`\mathbf{H}_p \in \mathbb{R}^{B \times L \times 128}`$ (mask $`M_p`$, $`L_b = \sum_j M_{p,b,j}`$), trên $`H = 4`$ head chiều $`d_h = 64`$ ($`H d_h = 256`$):

1. **Query/Key trên siêu cầu đơn vị & Value tâm 0 phương sai 1** (mọi phép chiếu không bias):

```math
\begin{aligned}
\hat{\mathbf{q}}_{b,h,i} &= \frac{\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}}{\lVert\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}\rVert_2 + \epsilon} \in \mathbb{S}^{63}, &
\hat{\mathbf{k}}_{b,h,j} &= \frac{\mathbf{W}_{k,h}\mathbf{h}_{p,b,j}}{\lVert\mathbf{W}_{k,h}\mathbf{h}_{p,b,j}\rVert_2 + \epsilon} \in \mathbb{S}^{63}, \\
\tilde{\mathbf{u}}_{b,h,i} &= \text{LN}_{\text{no-aff}}(\mathbf{W}_{u,h}\mathbf{h}_{d,b,i}) \in \mathbb{R}^{64}, &
\tilde{\mathbf{v}}_{b,h,j} &= \text{LN}_{\text{no-aff}}(\mathbf{W}_{v,h}\mathbf{h}_{p,b,j}) \in \mathbb{R}^{64},
\end{aligned}
```

trong đó $`\text{LN}_{\text{no-aff}}`$ là `nn.LayerNorm(64, elementwise_affine=False)` (kỳ vọng đúng `0`, độ lệch chuẩn đúng `1`, $`\lVert\tilde{\mathbf{u}}\rVert_2 = \lVert\tilde{\mathbf{v}}\rVert_2 = \sqrt{d_h} = 8`$).

2. **Hàm phân hoạch Langmuir cạnh tranh bể dung môi**: Với nghịch đảo nhiệt độ chặn $`\tau_h = \tau_{\max}\,\sigma(2\tilde{\tau}_h) \in (0, 20]`$ và cosin cặp $`s_{b,h,i,j} = \langle \hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j} \rangle \in [-1, 1]`$:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(\tau_h\, s_{b,h,i,j})}{Z_{\text{solv}}(L_b, \mu_h) + \sum_{j'=1}^{L} M_{p,b,j'}\exp(\tau_h\, s_{b,h,i,j'})}, \qquad \omega_{b,h,i} = \sum_{j=1}^{L} P_{b,h}(j \mid i) \in (0, 1),
```

trong đó chế độ mặc định `solvent_mode="length"` dùng $`Z_{\text{solv}} = L_b \exp(\mu_h)`$ (độ chiếm dụng không gắn bất biến tuyệt đối theo $`L_b`$ và $`\omega^{(0)} = 0.50`$ ở bước 0 với mọi $`L_b`$; công tắc ablation `solvent_mode="const"` dùng $`L_0 \exp(\mu_h)`$ với $`L_0 = 400`$ để đối chứng trực tiếp trong Chẩn đoán #1).

3. **Readout nội tại bậc nhất (không còn lỗi** $`\omega^2`$): Đặt $`\bar{\mathbf{v}}_{b,h,i} = \sum_{j=1}^{L} P_{b,h}(j \mid i)\,\tilde{\mathbf{v}}_{b,h,j}`$, $`\mathbf{r}_{b,h} = \sum_{i=1}^{N} M_{d,b,i}(\tilde{\mathbf{u}}_{b,h,i} \odot \bar{\mathbf{v}}_{b,h,i})`$, và độ chiếm dụng ligand trung bình $`\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N} M_{d,b,i}\,\omega_{b,h,i} \in (0, 1)`$:

```math
\mathbf{f}_{b,h} = \gamma_{b,h}\cdot \text{LN}_{\text{no-aff}}(\mathbf{r}_{b,h}) \in \mathbb{R}^{64}, \qquad \mathbf{f}_b = \text{concat}_{h=1}^{4}\, \mathbf{f}_{b,h} \in \mathbb{R}^{256}.
```

- **Khởi tạo chuẩn**: $`\tau_h^{(0)} = \sqrt{d_h} = 8.0`$ ($`\tilde{\tau}_h^{(0)} = \frac{1}{2}\text{logit}(8/20) = -0.2027`$), $`\mu_h^{(0)} = \mu_0 = 0.50 \implies \omega_{b,h,i}^{(0)} \approx 0.50`$ và độ lệch chuẩn từng tọa độ ≈ 0.50 đồng đều với mọi $`(N_b, L_b)`$.

> **Mệnh đề 1 (Chặn chuẩn nội tại & Độ chiếm dụng không gắn bất biến độ dài).**
> (a) Với mọi $`(N_b, L_b) \in \mathbb{N}^2`$, $`\lVert\mathbf{f}_{b,h}\rVert_2 \le \sqrt{d_h}\,\gamma_{b,h} \lt \sqrt{d_h}`$, loại bỏ phương sai phụ thuộc kích thước $`\mathcal{O}(N_b L_b \lVert\mathbf{v}'\rVert^2 \lVert\mathbf{q}'\rVert^2)`$ của `BANLayer`. Khi $`\gamma_{b,h} \to 0`$ trên mẫu không gắn, $`\lVert\mathbf{f}_{b,h}\rVert_2`$ suy giảm bậc nhất $`\mathcal{O}(\gamma_{b,h})`$ với gradient không triệt tiêu $`\frac{\partial \mathbf{f}_{b,h}}{\partial \gamma_{b,h}} = \text{LN}_{\text{no-aff}}(\mathbf{r}_{b,h})`$ có chuẩn $`\mathcal{O}(1)`$.
> (b) Dưới $`Z_{\text{solv}} = L_b e^{\mu_h}`$, trên mọi protein không gắn dài $`L_b`$ có trung bình nền $`\frac{1}{L_b}\sum_{j=1}^{L_b} e^{\tau_h s_{b,h,i,j}} = c_0`$, độ chiếm dụng không gắn $`\omega_{\text{null}} = \frac{c_0}{e^{\mu_h} + c_0}`$ độc lập hoàn toàn với $`L_b`$, trong khi túi gắn hoạt động $`K`$ residue với độ khớp $`s^*`$ đạt $`\omega \to 1`$ khi $`K e^{\tau_h s^*} \gg L_b(e^{\mu_h} + c_0)`$.

#### B. Bộ Phân Loại Siêu Cầu Nâng Cực Dung Môi & Một Hàm Mất Mát Hiệu Chuẩn (`HypersphericalClassifier`)

Phép chiếu tuyến tính với bias cực dung môi khác không $`\mathbf{b}_1`$ thực hiện **trước** `LayerNorm` (Nâng Cực Dung Môi — giúp $`\mathbf{f}_b \to \mathbf{0}`$ ánh xạ trơn về cực dung môi xác định $`\hat{\mathbf{z}}(\mathbf{0}) \in \mathbb{S}^{127}`$ thay vì khuếch đại nhiễu):

```math
\begin{aligned}
\mathbf{h}_{1,b} &= \text{Drop}\!\left(\text{GELU}\!\left(\text{LN}_1(\mathbf{W}_1 \mathbf{f}_b + \mathbf{b}_1)\right)\right) \in \mathbb{R}^{256}, &
\hat{\mathbf{z}}_b &= \frac{\mathbf{W}_2 \mathbf{h}_{1,b} + \mathbf{b}_2}{\lVert\mathbf{W}_2 \mathbf{h}_{1,b} + \mathbf{b}_2\rVert_2 + \epsilon} \in \mathbb{S}^{127}, \\
\ell_b &= s \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle + b_0, &
s &= s_{\max}\,\sigma(2\tilde{s}) \in (0, 10] \quad (\tilde{s}^{(0)} = 0 \implies s^{(0)} = 5.0), \\
\mathcal{L} &= \frac{1}{B}\sum_{b=1}^{B} \text{BCEWithLogits}\!\left(\ell_b,\, (1 - \varepsilon)y_b + \frac{\varepsilon}{2}\right).
\end{aligned}
```

> **Mệnh đề 2 (Cực tiểu log-odds hữu hạn & Chặn trên tất định cho Test Loss OOD).**
> (a) Với mọi $`\varepsilon \in (0, 1)`$, trên dữ liệu tách tuyến tính ($`c_b = \pm 1, b_0 = 0`$), $`\mathcal{L}_{\text{BCE}}^{(\varepsilon)}`$ lồi chặt theo $`s`$ với cực tiểu duy nhất hữu hạn $`s^* = \min\!\big(s_{\max}, \ln\frac{2-\varepsilon}{\varepsilon}\big)`$ (`3.66` tại $`\varepsilon=0.05`$; `2.94` tại $`\varepsilon=0.10`$), trái ngược sự phân kỳ $`\lVert\mathbf{w}\rVert\lVert\mathbf{z}\rVert \to \infty`$ của `MLPDecoder`.
> (b) Dưới mọi mức trượt miền, NLL kiểm thử trên từng mẫu luôn bị chặn trên tất định bởi $`\ln(1 + \exp(s_{\max} + \lvert b_0 \rvert))`$.

> **Mệnh đề 3 (Triệt tiêu thiên lệch dương & rò rỉ kích thước ở bước khởi tạo).**
> Loại bỏ ràng buộc không âm của `ReLU` và bias $`+b_h`$ của `BANLayer` (vốn bơm $`N_b L_b b_h (\bar{\mathbf{v}}' \odot \bar{\mathbf{q}}')`$ ngay tại bước 0) để thay bằng $`\text{LN}_{\text{no-aff}}`$ tâm 0 và $`\gamma_{b,h} \in (0, 1)`$ giúp triệt tiêu cả rò rỉ theo kích thước $`N_b L_b`$ lẫn thiên lệch biên dương lúc khởi tạo.

---

## 2. Bản Thiết Kế Cài Đặt Chính Xác (`1,047,978` Tham Số ≤ 1.08M)

| Khối | Đặc tả chi tiết | Tham số |
|---|---|---:|
| **`EquiDrugGNN`** (`DRUG_ARCH="equi_gnn"`) | `74-D` nguyên tử chuẩn + `6-D` RWSE đồ thị thuần `[(D^-1 A)^k_vv]` (`k=2..7`) = `80` → `Linear(80,128)` + `LN(128)` + inverted atom drop `0.10`. **4 khối Pre-LN**: `LN1` + MPNN 4-liên kết chung cơ sở (`g_bond[4,128]` + `W_bond[128,128]`, chuẩn hóa bậc $`\hat{A}_r = D_+^{-1/2} A_r D_+^{-1/2}`$) + Geodesic Self-Attn 4 head (`qkv[128,384]`, `proj[128,128]`, `dist_bias: Embedding(10,4)` cho BFS $`d_{\text{sp}} \in \{0..8,\ge 9\}`$, `bond_bias[4,4]`, che padding) + `LN2` + GELU FFN (`128→160→128`, Drop `0.10`) + `LN_out(128)`. *(Công tắc ablation `DRUG_ARCH="gcn_ln"`: `DrugGCN` 3 tầng thay `MaskedBN` bằng `LayerNorm`.)* | **`507,872`** |
| **`EquiProteinESM`** | Đúng `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`, `[N,L,480]` fp16) trong `FrozenTableRef` không thuộc buffer (`__deepcopy__` trả về `self`). `LN_in(480)` → inverted token drop $`\frac{\xi}{1-p}`$ (`p=0.10`) → `Conv1d(480,128,k=1)` → **3 khối Pre-LN Dilated Residual Conv1d** (`k=5, d=(1,2,4)`, `GELU`, `Drop=0.15`, xóa pad về 0 trước conv) → `LN_out(128)`. | **`309,696`** |
| **`GrandCanonicalBAN`** (`ATTN_MODE="grand_canonical"`) | $`H=4, d_h=64`$: `W_q, W_k, W_u, W_v` không bias (`Linear(128,256,bias=False)`), `raw_tau[4]` (khởi tạo `-0.2027`), `mu_solv[4]` (khởi tạo `mu_0=0.50`). *(Công tắc ablation `ATTN_MODE="ban_ln"`: `BANMasked` thay `BatchNorm1d` bằng `LayerNorm(256)`.)* | **`131,080`** |
| **`HypersphericalClassifier`** | `fc1: Linear(256,256)` + `LN1(256)` + `GELU` + `Drop(0.20)` → `fc2: Linear(256,128)` → chuẩn hóa $`\ell_2`$ ra $`\hat{\mathbf{z}} \in \mathbb{S}^{127}`$; `w[128]`, `raw_s[1]` (`0.0`), `bias[1]` (`0.0`). Luôn `DECODER.BINARY = 1`. | **`99,330`** |
| **TỔNG CỘNG** | **`0` tầng `BatchNorm`** (so với `1,071,555` DrugBAN & `1,081,285` HaTinh v2.0) | **`1,047,978`** |

### Thiết Lập Tối Ưu Hóa & Cấu Hình

- `SOLVER.LR = 5e-5`, `BATCH_SIZE = 64` (`random`) / `32` (`cluster`), `MAX_EPOCH = 100`, `SEED = 42`, `DECODER.BINARY = 1` trên MỌI split.
- `WARMUP = 3` epoch + cosine về `1e-6`, grad clip `2.0`, `EMA = 0.999` (chỉ cập nhật tham số, không lệch buffer BN).
- Decoupled `AdamW`: `WD = 0.01` (`random`) / `0.05` (`cluster`) chỉ trên ma trận trọng số (`ndim >= 2`, loại trừ `dist_bias`, `g_bond`, `bond_bias`); `WD = 0.0` cho mọi bias, `LayerNorm`, `dist_bias`, `g_bond`, `bond_bias`, `raw_tau`, `mu_solv`, `w`, `raw_s`.
- Hàm mất mát duy nhất: `F.binary_cross_entropy_with_logits(logits, labels * (1 - eps) + 0.5 * eps)` (mặc định `eps = 0.05`).
- Trục tinh chỉnh tối giản (không bao giờ dò trên `target_test`): `mu_0 ∈ {0.25, 0.50, 1.00}`, `eps ∈ {0.03, 0.05}` (random) / `{0.05, 0.10}` (cluster), kèm đối chứng `solvent_mode ∈ {"length", "const"}`.

---

## 3. Báo Cáo Kép, Ablation 4 Bước & 3 Biểu Đồ Cơ Chế

1. **Báo cáo kép (`metrics_extended.json`)**:
   - Đầy đủ chỉ số `Trainer.test()` gốc tại best-val-AUROC (`AUROC, AUPRC, F1, Sens, Spec, Acc, Threshold, Test_loss, Precision, Best_Epoch`).
   - Chỉ số Epoch 100 (`ep100_auroc, ep100_auprc, ep100_test_loss, ep100_ece`), Độ tụt cuối huấn luyện ($`\Delta\text{AUROC}_{\text{best}-100}`$), `ECE_15`, `Brier`, Acc/F1 cố định `p=0.5`, cùng đường cong từng epoch (`train_loss, val_loss, val_auroc, val_auprc, val_ece, val_rms_logit, val_s, val_gamma_pos, val_gamma_neg`).
2. **Ablation tích lũy 4 bước**: `A0: HT-v2.0` → `A1: +LN & Hyperspherical Head` → `A2: +GrandCanonicalBAN [EquiBAN-Core]` → `A3: +EquiDrugGNN [Full EquiBAN]` trên `BioSNAP random` & `BindingDB cluster`, cộng **Full EquiBAN** trên cả 4 benchmark.
3. **3 biểu đồ phân tích cơ chế (`research_rounds/round_1/figures/`)**:
   - `diag1_intensiveness_and_solvent_sink.png`: Độ dốc & Spearman $`\rho`$ của $`\lVert\mathbf{f}_b\rVert_2`$ theo $`N_b \cdot L_b`$, kèm độ chiếm dụng $`\gamma_b`$ ($`y=1`$ vs $`y=0`$) & kích thước túi $`L_{\text{eff}}`$ theo tứ phân vị độ dài protein.
   - `diag2_calibration_and_stability_curves.png`: Quỹ đạo 100 epoch (`val_auroc`, `val_loss`, RMS logit, `ECE_15`) so sánh `HT v2.0` vs. `EquiBAN`.
   - `diag3_ablation_and_congeneric_cliffs.png`: Cột ablation 4 bước + AUROC/AUPRC phân tầng trên các cặp ligand đồng đẳng cùng protein đích của BindingDB random.
