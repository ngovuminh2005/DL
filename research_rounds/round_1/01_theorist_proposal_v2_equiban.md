# Đề Xuất Nghiên Cứu Vòng 1 (Bản Tinh Gọn Lưu Trữ): **EquiBAN** (*Bilinear Attention Cân Bằng Langmuir–Boltzmann Cho Dự Đoán Tương Tác Thuốc–Đích Hiệu Chuẩn*)

*(Thay thế bản thảo `01_theorist_proposal.md` nhằm tối giản triệt để, bám sát `DrugBAN`, **không** trộn nhiều hàm loss, **không** ghép khối phức tạp thừa thãi — chỉ dùng **một** nguyên lý vật lý–thống kê thống nhất.)*

---

## Tóm Tắt: Vấn Đề – Nguyên Nhân – Giải Pháp

1. **Khiếm khuyết nền tảng của DrugBAN**: `DrugBAN` (*Nature Machine Intelligence*, 2023) mô hình hóa sự gắn thuốc–protein bằng một **tổng dày không chuẩn hóa trên mọi cặp nguyên tử–residue** ($`\sum_{i=1}^N \sum_{j=1}^L \mathbf{v}_i \mathcal{A}_{ij} \mathbf{q}_j`$), coi sự gắn như *tính chất tỷ lệ với kích thước toàn khối* của cả protein ($`L \le 1200`$) và phân tử thuốc ($`N \le 290`$) thay vì một *trạng thái cân bằng vật lý nội tại* khu trú tại túi gắn thưa (≈ 15–30 residue).
2. **Vì sao một lỗi gốc gây ra cả 3 thất bại (và HT v1–v2 chỉ che lấp tạm)**: Tích hợp tương tác bậc 4 không chặn trong miền không âm trên > 90% residue ngoài túi gắn **(i)** nhấn chìm sai khác tinh vi về liên kết/lập thể giữa các chất đồng đẳng trên *cùng một* protein (trần `0.9631` trên BindingDB random), **(ii)** cho phép mạng ghi nhớ biên họ protein/khung phân tử rồi sụp đổ trên cụm mới (`0.6369` ở DrugBAN; sụp đổ epoch 10 `0.6664 → 0.6033` dù HT v2.0 đã thêm ESM-2), và **(iii)** đẩy chuẩn logit tăng vô hạn khiến cross-entropy kiểm thử tăng vọt (`0.74` ở DrugBAN → `1.14` ở HT v2.0).
3. **Giải pháp thống nhất (`EquiBAN`)**: Thay bilinear pooling không chuẩn hóa của DrugBAN bằng **cân bằng gắn Langmuir–Boltzmann trên siêu cầu đơn vị**, nơi các tiếp xúc nguyên tử–residue cạnh tranh với một **trạng thái bể dung môi không gắn** ($`\mu`$) tường minh rồi đi vào bộ phân loại cosin chuẩn chặn được huấn luyện chỉ bằng **một hàm BCE chuẩn (0 hàm loss phụ)**.

---

## 1. Phê Bình Nền Tảng `DrugBAN` (Và Lý Do `HT v1.0–v2.0` Chỉ Che Lấp Một Phần)

### 1.1 Bốn Khiếm Khuyết Cấu Trúc Trong `DrugBAN` Gốc (`ban.py`, `models.py`, `featurizer.py`)

1. **Bilinear Pooling Phụ Thuộc Kích Thước, Bậc 4, Không Chuẩn Hóa (`ban.py:31-58`)**:
   Trong `BANLayer`, `FCNet` đưa đặc trưng nguyên tử $`\mathbf{v}'_i \in \mathbb{R}_{\ge 0}^{768}`$ và residue $`\mathbf{q}'_j \in \mathbb{R}_{\ge 0}^{768}`$ qua `ReLU`, tính điểm không chuẩn hóa (`softmax=False` mặc định):

```math
\mathcal{A}_{h,i,j} = \sum_{c=1}^{768} H_{h,c}\, v'_{i,c}\, q'_{j,c} + b_h \in (-\infty, +\infty),
```

rồi cộng $`\mathbf{z}_c = \sum_{h=1}^H \sum_{i=1}^N \sum_{j=1}^L v'_{i,c}\, \mathcal{A}_{h,i,j}\, q'_{j,c}`$.
   - **Tăng bậc 4 theo kích thước**: $`\mathbf{z}`$ là đa thức bậc 4 với thang đo tăng theo $`\mathcal{O}(N \cdot L \cdot \lVert\mathbf{v}'\rVert^2 \lVert\mathbf{q}'\rVert^2)`$. Giữa thuốc ($`N \in [5, 290]`$) và protein ($`L \in [50, 1200]`$), số cặp chênh tới **35×**, trong khi $`\Delta G_{\text{bind}} = -RT \ln K_d`$ là đại lượng *nội tại*.
   - **Cộng nhiễu vs. ép căn chỉnh**: Cả `softmax=False` (tích hợp > 90% nhiễu nền) lẫn `softmax=True` (ép $`\sum_{i,j}\alpha_{ij} \equiv 1`$ ngay cả trên mẫu không gắn $`y=0`$) đều không biểu diễn được cân bằng gắn vật lý.
   - **Ràng buộc không âm & đường tắt biên**: `ReLU` trước tích Hadamard ép $`v'_{i,c} q'_{j,c} \ge 0`$, chặn biểu diễn lực đẩy; còn $`+b_h`$ sinh $`b_h (\sum_i \mathbf{v}'_i) \odot (\sum_j \mathbf{q}'_j)`$ — đường tắt hạng 1 ghi nhớ tỷ lệ nhãn nguồn (`cl_baseline` đạt đỉnh ngay **epoch 1** ở `0.6369` rồi tụt còn `0.53–0.58` khi `val_loss` nổ từ `0.7069` lên `2.4058` trong `results/curves_biosnap.json`).

2. **GCN Phân Tử Mù Liên Kết, Mù Lập Thể & Tầm Nhìn Ngắn (`models.py:37-105`, `featurizer.py:48-65`)**:
   `MolecularGCN` 3 tầng gộp mọi loại liên kết vào `adj[u,v] = 1` (`num_self_loops=2`, chưa chuẩn hóa bậc), bỏ qua lập thể R/S và E/Z, không đếm được vòng ≥ 5 (giới hạn 1-WL) và không truyền tin quá **3 liên kết** trên phân tử dài 12–18 liên kết. *(Ngoài ra `models.py:185` dùng `v.view(B, L, -1)` trên tensor `[B, C, L]` làm sai lệch đầu ra `ProteinCNN`.)*

3. **10 Tầng `BatchNorm1d` Trượt Miền Khi Đổi Cụm (`models.py:66, 173, 192`, `ban.py:29`)**:
   Dưới split `cluster`, phân phối khung thuốc và họ protein mới làm lệch $`(\mu_{\text{tgt}} \neq \mu_{\text{src}}, \sigma^2_{\text{tgt}} \neq \sigma^2_{\text{src}})`$, khiến thống kê `BatchNorm` đóng băng làm méo logit miền đích (cùng `MLPDecoder` 0 dropout).

4. **Đầu Logit Tuyến Tính Không Chặn (`models.py:189-203`)**:
   Cross-entropy trên tập tách được đẩy $`\lVert\mathbf{w}_{\text{fc4}}\rVert_2 \to \infty`$. Chọn checkpoint theo $`\arg\max_t \text{AUROC}_{\text{val}}(t)`$ (bất biến với phép nhân $`\ell \mapsto \alpha\ell`$) tất yếu làm `Test Loss` phân kỳ.

### 1.2 Vì Sao `HaTinh v1.0–v2.0` Chỉ Che Lấp Một Phần (Và Có Lúc Làm Nặng Thêm)

- **Che được cold-start protein nhưng giữ nguyên `BANMasked` & `DrugGCN`**: Dùng `ESM-2 35M` đóng băng giúp tăng `+0.15` AUROC trên BioSNAP cluster, nhưng trên **BindingDB random** (phân biệt chất đồng đẳng trên *cùng* protein đã thấy), ESM-2 không thêm tín hiệu nên HT v2.0 **hòa tuyệt đối DrugBAN ở `0.9631`**. (Thử `R-GCN` 5 ma trận ở `v2.1` lại phình tham số GNN 5×, làm BindingDB cluster rớt xuống `0.6229`.)
- **Làm nặng thêm sai lệch hiệu chuẩn & sụp đổ sớm**: Giữ nguyên 10 tầng BN, `MLPDecoder` 0 dropout và `BANMasked` bậc 4. Thêm `LOSS_RANK` không biên làm `val_loss` BioSNAP random leo từ `0.3916` (ep 12) lên `0.6264` (ep 61); còn `DECODER.BINARY: 2` trên cluster vô tình bỏ qua `LOSS_RANK`/`LABEL_SMOOTH` (`hatinh.py:269`), khiến BioSNAP cluster Test Loss lên **`1.1385`** (tệ hơn `0.7069` của DrugBAN) và BindingDB cluster đỉnh ở **epoch 10 (`0.6664`)** rồi sụp về `0.6033`.
- **Phát sinh lỗi kỳ vọng & cắt chuỗi**: `ProteinESM` mask *trước* `LayerNorm` không chia $`\frac{1}{1-p}`$ (`hatinh.py:188`, `dataloader.py:37`) làm `ESM_AUG=0.3` đẩy Test Loss lên `0.8677`; chỉ trích tầng 12 dễ ghi nhớ phân họ; cắt chuỗi ở `1022`; và áp `AdamW` weight decay lên cả $`\gamma`$ chuẩn hóa (`main.py:150`).

---

## 2. Công Thức Lý Thuyết Cốt Lõi: **EquiBAN** (Bản Thảo `v2`)

Mọi thành phần đều xuất phát từ một nguyên lý: **tương tác cân bằng nội tại, bị chặn chuẩn và bất biến trượt miền trên siêu cầu đơn vị**, thay toàn bộ `BatchNorm` bằng `LayerNorm`.

### 2.1 Bilinear Attention Cân Bằng Langmuir–Boltzmann (Thay `BANLayer`)

Với $`\mathbf{H}_d \in \mathbb{R}^{N \times D}`$ và $`\mathbf{H}_p \in \mathbb{R}^{L \times D}`$ ($`D = 128`$, $`H = 4`$, $`d = 64 \implies Hd = 256`$ khớp đúng chiều 256 của DrugBAN):

1. **Chiếu có dấu lên siêu cầu đơn vị** (bỏ `ReLU` để cho phép cả hút > 0 và đẩy < 0):

```math
\hat{\mathbf{v}}_{h,i} = \frac{\mathbf{W}_{v,h}\mathbf{h}_{d,i}}{\lVert\mathbf{W}_{v,h}\mathbf{h}_{d,i}\rVert_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad \hat{\mathbf{q}}_{h,j} = \frac{\mathbf{W}_{q,h}\mathbf{h}_{p,j}}{\lVert\mathbf{W}_{q,h}\mathbf{h}_{p,j}\rVert_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad s_{h,i,j} = \langle \hat{\mathbf{v}}_{h,i}, \hat{\mathbf{q}}_{h,j} \rangle \in [-1, +1].
```

2. **Hàm phân hoạch Langmuir với bể dung môi không gắn** (nghịch đảo nhiệt độ $`\beta_h \gt 0`$, thế hóa học dung môi $`\mu_h \in (0, 1)`$, $`L_0 = 400`$):

```math
P_h(j \mid i) = \frac{\exp(\beta_h\, s_{h,i,j})}{\frac{L}{L_0}\exp(\beta_h\, \mu_h) + \sum_{j'=1}^{L} \exp(\beta_h\, s_{h,i,j'})}, \qquad \theta_{h,i} = \sum_{j=1}^{L} P_h(j \mid i) \in (0, 1).
```

3. **Readout phức hợp gắn nội tại** (với $`\mathbf{z}_{h,i} = \hat{\mathbf{v}}_{h,i} \odot \sum_{j=1}^L P_h(j \mid i)\,\hat{\mathbf{q}}_{h,j}`$):

```math
\mathbf{f}_h = \frac{\sum_{i=1}^{N} \theta_{h,i}\, \mathbf{z}_{h,i}}{1 + \sum_{i=1}^{N} \theta_{h,i}} \in \mathbb{R}^d, \qquad \mathbf{f} = \text{concat}_{h=1}^{H}\, \mathbf{f}_h \in \mathbb{R}^{256}.
```

> **Lưu ý từ Phản biện #1 (`02b_critic_equiban_review.md`)**: Các công thức mục 2.1 trong bản thảo `v2` này có 3 lỗi kỹ thuật tinh vi (pha loãng độ dài do $`\frac{L}{L_0}`$, thừa hệ số $`\theta^2`$, thu nhỏ $`1/\sqrt{d}`$ và `LayerNorm` triệt tiêu tín hiệu không gắn) — toàn bộ đã được sửa dứt điểm trong đặc tả chốt `03_theorist_distilled_spec.md`.

### 2.2 Graph Transformer Phân Tử Nhạy Liên Kết, Lập Thể & Khoảng Cách (Bản Thảo `v2`)

Nâng cấp `MolecularGCN` thành **Pre-LayerNorm Graphormer 4 tầng** ($`D=128, H_g=4`$): `86-D` đặc trưng nguyên tử RDKit + `10-D` đặc trưng liên kết chia sẻ + ma trận khoảng cách tô-pô $`d_{uv} = \min(\text{GetDistanceMatrix}(G)_{uv}, 12)`$:

```math
\alpha_{h,u,v} = \text{softmax}_{v \in \mathcal{V}}\!\left(\frac{\langle \mathbf{q}_{h,u}, \mathbf{k}_{h,v} \rangle}{\sqrt{d_g}} + \phi_h(d_{uv}) + \mathbb{I}(d_{uv}=1)\,\boldsymbol{\psi}_h^\top \mathbf{e}_{uv}\right),
```

kết hợp tổng hợp liên kết cục bộ chuẩn hóa bậc $`\sum_{v \in \mathcal{N}(u)} \frac{1}{\sqrt{d_u d_v}}(\mathbf{W}_v \mathbf{h}_v + \mathbf{W}_e \mathbf{e}_{uv})`$ và Pre-LN GELU FFN (`Dropout = 0.10` random / `0.15` cluster).

### 2.3 Bộ Mã Hóa Protein ESM-2 Giảm Lệch (Bản Thảo `v2`)

Dùng `facebook/esm2_t12_35M_UR50D` đóng băng (`max_len=1200`): trộn lồi $`\sum_{m \in \{6, 9, 12\}} \pi_m \text{LN}(\mathbf{E}^{(m)})`$, `LayerNorm(480)` trước inverted dropout ($`\frac{1}{1-p}`$), Linear `480 → 128`, 3 khối Pre-`LayerNorm` Dilated Residual Conv1d (`k=5, d=(1,2,4)`, `GELU`, `Dropout=0.15`, `0` BatchNorm).

### 2.4 Bộ Phân Loại Siêu Cầu Chuẩn Chặn & Một Hàm Mất Mát Duy Nhất

MLP Residual 2 tầng (`256 → 256 → 128`, `Dropout = 0.20` random / `0.30` cluster) chiếu $`\hat{\mathbf{z}} = \mathbf{z}/\lVert\mathbf{z}\rVert_2 \in \mathbb{S}^{127}`$ và $`\hat{\mathbf{w}} = \mathbf{w}/\lVert\mathbf{w}\rVert_2 \in \mathbb{S}^{127}`$:

```math
\ell = \tau \langle \hat{\mathbf{w}}, \hat{\mathbf{z}} \rangle + b_0, \qquad \tau = \tau_{\max}\sigma(\tilde{\tau}) \in (0, 10],
```

huấn luyện bằng **duy nhất 1 hàm mất mát** BCE làm mượt nhãn:

```math
\mathcal{L} = \text{BCEWithLogits}\!\left(\ell,\, (1 - \varepsilon)y + \frac{\varepsilon}{2}\right).
```

Vì $`\lvert\langle \hat{\mathbf{w}}, \hat{\mathbf{z}} \rangle\rvert \le 1`$, phân kỳ chuẩn trọng số $`\lVert\mathbf{w}\rVert\lVert\mathbf{z}\rVert \to \infty`$ là **bất khả thi**: $`\tau`$ hội tụ về mức log-odds Bayes hữu hạn $`\le \ln\frac{2-\varepsilon}{\varepsilon}`$, kéo mạnh Test Loss xuống trong khi toàn bộ gradient tập trung vào phân tách góc trên $`\mathbb{S}^{127}`$.

- **Non-DA vs. UDA tùy chọn**: Mặc định `DA.USE = False` (chỉ dùng miền nguồn); nếu bật `DA.USE = True` trên cluster có thể căn chỉnh hiệp phương sai trên siêu cầu $`\lVert\text{Cov}(\hat{\mathbf{Z}}_{\text{src}}) - \text{Cov}(\hat{\mathbf{Z}}_{\text{tgt}})\rVert_F^2`$ thay CDAN.

---

## 3. Cấu Hình Thử Nghiệm Đề Xuất Ban Đầu (`v2`)

- **Công bằng giao thức**: `seed=42`, `100 epoch`, `batch_size=64` (`random`) / `32` (`cluster`), giữ nguyên toàn bộ hàm đo `Trainer.test()`.
- **Tham số & bộ nhớ**: `~1.38M` tham số huấn luyện (so với `1.07M` DrugBAN, `1.08M` HT v2.0); bảng ESM `float16` 3 tầng tham chiếu an toàn `__deepcopy__` (`< 10 GB` VRAM). *(Bản chốt `03_theorist_distilled_spec.md` đã ép xuống `1.048M ≤ 1.08M` và quay về `1` tầng ESM + `LR = 5e-5`.)*
- **Tối ưu hóa**: Decoupled `AdamW` (`LR = 1.5e-4` random / `1.0e-4` cluster, warmup 5 epoch + cosine, clip `2.0`, `EMA = 0.998`; `WD = 0.02` / `0.05` chỉ trên ma trận ≥ 2D).
- **2 siêu tham số lý thuyết chính**: Thế dung môi $`\mu \in \{0.15, 0.25, 0.35\}`$ ($`\beta_h \in [6, 16]`$) và hệ số làm mượt Bayes $`\varepsilon \in \{0.02, 0.05\}`$ (in-domain) / $`\{0.05, 0.10\}`$ (cross-domain).

---

## 4. Kế Hoạch Phân Tích Cơ Chế

1. **Mức phụ thuộc kích thước so với tính nội tại**: Độ dốc hồi quy & Spearman $`\rho`$ của $`\lVert\mathbf{f}_b\rVert_2`$ và $`\lvert\ell_b\rvert`$ theo $`(N_b \cdot L_b)`$, kèm AUROC phân tầng theo tứ phân vị độ dài protein ($`L_b \lt 250, 250\text{--}500, 500\text{--}800, \gt 800`$).
2. **Tự khu trú túi gắn & bác bỏ mẫu không gắn**: Kích thước túi hiệu dụng $`L_{\text{eff}} = \exp(H(\bar{P}_{\text{res}}))`$ và độ chiếm dụng trung bình $`\bar{\theta}_b`$ trên mẫu dương ($`y=1`$) so với mẫu âm ($`y=0`$).
3. **Quỹ đạo chuẩn logit & hiệu chuẩn (`Epoch 1 → 100`)**: RMS logit, $`\text{ECE}_{15}`$, Brier Score, Validation BCE Loss và Validation AUROC theo từng epoch.
4. **Trượt thống kê xuyên miền, hạng phổ & triệt tiêu sụp đổ sớm**: Độ lệch thống kê nguồn–đích, hạng hiệu dụng $`\text{erank}(\mathbf{Z})`$ và đường cong target AUROC 100 epoch trên BindingDB/BioSNAP cluster.
5. **Phân giải vách hoạt tính đồng đẳng cùng protein đích (BindingDB random)**: AUROC/AUPRC phân tầng trên các cặp đồng đẳng (Tanimoto > 0.5) + bảng ablation 4 bước tối giản.
