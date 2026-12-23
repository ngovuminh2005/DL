# Đề Xuất Nghiên Cứu Vòng 1 (Bản Lưu Trữ): **ThermoBAN** (*Mạng Vận Chuyển Nhiệt Động Học Túi Gắn–Pharmacophore Trên Siêu Cầu Hiệu Chuẩn*, `HaTinh-v3.0`)

---

## 1. Chẩn Đoán Lý Thuyết Thống Nhất Các Lỗi Thất Bại Ở `DrugBAN` Và `HaTinh v2.0`

Kiểm toán toán học và mã nguồn toàn bộ kho lưu trữ (`models.py`, `ban.py`, `hatinh.py`, `featurizer.py`, `dataloader.py`, `esm_embed.py`, `trainer.py`, `main.py`, `configs/*.yaml`, và `results/curves_biosnap.json`) cho thấy ba hiện tượng thất bại tưởng chừng rời rạc của `DrugBAN` và `HaTinh v2.0` — **(i)** trần hiệu năng `0.9631` trên **BindingDB random**, **(ii)** sụp đổ overfit sớm tại epoch 10 (`0.6664 → 0.6033` AUROC) trên **BindingDB cluster**, và **(iii)** sai lệch hiệu chuẩn nghiêm trọng / bùng nổ Test Loss (`1.1385` trên **BioSNAP cluster**, `0.7975` trên **BindingDB cluster**, `0.6264` trên **BioSNAP random**) — thực chất bắt nguồn trực tiếp từ **5 nhóm khiếm khuyết cấu trúc có liên hệ với nhau**:

### Khiếm khuyết 1: Bilinear Pooling Bậc 4 Không Chuẩn Hóa Trong Miền Không Âm & Phương Sai Tăng Theo Kích Thước (`ban.py:31-58`, `hatinh.py:199-219`)

Trong `BANMasked.forward` (`hatinh.py:210-218`):

1. **Bùng nổ chuẩn bậc 4 (Quartic Norm Explosion)**: `FCNet([128, 768], act='ReLU')` ánh xạ nguyên tử thuốc $`\mathbf{v}'_{b,i} \in \mathbb{R}_{\ge 0}^{768}`$ và residue protein $`\mathbf{q}'_{b,j} \in \mathbb{R}_{\ge 0}^{768}`$, tính bản đồ song tuyến **không chuẩn hóa** (`softmax=False`, không có $`1/\sqrt{d}`$, và trong `BANMasked` không có `weight_norm` trên `h_mat`, khởi tạo $`\mathcal{N}(0,1)`$ khiến $`\lVert\mathbf{h}_{\text{mat}}\rVert_2 \approx \sqrt{768} \approx 27.7`$):

```math
\mathcal{A}_{b,h,i,j} = \sum_{c=1}^{768} H_{h,c}\, v'_{b,i,c}\, q'_{b,j,c} + b_h \in (-\infty, +\infty)
```

sau đó lại nhân $`\mathcal{A}_{b,h,i,j}`$ **thêm lần thứ hai** với $`v'_{b,i,c}`$ và $`q'_{b,j,c}`$:

```math
z_{b,c} = \sum_{h=1}^{H} \sum_{i=1}^{N_b} \sum_{j=1}^{L_b} v'_{b,i,c}\, \mathcal{A}_{b,h,i,j}\, q'_{b,j,c}.
```

Do đó `fused` là một **đa thức bậc 4** theo đầu ra encoder, có phương sai tăng theo $`\mathcal{O}(H^2 N_b^2 L_b^2 \lVert\mathbf{v}'\rVert^4 \lVert\mathbf{q}'\rVert^4)`$.

2. **Phương sai phụ thuộc kích thước** $`\propto N_b \cdot L_b`$ **trái ngược năng lượng tự do gắn nội tại** $`\Delta G_{\text{bind}}`$: Mask động (`vmask`, `qmask`) cộng dồn trên $`N_b \in [5, 290]`$ nguyên tử và $`L_b \in [50, 1200]`$ residue — tạo biến thiên thang đo thô tới **35×** chỉ do kích thước phân tử. Về mặt lý sinh, $`\Delta G_{\text{bind}} = -RT \ln K_d`$ là đại lượng *nội tại* (intensive) quyết định bởi túi gắn thưa ($`\lvert\mathcal{S}^*\rvert \approx 10\text{--}30`$ residue, tức 2–8% chiều dài protein), không phải tổng phụ thuộc kích thước trên toàn bộ $`N_b \times L_b`$ cặp.

3. **> 90% nhiễu nền ngoài túi gắn & đường tắt biên `+ self.h_bias`**: Cộng không chuẩn hóa $`\mathcal{A}_{b,h,i,j}`$ trên toàn bộ $`L_b`$ residue tích hợp > 90% nhiễu chuỗi ngoài túi gắn. Tệ hơn, số hạng `+ self.h_bias` (`hatinh.py:213`) sinh ra $`b_h (\sum_{i=1}^{N_b} v'_{b,i,c})(\sum_{j=1}^{L_b} q'_{b,j,c})`$: hễ một phương thức phát sinh kênh dương gần hằng, `BANMasked` suy biến thành **đường tắt biên đơn biến** ghi nhớ tỷ lệ nhãn của cụm train chỉ sau 10 epoch.

4. **Ràng buộc không âm do `ReLU`**: Kết thúc `FCNet` bằng `ReLU` ép $`\mathbf{v}', \mathbf{q}' \in \mathbb{R}_{\ge 0}^{768}`$, khiến tích $`v'_{i,c} q'_{j,c} \ge 0`$ luôn không âm, không thể biểu diễn hóa lý có dấu (hút tĩnh điện + / - đối lập đẩy + / +, bổ sung donor/acceptor đối lập va chạm donor/donor).

### Khiếm khuyết 2: Lỗi Cấu Hình/Loss Im Lặng (`DECODER.BINARY: 2`) & Phân Kỳ Chuẩn Logit Làm Bùng Nổ Test Loss (`hatinh.py:268-277`, `models.py:189-203`, `configs/HaTinh_v2.0_cluster.yaml`)

1. **Vô hiệu hóa hoàn toàn `LOSS_RANK` và `LABEL_SMOOTH` trên mọi bài toán cluster**: `HaTinh_v2.0_cluster.yaml` (và `v2.1/v2.2_cluster.yaml`) đặt `LOSS_RANK: 0.5` cùng `DECODER.BINARY: 2`, nhưng `HaTinhTrainer.loss_fn` (`hatinh.py:269`) lại mở đầu bằng:

```python
if self.n_class != 1:
    return cross_entropy_logits(score, labels)
```

Hệ quả là **`LOSS_RANK` và `LABEL_SMOOTH` bị bỏ qua 100% trong mọi thí nghiệm cross-domain**.

2. **Xung đột giữa logit không chặn, ranking loss và hiệu chuẩn (Test Loss)**:
   - `MLPDecoder` (`models.py:189-203`) gồm 3 tầng ẩn (`256 → 512 → 512 → 128 → 1/2`) dùng `BatchNorm1d` và **0 dropout**. Trên batch tách được, cross-entropy không làm mượt không có cực tiểu hữu hạn ($`\lVert\mathbf{w}_4\rVert_2 \to \infty`$, Soudry et al., *JMLR* 2018).
   - Ở in-domain (`BINARY: 1`), `LOSS_RANK` cộng thêm $`0.5\,\text{softplus}(-(\ell_i^+ - \ell_j^-))`$ không có biên hữu hạn, đẩy tốc độ phình logit $`\lvert\ell\rvert \to \infty`$ nhanh hơn nữa.
   - Kiểm chứng từ `results/curves_biosnap.json`: trên **BioSNAP random (`v2.0`)**, `train_loss` giảm về `0.0431`, `val_loss` chạm đáy `0.3916` ở **epoch 12** (`val_auroc = 0.9100`), rồi **tăng ngược lên `0.6252` tại đỉnh AUROC epoch 61 (`test_loss = 0.6264`) và `0.7125` ở epoch 100**. Trên **BioSNAP cluster (`cl_v2.0`)**, `val_loss` nổ từ `0.6235` (epoch 7) lên **`1.1385` ở đỉnh AUROC epoch 49** (`1.5048` ở epoch 100) — tệ hơn đoán ngẫu nhiên (ln 2 = 0.6931). Vì AUROC bất biến với nhân dương ($`\ell \mapsto \alpha\ell, \alpha \gt 0`$) còn NLL tăng tuyến tính theo $`\alpha`$ trên mẫu dự đoán sai, đầu logit không chặn chắc chắn phá hủy hiệu chuẩn khi chọn checkpoint theo AUROC.

### Khiếm khuyết 3: Hạn Chế 1-WL, Ma Trận Kề Không Chuẩn Hóa & Mù Hóa Lý Trong `DrugGCN` (`featurizer.py:48-79`, `hatinh.py:86-120`) — Lý Giải Trần `0.9631` Trên BindingDB Random

1. **Vì sao `HaTinh v2.0` tăng `+0.0000` AUROC trên BindingDB random (`0.9631` vs `0.9631`)**: BindingDB chứa các **dãy đồng đẳng hóa dược** (nhiều ligand gần giống nhau thử trên *cùng một* protein đích). Trong split random, protein test đã xuất hiện ở train nên thay `ProteinCNN` bằng `ESM-2` không bổ sung thông tin phân biệt giữa 40 chất tương tự trên *cùng một* kinase. Khả năng phân biệt phụ thuộc hoàn toàn vào pharmacophore tinh vi & lập thể phân tử, nhưng `HaTinh v2.0` (`TYPED_BONDS: False`) vẫn dùng nguyên `DrugGCN` 3 tầng của `DrugBAN`:
   - **Xóa sạch loại liên kết & lập thể**: Liên kết đơn, đôi, ba, thơm, liên hợp, vòng và E/Z đều gộp thành `adj[u,v] = 1`.
   - **Mù lập thể R/S & vòng ≥ 5**: Đồng phân R/S (thường tạo vách hoạt tính 100–1000× $`K_i`$) bị bỏ qua; GNN 1-WL 3 tầng không thể đếm vòng kích thước ≥ 5 và chỉ truyền tin tối đa **3 liên kết** (trong khi đường kính thuốc dài 10–18 liên kết).
   - **Thiếu đặc trưng lý sinh gắn kết**: Thiếu HBD/HBA, điện tích riêng phần, LogP nguyên tử, độ khúc xạ phân tử và TPSA.
   - **Ma trận kề chưa chuẩn hóa bậc (`num_self_loops=2`)**: `agg = bmm(adj, h @ W)` thiếu chuẩn hóa $`\mathbf{D}^{-1/2}\tilde{\mathbf{A}}\mathbf{D}^{-1/2}`$, khuếch đại hàm mũ các nguyên tử bậc cao.
2. **Vì sao `R-GCN` (`v2.1`) làm tụt BindingDB cluster (`0.6664 → 0.6229`)**: Cấp phát 5 ma trận dày 128 × 128 độc lập (`GCNLayerM`, gấp 5× tham số GNN) không chia sẻ đặc trưng cạnh khiến loại liên kết hiếm bị đói gradient và overfit mạnh vào cụm nguồn.

### Khiếm khuyết 4: Overfit Tầng Cuối ESM-2, Lệch Kỳ Vọng Khi Masking & Cắt Đuôi C-Terminal (`esm_embed.py:6-28`, `hatinh.py:169-196`, `dataloader.py:37`)

1. **Lỗi lệch kỳ vọng trong `ESM_AUG` & `AUG_ATOM`**: `ProteinESM.forward` (`hatinh.py:187-189`) tính `e = e * (rand >= aug)` **không chia tỷ lệ ngược** $`\frac{1}{1-p}`$ và đặt `self.ln(e)` *sau* khi xóa về 0 (biến vị trí mask thành bias $`\boldsymbol{\beta} \neq \mathbf{0}`$). `dataloader.py:37` cũng bỏ sót hệ số $`\frac{1}{1-p_{\text{atom}}}`$. Lúc test, chuẩn đặc trưng nhảy vọt $`\frac{1}{1-p}`$ (với `ESM_AUG = 0.3` là 1.428×), kéo logit trong `BANMasked` phình $`(1.428)^2 \approx 2.04\times`$ — **giải thích trực tiếp việc `ESM_AUG = 0.3` đẩy BindingDB cluster Test Loss từ `0.7975` lên `0.8677` (`REPORT.md` §3.3)**.
2. **Ghi nhớ phân họ ở tầng cuối**: `esm_embed.py` chỉ lấy `last_hidden_state` (tầng 12 ở 35M; tầng 30 ở 150M `v2.2`), vốn tối ưu cho MLM tái tạo token và mang đậm danh tính phân loại/phân họ thay vì hình học tiếp xúc 3D bảo tồn — lý giải việc `ESM-2 150M` (`v2.2`) overfit sớm ở epoch 5 (`0.6306` vs `0.6664`).
3. **Cắt cụt tại 1022**: `esm_embed.py` cắt chuỗi ở `max_len=1022` dù `integer_label_protein` dùng `max_length=1200`.

### Khiếm khuyết 5: Trượt Thống Kê `BatchNorm`, Weight Decay Lên Tham Số Chuẩn Hóa & Phình VRAM Do `deepcopy` (`hatinh.py:67-74, 265`, `main.py:150`, `trainer.py:133`)

1. **10 tầng `BatchNorm1d` dưới trượt cụm (cluster shift)**: `HaTinh v2.0` có `MaskedBN` (6 tầng) + `BatchNorm1d` (4 tầng ở `BANMasked` & `MLPDecoder`). Khi `eval()`, thống kê chạy của miền nguồn $`(\mu_{\text{src}}, \sigma^2_{\text{src}})`$ làm lệch tâm/tỷ lệ miền đích và làm phình Test Loss; ngoài ra `_ema_update()` (`hatinh.py:265`) chép trực tiếp buffer BN thô lên trọng số EMA.
2. **Weight decay lên tham số chuẩn hóa**: `AdamW(model.parameters(), weight_decay=WD)` (`main.py:150`) suy giảm cả $`\gamma`$ của `LayerNorm`/`BatchNorm` và bias (giải thích vì sao `WD = 0.05` làm giảm AUROC từ `0.6664` xuống `0.6500`).
3. **Lỗi hệ thống**: `copy.deepcopy(self.model)` (`trainer.py:133`) nhân bản cả bảng `esm_table` trên GPU mỗi lần cập nhật best epoch.

---

## 2. Đóng Góp Lý Thuyết & Công Thức Toán Học Đề Xuất Ban Đầu: **ThermoBAN**

```
SMILES ──► Hóa lý + Lập thể + Vòng + RWSE + Khoảng cách BFS
           └──► PharmGT (Edge-Gated Geodesic Graph Transformer 4 tầng, LN) ──► H_d [B, N, D]
                                                                                     │
                                                                                     ▼
                                                                   ThermoAttention (Vận chuyển chéo
                                                                   Boltzmann Bồn Dung Môi trên S^{d_h-1})
                                                                                     ▲
                                                                                     │
Protein ─► ESM-2 35M đóng băng đa tầng {6,9,12} + 8-D Lý sinh AA                     │
           └──► StructESM (LayerMix + InvertedDrop + Gated Dilated Conv, LN) ► H_p [B, L, D]
                                                                                     │
                                                                                     ▼
                                                     Ngữ cảnh Túi gắn + Ligand + Tích nhân f [B, 256]
                                                                                     │
                                                                                     ▼
                                                     HypersphericalCalibratedDecoder (z_hat, w_hat in S^{127})
                                                     Cosin góc c_b = <w_hat, z_hat_b>  ──► L_rank(c) [AUROC]
                                                     Logit chặn l_b = s * c_b + b_0    ──► L_BCE^eps(l) [Hiệu chuẩn]
```

### 2.1 Graph Transformer Pharmacophore & Đường Ngắn Nhất (`PharmGT`)

Với đồ thị phân tử $`\mathcal{G} = (\mathcal{V}, \mathcal{E})`$, $`\lvert\mathcal{V}\rvert = N_b`$:

- **Đặc trưng nút hóa lý & tô-pô** ($`\mathbf{x}_v \in \mathbb{R}^{100}`$): `74` chiều chuẩn (`featurizer.py`) + `6` vai trò pharmacophore (`HBD, HBA, Acidic, Basic, Hydrophobic, Aromatic`) + `6` cấu hình vòng (`IsInRing, Ring3..7+`) + `3` lập thể (`CW, CCW, Unspec`) + `5` lý sinh nguyên tử (`GasteigerCharge, CrippenLogP, CrippenMR, TPSA, LabuteASA`) + `6` RWSE $`\mathbf{r}_v = \big[(\mathbf{D}^{-1}\mathbf{A})^k_{vv}\big]_{k=1}^6`$.
- **Đặc trưng cạnh** ($`\mathbf{e}_{uv} \in \mathbb{R}^{10}`$) & **ma trận đường đi ngắn nhất** ($`\mathbf{D}_{\text{sp}} \in \{0,\dots,16\}^{N_b \times N_b}`$).
- **4 tầng MPNN cục bộ có cổng cạnh song song với Attention toàn cục theo khoảng cách địa trắc** (với $`\hat{A}_{vu} = \frac{A_{vu}}{\sqrt{(\text{deg}(v)+1)(\text{deg}(u)+1)}}`$ và $`\mathbf{E}_{vu} = \mathbf{W}_e \mathbf{e}_{vu} \in \mathbb{R}^D`$):

```math
\begin{aligned}
\mathbf{m}_v^{\text{loc},(l)} &= \sum_{u \in \mathcal{N}(v)} \hat{A}_{vu}\, \sigma\!\left(\mathbf{W}_{g1}^{(l)}\mathbf{h}_v^{(l-1)} + \mathbf{W}_{g2}^{(l)}\mathbf{h}_u^{(l-1)} + \mathbf{E}_{vu}\right) \odot \left(\mathbf{W}_{\text{val}}^{(l)}\mathbf{h}_u^{(l-1)} + \mathbf{E}_{vu}\right), \\
\alpha_{v,u}^{(l,h)} &= \text{softmax}_{u \in \mathcal{V}}\!\left(\frac{\langle \mathbf{q}_{v}^{(l,h)}, \mathbf{k}_{u}^{(l,h)} \rangle}{\sqrt{d_g}} + \psi^{\text{sp}}_{h}\!\big(d_{\text{sp}}(v,u)\big) + \boldsymbol{\psi}^{\text{bond},\top}_{h}\mathbf{e}_{vu}\right), \quad \mathbf{m}_v^{\text{geo},(l)} = \mathbf{W}_O^{(l)}\,\text{concat}_{h=1}^{H_g}\, \sum_{u \in \mathcal{V}} \alpha_{v,u}^{(l,h)} \mathbf{v}_u^{(l,h)}, \\
\tilde{\mathbf{h}}_v^{(l)} &= \text{LN}\!\left(\mathbf{h}_v^{(l-1)} + \text{Drop}(\mathbf{m}_v^{\text{loc},(l)}) + \text{Drop}(\mathbf{m}_v^{\text{geo},(l)})\right), \quad \mathbf{h}_v^{(l)} = \text{LN}\!\left(\tilde{\mathbf{h}}_v^{(l)} + \text{Drop}\!\left(\text{SwiGLU}^{(l)}(\tilde{\mathbf{h}}_v^{(l)})\right)\right).
\end{aligned}
```

### 2.2 Bộ Mã Hóa ESM-2 Cấu Trúc Đa Tầng (`StructESM`)

Sử dụng `facebook/esm2_t12_35M_UR50D` đóng băng (`max_len = 1200`):

1. **Trộn tầng cấu trúc + Neo lý sinh AA**: Trích xuất các tầng $`\mathcal{M} = \{6, 9, 12\}`$ ($`\mathbf{E}_{b,j,m} \in \mathbb{R}^{480}`$), tổ hợp lồi học được $`\bar{\mathbf{e}}_{b,j} = \sum_{m \in \mathcal{M}} \pi_m \mathbf{E}_{b,j,m}`$ ($`\boldsymbol{\pi} = \text{softmax}(\tilde{\boldsymbol{\pi}})`$), ghép `8-D` đặc trưng lý sinh AA $`\implies \mathbb{R}^{488}`$.
2. **Masking chuẩn kỳ vọng**: Áp `LayerNorm(488)` *trước*, sau đó dùng inverted dropout $`\mathbf{u}_{b,j} = \frac{\xi_{b,j}}{1 - p_{\text{tok}}} \text{LN}(\tilde{\mathbf{e}}_{b,j})`$ để $`\mathbb{E}_{\text{train}}[\mathbf{u}_{b,j}] \equiv \mathbf{u}_{b,j}^{\text{eval}}`$.
3. **3 khối Gated Dilated Conv1d** (`kernel=5`, `dilations=(1, 3, 9)`, vùng tiếp nhận 53 residue, `SiLU`, `Dropout(0.15)`, `LayerNorm(128)`).

### 2.3 Attention Nhiệt Động Bể Dung Môi Trên Siêu Cầu (`ThermoAttention`)

Với $`\mathbf{H}_d \in \mathbb{R}^{B \times N \times D}`$, $`\mathbf{H}_p \in \mathbb{R}^{B \times L \times D}`$ ($`D=128`$, $`H=4`$, $`d_h=64`$):

1. **Chiếu Query/Key trên siêu cầu đơn vị & Value tâm 0**:

```math
\begin{aligned}
\hat{\mathbf{u}}_{b,h,i} &= \frac{\mathbf{W}_{u,h}\mathbf{H}_{d,b,i}}{\lVert\mathbf{W}_{u,h}\mathbf{H}_{d,b,i}\rVert_2 + \epsilon} \in \mathbb{S}^{d_h - 1}, &
\hat{\mathbf{v}}_{b,h,j} &= \frac{\mathbf{W}_{v,h}\mathbf{H}_{p,b,j}}{\lVert\mathbf{W}_{v,h}\mathbf{H}_{p,b,j}\rVert_2 + \epsilon} \in \mathbb{S}^{d_h - 1}, \\
\tilde{\mathbf{u}}_{b,h,i} &= \text{LN}_u(\mathbf{V}_{u,h}\mathbf{H}_{d,b,i}) \in \mathbb{R}^{d_h}, &
\tilde{\mathbf{v}}_{b,h,j} &= \text{LN}_v(\mathbf{V}_{v,h}\mathbf{H}_{p,b,j}) \in \mathbb{R}^{d_h}.
\end{aligned}
```

2. **Ái lực chặn & bể dung môi tham chiếu** (với $`\tau_h = \tau_{\max}\sigma(\tilde{\tau}_h) \in (0, 16]`$):

```math
\begin{aligned}
S_{b,h,i,j} &= \tau_h \langle \hat{\mathbf{u}}_{b,h,i},\, \hat{\mathbf{v}}_{b,h,j} \rangle \in [-\tau_h, +\tau_h], \\
P_{b,h,i,j}^{\text{d}\to\text{p}} &= \frac{M_{p,b,j}\exp(S_{b,h,i,j})}{\exp\!\big(\mu_h^{\text{solv}} + \beta_h \ln(L_b / L_0)\big) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(S_{b,h,i,j'})}, &
\omega_{b,h,i}^{\text{bound}} &= \sum_{j=1}^{L_b} P_{b,h,i,j}^{\text{d}\to\text{p}} \in (0, 1), \\
P_{b,h,j,i}^{\text{p}\to\text{d}} &= \frac{M_{d,b,i}\exp(S_{b,h,i,j})}{\exp(\mu_h^{\text{apo}}) + \sum_{i'=1}^{N_b} M_{d,b,i'}\exp(S_{b,h,i',j})}, &
\omega_{b,h,j}^{\text{pocket}} &= \sum_{i=1}^{N_b} P_{b,h,j,i}^{\text{p}\to\text{d}} \in (0, 1).
\end{aligned}
```

3. **Readout song tuyến hai chiều & ngữ cảnh nhân**: Với $`\bar{\mathbf{v}}_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h,i,j}^{\text{d}\to\text{p}} \tilde{\mathbf{v}}_{b,h,j}`$ và $`\bar{\mathbf{u}}_{b,h,j} = \sum_{i=1}^{N_b} P_{b,h,j,i}^{\text{p}\to\text{d}} \tilde{\mathbf{u}}_{b,h,i}`$:

```math
\mathbf{f}_{b,h}^{\text{lig}} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\left(\tilde{\mathbf{u}}_{b,h,i} \odot \bar{\mathbf{v}}_{b,h,i}\right), \qquad \mathbf{f}_{b,h}^{\text{pkt}} = \frac{1}{1 + \sum_{j=1}^{L_b} \omega_{b,h,j}^{\text{pocket}}}\sum_{j=1}^{L_b} M_{p,b,j}\,\omega_{b,h,j}^{\text{pocket}}\left(\tilde{\mathbf{v}}_{b,h,j} \odot \bar{\mathbf{u}}_{b,h,j}\right).
```

Ghép nối $`[\mathbf{f}_b^{\text{lig}};\, \mathbf{f}_b^{\text{pkt}};\, \mathbf{f}_b^{\text{ctx}};\, \mathbf{t}_b] \in \mathbb{R}^{656} \to \text{LN}(\mathbf{W}_f(\cdot)) \in \mathbb{R}^{256}`$ (với $`\mathbf{f}_b^{\text{ctx}} = \hat{\mathbf{g}}_{d,b} \odot \hat{\mathbf{g}}_{p,b} \in \mathbb{R}^{128}`$ và 4 vô hướng nhiệt động $`\mathbf{t}_{b,h}`$ mỗi head).

> **Mệnh đề 1 (Bản thảo ban đầu — xem phản biện chỉnh sửa tại `02_critic_theory_review.md`).**
> (a) $`\lVert\mathbf{f}_{b,h}^{\text{lig}}\rVert_2 = \mathcal{O}(1)`$ và $`\lVert\mathbf{f}_{b,h}^{\text{pkt}}\rVert_2 = \mathcal{O}(1)`$ đều theo $`(N_b, L_b)`$.
> (b) Với cặp không gắn ($`S_{b,h,i,j} \ll \mu_h^{\text{solv}}, \mu_h^{\text{apo}}`$), $`\omega^{\text{bound}}, \omega^{\text{pocket}} \to 0 \implies \mathbf{f}^{\text{lig}}, \mathbf{f}^{\text{pkt}} \to \mathbf{0}`$.
> (c) Tỷ lệ túi gắn trên nền khi $`L_b \to \infty`$ với $`\beta_h = 1`$ (đã được Phản biện #1 chỉ ra cần sửa lại).

### 2.4 Đầu Phân Loại Siêu Cầu & Hàm Mất Mát 4 Thành Phần (Bản Thảo Ban Đầu)

MLP Residual 2 khối (LayerNorm-SwiGLU + Dropout) ánh xạ $`\mathbf{f}_b \in \mathbb{R}^{256} \to \mathbf{z}_b \in \mathbb{R}^{128}`$, chiếu lên $`\mathbb{S}^{127}`$:

```math
\begin{aligned}
\hat{\mathbf{z}}_b &= \frac{\mathbf{z}_b}{\lVert\mathbf{z}_b\rVert_2 + \epsilon} \in \mathbb{S}^{127}, &
\hat{\mathbf{w}} &= \frac{\mathbf{w}}{\lVert\mathbf{w}\rVert_2 + \epsilon} \in \mathbb{S}^{127}, &
c_b &= \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle \in [-1, +1], \\
\ell_b &= s \cdot c_b + b_0, &
s &= s_{\max}\sigma(\tilde{s}) \in (0, 10].
\end{aligned}
```

Hàm mất mát đề xuất ban đầu (sau đó đã rút gọn về 1 loss duy nhất ở `EquiBAN`):

```math
\mathcal{L}_{\text{ThermoBAN}} = \mathcal{L}_{\text{BCE}}^{(\varepsilon)}(\boldsymbol{\ell}, \mathbf{y}) + \lambda_{\text{rank}}\,\mathcal{L}_{\text{rank}}(\mathbf{c}, \mathbf{y}) + \lambda_{\text{align}}\,\mathcal{L}_{\text{align}}(\hat{\mathbf{G}}_d, \hat{\mathbf{G}}_p, \mathbf{y}) + \lambda_{\text{pkt}}\,\mathcal{L}_{\text{pkt}}(\boldsymbol{\omega}^{\text{pocket}}).
```

- **Mệnh đề 2 & 3 (Bản thảo ban đầu)**: Tách trực giao $`\frac{\partial \mathcal{L}_{\text{rank}}}{\partial s} \equiv 0, \frac{\partial \mathcal{L}_{\text{rank}}}{\partial b_0} \equiv 0`$ và kỳ vọng triệt tiêu đường tắt đơn biên qua $`\mathcal{L}_{\text{align}}`$ *(đã bị Phản biện #1 bác bỏ và thay bằng chứng minh chính xác hơn trong `03_theorist_distilled_spec.md`)*.
- **Non-DA vs. UDA tùy chọn**: Mặc định `DA.USE = False` (không đụng `target_train.csv`); tùy chọn `ThermoBAN-UDA` dùng Hyperspherical CORAL + Margin-Filtered IM.

---

## 3. Đặc Tả Cài Đặt Đề Xuất Ban Đầu (Chưa Rút Gọn)

- **Thuốc**: `100-D` nguyên tử + `10-D` liên kết + BFS → `PharmGT` 4 tầng (`~525K` tham số).
- **Protein**: ESM-2 35M đóng băng tầng `{6,9,12}` (`max_len=1200`) + `8-D` lý sinh AA → `StructESM` (`~395K` tham số).
- **Tương tác & Decoder**: `ThermoAttention` ($`H=4, d_h=64`$, `~340K`) + `HypersphericalCalibratedDecoder` (`~205K`).
- **Tổng**: `~1.46M` tham số huấn luyện, `0` tầng `BatchNorm`.
- **Tối ưu hóa**: AdamW tách biệt (`WD=0.02` random / `0.05` cluster; `0.0` cho norm/bias/scale), `LR = 1.5e-4` (random) / `1.0e-4` (cluster), warmup 5 epoch + cosine về `1e-6`, clip `2.0`, `EMA = 0.998`, 100 epoch, `seed=42`.

---

## 4. Các Giả Thuyết Có Thể Kiểm Chứng (Bản Thảo Ban Đầu)

- **H1**: `PharmGT` phá trần `0.9631` trên BindingDB random → ≥ 0.968–0.974 AUROC.
- **H2**: Đầu siêu cầu cắt mạnh Test Loss trên cả 4 benchmark (`BioSNAP cluster: 1.1385 → <0.56`, `BindingDB cluster: 0.7975 → <0.62`, `BioSNAP random: 0.6264 → <0.36`, `BindingDB random: 0.3437 → <0.25`).
- **H3**: Loại bỏ trượt BN + đường tắt biên + ghi nhớ tầng cuối ESM chặn sụp đổ epoch 10 trên BindingDB cluster (`0.6664 → >= 0.720–0.765` AUROC) và nâng BioSNAP cluster (`0.7895 → >= 0.825–0.855`).
- **H4**: Bể dung môi gom > 75% attention protein vào < 12% residue và kéo $`\omega^{\text{bound}} \ll 0.3`$ trên mẫu âm.
- **H5**: ESM đa tầng `{6,9,12}` học $`\pi_6 + \pi_9 \gt 0.4`$ và tăng cluster AUROC tối thiểu `+0.015`.
- **H6**: Cân bằng Sensitivity/Specificity và vượt trội đồng đều trên Acc/F1/Prec/Sens/Spec.
- **H7**: `ThermoBAN-UDA` tùy chọn cộng thêm `+0.010–0.025` AUROC trên cluster mà không dao động như CDAN.
