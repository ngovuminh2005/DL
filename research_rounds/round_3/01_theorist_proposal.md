# Đề Xuất Lý Thuyết Vòng 3: **EquiBAN v3** (*Neo Dư ESM-2 Chuẩn Hóa, Cân Bằng Túi Gắn Liên Kết & Đối Sánh Cân Bằng Độ Thuần*)

**Tài liệu đối chiếu & yêu cầu giải quyết:** Phản biện độc lập #4 ([05_critic_empirical_review.md](../round_2/05_critic_empirical_review.md), 5 yêu cầu bắt buộc `R3-1` đến `R3-5`), báo cáo thực nghiệm Vòng 2 ([04_experiments_and_analysis.md](../round_2/04_experiments_and_analysis.md)), và kết quả Vòng 1 ([05_experiments_and_analysis.md](../round_1/05_experiments_and_analysis.md)).

---

## 1. Tóm Tắt: Vấn Đề – Giải Pháp – Kết Quả

1. **Vấn đề nhìn từ Vòng 1 và Vòng 2**: Vòng 1 thắng đỉnh `BioSNAP cluster` (`0.8127`), Vòng 2 thắng đỉnh `BindingDB random` (`0.9646 / 0.9659`, `+69%` `Pure Interaction Gain`), nhưng `BindingDB cluster` vẫn sụp đổ (`0.51`). Bốn nguyên nhân được xác định:
   - Căn giữa nội chuỗi ở Vòng 2 xóa ngữ cảnh nếp gấp ESM-2, đẩy $`L_{\text{eff}}/L`$ phình lên `71–91%`.
   - Cặp `l_gam + 10x LR` triệt tiêu độ chiếm dụng, khiến $`\gamma_{\text{pos}} \approx \gamma_{\text{neg}} \approx 0.08`$.
   - Độ dốc gốc $`s/r_0 = 21.6`$ khuếch đại nhiễu OOD thành `Test Loss = 1.38`.
   - `EquiProteinESM` (`309K`) thiếu neo dư, lại dùng định tuyến tách rời $`\mathbf{q}\mathbf{k}^\top`$, nên đã ghi nhớ `66.9%` đồng-cụm thuần `0/1` (`1-NN = 0.444` so với `50-NN = 0.629` của ESM-2 đóng băng).
2. **Giải pháp về kiến trúc (`R3-1` đến `R3-3`)**:
   - Bỏ hoàn toàn căn giữa nội chuỗi và neo `EquiProteinESMv3` vào phép chiếu tuyến tính ESM-2 đóng băng có khớp chuẩn (*norm-matched*).
   - Thay $`\mathbf{q}\mathbf{k}^\top`$ tách rời bằng **năng lượng song tuyến gắn kết** cùng **độ đo túi gắn protein dùng chung, đã chuẩn hóa** $`\pi^{\text{site}}`$, đối trọng với bể dung môi tăng theo chiều dài $`Z_{\text{solv}} = L_b\exp(\mu_h)`$.
   - Chiếu readout vào **quả cầu mở có cổng** $`\bar{\gamma}`$ với $`r_0 = 1.0`$ (độ dốc gốc êm hơn, `2.88`).
3. **Giải pháp về thống kê (`R3-4`)** gồm ba phần:
   - Trọng số BCE theo độ thuần thực thể, chỉ tính trên tập `train` và bảo toàn chính xác prior.
   - Bộ lấy mẫu một lượt `ContrastPairedSampler` với `25%` cặp cùng thực thể trái nhãn, giúp triệt tiêu đồng nhất $`g_P(p)`$ và $`g_D(d)`$ trên `100%` bước cập nhật.
   - Mục tiêu `Non-Cognate Null Grounding` phân rã phương sai $`\mathcal{L}_{\text{null}}^{(3)}`$, thay `l_gam` bằng $`\mathrm{Var}(\bar{\gamma}^{\text{cf}})`$.

   Toàn bộ thiết kế có đúng **`919,356` tham số (`0.919M` ≤ 1.08M)**, `0` BatchNorm, `0` buffer, tại **`1x LR = 5e-5` đồng nhất**.

---

## 2. Phương Trình Chính Xác Của 4 Khối Kiến Trúc & Hàm Mục Tiêu (`EquiBAN v3`)

### 2.1. Khối 1: `EquiProteinESMv3` — Neo Dư ESM-2 Đóng Băng Khớp Chuẩn (`309,824` tham số, giải `R3-1`)

Cho embedding đóng băng $`\mathbf{E}_{\text{ESM}}[p_b, j] \in \mathbb{R}^{480}`$ (mặt nạ $`M_{p,b,j} \in \{0, 1\}`$, độ dài $`L_b = \sum_{j=1}^{L} M_{p,b,j}`$), ta tách riêng **nhánh neo tuyến tính ESM-2** $`\mathbf{h}^{\text{anc}}_{b,j}`$ và **nhánh dư cục bộ Dilated Conv1d** $`\Delta\mathbf{c}_{b,j}`$ (3 khối Pre-LN `Conv1d`, $`k=5`$, $`d \in \{1, 2, 4\}`$, $`\text{Drop} = 0.20`$):

```math
\begin{aligned}
\bar{\mathbf{e}}_{b,j} &= \mathrm{Drop}^{\text{tok}}_{0.10}\!\Big(\mathrm{LN}_{\text{in}}\!\big(\mathbf{E}_{\text{ESM}}[p_b, j]\big)\Big) \in \mathbb{R}^{480}, \\
\mathbf{h}^{\text{anc}}_{b,j} &= \big(\mathbf{W}_{\text{anc}}\,\bar{\mathbf{e}}_{b,j} + \mathbf{b}_{\text{anc}}\big)\,M_{p,b,j} \in \mathbb{R}^{128}, \qquad \Delta\mathbf{c}_{b,j} = \mathbf{c}^{(3)}_{b,j} - \mathbf{h}^{\text{anc}}_{b,j}, \\
\mathbf{H}_{p,b,j} &= \mathrm{LN}_{\text{out}}\!\Big(\mathrm{LN}_{\text{no-aff}}(\mathbf{h}^{\text{anc}}_{b,j}) + \boldsymbol{\alpha} \odot \mathrm{Drop}_{0.20}\!\big(\mathrm{LN}_{\text{no-aff}}(\Delta\mathbf{c}_{b,j})\big)\Big)\,M_{p,b,j},
\end{aligned}
```

trong đó cổng dư theo kênh bị chặn trên chặt chẽ:

```math
\boldsymbol{\alpha} = 0.60\,\sigma(\text{raw}_\alpha) \in (0, 0.60)^{128}, \qquad \boldsymbol{\alpha}^{(0)} = 0.20 \quad \big(\text{raw}_\alpha^{(0)} = -\ln 2 \approx -0.6931\big).
```

**Ràng buộc hình học**: Do cả $`\mathrm{LN}_{\text{no-aff}}(\mathbf{h}^{\text{anc}}_{b,j})`$ và $`\mathrm{LN}_{\text{no-aff}}(\Delta\mathbf{c}_{b,j})`$ đều có cùng chuẩn $`\sqrt{128}`$ còn $`\alpha_c \lt 0.60`$, biểu diễn đầu ra trước $`\mathrm{LN}_{\text{out}}`$ luôn giữ độ tương đồng cosin tối thiểu $`1/\sqrt{1 + 0.60^2} \approx \mathbf{85.7\%}`$ với đa tạp tuyến tính của ESM-2 đóng băng xuyên suốt `100` epoch — chặn hoàn toàn việc CNN uốn đa tạp `50-NN` (`0.629`) thành mã định danh `1-NN` (`0.444`).

---

### 2.2. Khối 2: `TiedPocketBANv3` — Năng Lượng Song Tuyến Gắn Kết & Độ Đo Túi Gắn Dùng Chung (`135,761` tham số, giải `R3-2`)

Giữ $`H = 8`$ head, $`d_h = 64`$ (512 kênh), **XÓA BỎ hoàn toàn căn giữa nội chuỗi** (*no within-sequence centering*) và chỉ căn giữa theo chiều kênh (`dim = -1`):

1. **Biểu diễn đơn vị gắn kết & năng lượng song tuyến**:

```math
\begin{aligned}
\hat{\mathbf{u}}_{b,h,i} &= \mathrm{unit}\!\Big(\mathbf{W}_{u,h}\mathbf{h}_{d,b,i} - \mathrm{mean}_{\text{ch}}(\mathbf{W}_{u,h}\mathbf{h}_{d,b,i})\Big) \in \mathbb{S}^{63} \cap \mathbf{1}^\perp, \\
\hat{\mathbf{v}}_{b,h,j} &= \mathrm{unit}\!\Big(\mathbf{W}_{v,h}\mathbf{h}_{p,b,j} - \mathrm{mean}_{\text{ch}}(\mathbf{W}_{v,h}\mathbf{h}_{p,b,j})\Big) \in \mathbb{S}^{63} \cap \mathbf{1}^\perp, \\
\hat{\mathbf{q}}_{b,h,i} &= \mathrm{unit}\!\big(\mathbf{a}_h \odot \hat{\mathbf{u}}_{b,h,i}\big) \quad \big(\mathbf{a}_h \in \mathbb{R}^{64},\; \mathbf{a}_h^{(0)} = \mathbf{1}\big), \qquad e^{\text{pair}}_{b,h,i,j} = \langle \hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{v}}_{b,h,j}\rangle \in [-1, 1].
\end{aligned}
```

Việc buộc định tuyến $`\hat{\mathbf{q}}`$ đi chung không gian $`\mathbf{W}_{u,h}, \mathbf{W}_{v,h}`$ với readout qua trọng số đường chéo $`\mathbf{a}_h`$ loại bỏ hoàn toàn kẽ hở định tuyến băm tách rời $`\mathbf{q}\mathbf{k}^\top`$ đồng thời cắt giảm một nửa số ma trận chiếu (`262K -> 136K`).

2. **Độ đo túi gắn protein dùng chung chuẩn hóa** (MLP `128 -> 32 -> 1`, `site_fc2` khởi tạo $`\text{std} = 0.02`$, $`\tau_{\text{site}} = 2.5`$):

```math
\pi^{\text{site}}_{b,j} = \frac{M_{p,b,j}\exp\!\big(2.5\tanh(s^{\text{site}}_{b,j})\big)}{\sum_{j'=1}^{L} M_{p,b,j'}\exp\!\big(2.5\tanh(s^{\text{site}}_{b,j'})\big)}, \qquad \sum_{j=1}^{L} \pi^{\text{site}}_{b,j} \equiv 1.
```

3. **Chứng minh triệt tiêu chính xác** $`L_b`$ **giữa tử và mẫu với bể dung môi mở rộng theo chiều dài** $`Z_{\text{solv}} = L_b\exp(\mu_h)`$:
   Để độ ưu tiên túi gắn trên từng residue $`w^{\text{site}}_{b,j} = L_b\,\pi^{\text{site}}_{b,j}`$ mang tính mở rộng bậc 1 theo chiều dài chuỗi ($`\sum_{j=1}^L w^{\text{site}}_{b,j} = L_b`$) tương xứng với bể dung môi $`Z_{\text{solv}} = L_b\exp(\mu_h)`$, phân bố cân bằng chính tắc lớn được viết tường minh:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\big(L_b\,\pi^{\text{site}}_{b,j}\big)\exp\!\big(\beta_h e^{\text{pair}}_{b,h,i,j}\big)}{L_b\exp(\mu_h) + \sum_{j'=1}^{L} M_{p,b,j'}\big(L_b\,\pi^{\text{site}}_{b,j'}\big)\exp\!\big(\beta_h e^{\text{pair}}_{b,h,i,j'}\big)} = \frac{\pi^{\text{site}}_{b,j}\exp\!\big(\beta_h e^{\text{pair}}_{b,h,i,j}\big)}{\exp(\mu_h) + \sum_{j'=1}^{L} \pi^{\text{site}}_{b,j'}\exp\!\big(\beta_h e^{\text{pair}}_{b,h,i,j'}\big)}.
```

Nhân tử $`L_b \gt 0`$ **triệt tiêu chính xác giữa tử và mẫu**, mang lại bất biến độ dài chuỗi nghiêm ngặt cho mọi $`L_b \in [32, 1022]`$; đồng thời $`\pi^{\text{site}}_{b,j}`$ dẫn hướng toàn bộ nguyên tử phối tử hội tụ về cùng một túi gắn nhất quán ($`L_{\text{eff}}/L \le 25\%`$). Các tham số nhiệt động học ở **`1x LR = 5e-5` đồng nhất** (xóa hoàn toàn `10x LR`):

```math
\beta_h = 1 + 19\,\sigma(2\,\text{raw}_{\beta,h}), \qquad \mu_h = -0.5 + 3.0\,\sigma(2\,\text{raw}_{\mu,h}),
```

khởi tạo lệch tầng $`\beta_h^{(0)} = \mathrm{linspace}(6.0, 10.0, 8)`$ và $`\mu_h^{(0)} = \mathrm{linspace}(0.30, 0.90, 8)`$.

4. **Readout bậc nhất tỉ lệ** $`\sqrt{64} = 8`$:

```math
\begin{aligned}
\theta_{b,h,i} &= M_{d,b,i}\sum_{j=1}^{L} P_{b,h}(j \mid i), \qquad \mathbf{z}_{b,h,i} = 8\,\hat{\mathbf{u}}_{b,h,i} \odot \left(\sum_{j=1}^{L} P_{b,h}(j \mid i)\,\hat{\mathbf{v}}_{b,h,j}\right) \in \mathbb{R}^{64}, \\
\mathbf{f}_{b,h} &= \frac{\sum_{i=1}^{N} M_{d,b,i}\,\mathbf{z}_{b,h,i}}{4.0 + \sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \mathrm{Drop}_{0.15}\!\big(\mathrm{concat}_{h=1}^{8}\,\mathbf{f}_{b,h}\big) \in \mathbb{R}^{512}, \\
\bar{\gamma}_b &= \frac{1}{H N_b}\sum_{h=1}^{8}\sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i} \in (0, 1).
\end{aligned}
```

---

### 2.3. Khối 3: `OccupancyGatedUnitBallHead` — Quả Cầu Mở Có Cổng $`\bar{\gamma}`$ & Kiểm Định Dấu (`163,971` tham số, giải `R3-3`)

Sử dụng MLP không bias chặn chuẩn Frobenius không buffer ($`c_1 = 33.94`$, $`c_2 = 16.97`$, khởi tạo `kaiming_normal_`) và nâng bán kính làm mượt lên $`r_0 = 1.0`$:

```math
\begin{aligned}
\mathbf{z}_b &= \mathbf{W}_{2,\text{eff}}\mathrm{Drop}_{0.20}\!\big(\mathrm{SiLU}(\mathbf{W}_{1,\text{eff}}\mathbf{f}_b)\big) \in \mathbb{R}^{128}, \\
\tilde{\mathbf{z}}_b &= \bar{\gamma}_b\,\frac{\mathbf{z}_b}{\sqrt{1.0 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1), \\
\ell_b &= b_0 + w_\gamma(\bar{\gamma}_b - 0.5) + s\,\langle \hat{\mathbf{w}}, \tilde{\mathbf{z}}_b\rangle,
\end{aligned}
```

trong đó:

```math
s = 8.0\,\sigma(2\,\text{raw}_s)\;\big(s^{(0)} = 6.0\big), \qquad w_\gamma = 2.0\,\sigma(\text{raw}_{w_\gamma})\;\big(w_\gamma^{(0)} = 1.0\big), \qquad b_0 = \mathrm{logit}(\bar{y}_{\text{train}}) + 0.85\tanh(\text{raw}_{b_0}).
```

- **Kiểm định dấu của số hạng** $`+w_\gamma(\bar{\gamma}_b - 0.5)`$: Nếu chỉ dùng cổng nhân $`\bar{\gamma}_b`$ trên $`\tilde{\mathbf{z}}_b`$, đạo hàm $`\partial \ell_b/\partial \bar{\gamma}_b = s\langle\hat{\mathbf{w}}, \mathbf{z}_b\rangle / \sqrt{1 + \lVert\mathbf{z}_b\rVert_2^2}`$ đổi dấu âm khi $`\langle\hat{\mathbf{w}}, \mathbf{z}_b\rangle \lt 0`$ — khiến gradient BCE có thể **đẩy tăng** $`\bar{\gamma}_b`$ trên cặp âm để khuếch đại logit âm (gây nghịch đảo $`\gamma_{\text{neg}} \gt \gamma_{\text{pos}}`$). Cộng thêm số hạng đơn điệu dương $`+w_\gamma(\bar{\gamma}_b - 0.5)`$ ($`w_\gamma \in (0, 2)`$) cố định chiều vật lý $`\partial\ell_b/\partial\bar{\gamma}_b\big\rvert_{\mathbf{z}_b=\mathbf{0}} = +w_\gamma \gt 0`$, tự nhiên đẩy $`\gamma_{\text{pos}} \gg \gamma_{\text{neg}}`$ mà **không cần `l_gam`**, đồng thời trung hòa gần 0 tại Epoch 0 ($`w_\gamma^{(0)}(\bar{\gamma}^{(0)} - 0.5) \approx -0.02`$).
- **Độ dốc hữu hiệu tại gốc theo** $`\mathbf{z}_b`$:

```math
\left.\frac{\partial \ell_b}{\partial \lVert\mathbf{z}_b\rVert_2}\right\rvert_{\mathbf{z}_b = \mathbf{0}} = \frac{\bar{\gamma}^{(0)}\,s^{(0)}}{r_0} \approx \frac{0.48 \times 6.0}{1.0} = \mathbf{2.88},
```

êm hơn **`7.5x`** so với mức `21.61` của Vòng 2 và thỏa sâu ngưỡng $`s/r_0 \le 6.0`$ (`R3-3`), chặn đứng khuếch đại nhiễu OOD thành `Test Loss = 1.38`.

---

### 2.4. Khối 4: Hàm Mục Tiêu Thống Nhất Chống Ghi Nhớ Đồng-Cụm (`1x LR = 5e-5`, `LABEL_SMOOTH = 0.0`, giải `R3-4`)

1. **Trọng số độ thuần thực thể bảo toàn prior (chỉ tính trên tập `train`)**: Với mỗi protein $`P`$ (tương tự thuốc $`D`$), tính xác suất dương làm mượt Laplace $`q_P = (n_P^+ + 0.5)/(n_P + 1)`$, chỉ số hỗn hợp $`u_P = 4\,q_P(1 - q_P) \in (0, 1]`$, và trọng số thô:

```math
\tilde{w}_i = 0.25 + 0.75\sqrt{u_{P(i)}\,u_{D(i)}} \in (0.25, 1.0].
```

Chuẩn hóa riêng trong từng lớp $`y \in \{0, 1\}`$ để $`w_i = \tilde{w}_i / \mathrm{mean}_{k: y_k = y_i}(\tilde{w}_k)`$, bảo đảm đồng thời $`\mathbb{E}[w_i] = 1`$ và $`\mathbb{E}[w_i y_i] = \bar{y}_{\text{train}}`$ (giảm tới `4x` ảnh hưởng của các cặp thuần `0/1` mà không làm lệch prior $`b_0`$).

2. **Bộ lấy mẫu một lượt `ContrastPairedSampler`**: Gieo mầm `seed + epoch`, sinh đúng $`\lfloor N/B\rfloor`$ batch kích thước $`B`$, mỗi dòng dữ liệu được duyệt **tối đa `1` lần/epoch**. Mỗi batch chứa $`B/8`$ cặp trái nhãn rời nhau cùng protein hoặc cùng thuốc (chiếm **`25%`** batch, ký hiệu $`\mathcal{M}_{\pm}`$) cộng **`75%`** mẫu i.i.d. Hiệu $`\ell_{i^+} - \ell_{i^-}`$ trên $`(i^+, i^-) \in \mathcal{M}_{\pm}`$ **triệt tiêu đồng nhất** $`g_P(p)`$ và $`g_D(d)`$ trên `100%` bước huấn luyện.

3. **Hàm mất mát thống nhất** ($`\lambda_{\text{contra}} = 0.25`$, $`\lambda_{\text{null}} = 0.50`$, cả hai warmup tuyến tính `3` epoch đầu):

```math
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B} w_i\,\mathrm{BCEWithLogits}(\ell_i, y_i) + \lambda_{\text{contra}}(t)\,\frac{1}{\lvert\mathcal{M}_{\pm}\rvert}\sum_{(i^+, i^-) \in \mathcal{M}_{\pm}} \mathrm{softplus}\!\big(-(\ell_{i^+} - \ell_{i^-})\big) + \lambda_{\text{null}}(t)\,\mathcal{L}_{\text{null}}^{(3)},
```

trong đó thành phần neo tâm phản thực sạch va chạm $`\mathcal{C}`$ **xóa bỏ hoàn toàn `l_gam`** và thay bằng $`\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}^{\text{cf}})`$:

```math
\mathcal{L}_{\text{null}}^{(3)} = \mathrm{Var}_{\mathcal{C}}(\tilde{\mathbf{z}}^{\text{cf}}) + 0.25\,\lVert\mathrm{mean}_{\mathcal{C}}(\tilde{\mathbf{z}}^{\text{cf}})\rVert_2^2 + \mathrm{mean}_{\mathcal{C}}\!\big[\max(0, \langle\hat{\mathbf{w}}, \tilde{\mathbf{z}}^{\text{cf}}\rangle)^2\big] + \mathrm{Var}_{\mathcal{C}}(\bar{\gamma}^{\text{cf}}).
```

Việc thay `l_gam` bằng $`\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}^{\text{cf}})`$ ép độ chiếm dụng trên cặp không khớp phải bất biến theo danh tính thuốc/protein (xóa đường tắt đơn phương thức đi qua kênh $`\bar{\gamma}`$) nhưng **không bao giờ đẩy tăng** $`\mu_h`$ **hay triệt tiêu** $`\bar{\gamma} \to 0.08`$.

---

## 3. Kiểm Kê Tham Số, Động Lực Học Epoch 0 & Kế Hoạch Thực Nghiệm

### 3.1. Bảng Kiểm Kê Tham Số Chính Xác (**`919,356`** ≤ 1.08M, `0` BatchNorm, `0` buffer)

| Khối kiến trúc | Đặc tả tinh gọn | Tham số | Tỉ trọng | So với Vòng 2 |
|---|---|---:|---:|---:|
| **`EquiDrugGNNv2`** | Giữ nguyên từ Vòng 2: `80->128` + `3` khối Pre-LN (`4-Bond MPNN` + chú ý trắc địa bất đối xứng 4 × 24 + FFN, `Drop 0.15`) | **`309,800`** | `33.7%` | `0` |
| **`EquiProteinESMv3`** | `ESM-2 35M` đóng băng + Neo tuyến tính `480->128` + `3` khối Pre-LN Dilated ResConv (`k=5, d=1,2,4`, `Drop 0.20`) + `raw_alpha[128]` | **`309,824`** | `33.7%` | `+128` |
| **`TiedPocketBANv3`** | $`H=8, d_h=64`$: `W_u, W_v` (`2 x 128x512`) + `a_h[512]` + MLP túi gắn `128->32->1` + `raw_beta[8], raw_mu[8]` | **`135,761`** | `14.8%` | `-126,399` |
| **`OccupancyGatedUnitBallHead`** | `W_1(512,256)` + `W_2(256,128)` (chặn Frobenius không bias/buffer) + $`\mathbb{B}^{128}(1)`$ ($`r_0=1.0`$) + `w[128]` + `raw_s, raw_w_gam, raw_b0` | **`163,971`** | `17.8%` | `+1` |
| **TỔNG CỘNG** | **`0` tầng `BatchNorm`, `0` buffer**, thấp hơn `1.08M` tới **`160K`** tham số | **`919,356`** | **`100.0%`** | **`-126,270` (`-12.1%`)** |

### 3.2. Thiết Lập Tối Ưu Hóa & Kiểm Định Động Lực Học Epoch 0

- **Tốc độ học đồng nhất tuyệt đối (`1x LR = 5e-5`)**: Áp dụng **`LR = 5e-5`** cho `100%` tham số (xóa hoàn toàn nhóm `10x LR`). `MAX_EPOCH = 100`, `SEED = 42`, `BATCH_SIZE = 64` (`random`) / `32` (`cluster`), `WARMUP = 3`, `COSINE = True`, `CLIP = 2.0`, `EMA = 0.999`, `LABEL_SMOOTH = 0.0`.
- **Chính quy hóa Weight Decay (`AdamW`)**: `WD = 0.01` (`random`) / `0.05` (`cluster`) chỉ áp dụng lên ma trận 2D (ngoại trừ `dist_bias`, `g_bond`, `bond_bias`, `a_bilin`); **`WD = 0.0`** trên toàn bộ tham số 1D, chuẩn hóa, bias và vô hướng.
- **Mốc kiểm định Epoch 0 bắt buộc trước khi chạy đầy đủ**:
  - Độ chiếm dụng từng head $`\gamma_h^{(0)} \in [0.470, 0.495]`$ (trung bình `0.480`) **bất biến trên toàn miền độ dài** $`L_b \in [32, 1022]`$.
  - Chuẩn đặc trưng ở vùng tuyến tính êm: $`\lVert\mathbf{f}^{(0)}\rVert_2 \approx 0.55`$, $`\lVert\mathbf{z}^{(0)}\rVert_2 \approx 0.40 \sim r_0 = 1.0`$.
  - Độ dốc hữu hiệu tại gốc ≈ 2.88 (so với `21.61` ở Vòng 2), độ lệch khởi tạo $`w_\gamma^{(0)}(\bar{\gamma}^{(0)} - 0.5) \approx -0.02`$.

### 3.3. Kế Hoạch 2 Bước Ablation & Kiểm Chứng Toàn Diện 4/4 Benchmark

| Bước | Cấu hình thực nghiệm | Mục tiêu kiểm chứng định lượng (đối chiếu `R3-5`) |
|---|---|---|
| **Bước 1 (`V3-A`: Kiến trúc thuần)** | `EquiBAN v3` (`919,356` tham số, `1x LR = 5e-5`) + $`\mathcal{L}_{\text{null}}^{(3)}`$ ($`\lambda_{\text{null}} = 0.50`$), đặt $`w_i \equiv 1`$ và $`\lambda_{\text{contra}} = 0`$ trên `BioSNAP cluster` & `BindingDB cluster` | Tách riêng hiệu lực của `R3-1`–`R3-3`: xác nhận $`L_{\text{eff}}/L \le 25\%`$, $`\gamma_{\text{pos}} - \gamma_{\text{neg}} \ge +0.05`$, khôi phục/vượt đỉnh `BioSNAP cluster >= 0.815`, và chặn sụp đổ `OOD Loss < 0.68` nhờ Neo dư ESM-2 + độ dốc gốc `2.88`. |
| **Bước 2 (`V3-Full`: Toàn phần `EquiBAN v3`)** | Bật đầy đủ trọng số độ thuần bảo toàn prior + `ContrastPairedSampler` ($`\lambda_{\text{contra}} = 0.25`$) + $`\mathcal{L}_{\text{null}}^{(3)}`$ ($`\lambda_{\text{null}} = 0.50`$) trên **cả 4/4 benchmark** (`BindingDB random`, `BioSNAP random`, `BioSNAP cluster`, `BindingDB cluster`) | Nghiệm thu trọn bộ ngưỡng `R3-5`: `BindingDB random >= 0.965 / 0.958` (`Loss < 0.28`, `Intra-P >= 0.895`), `BioSNAP random >= 0.930 / 0.931` (`Loss < 0.40`), `BioSNAP cluster >= 0.815 / 0.825` (`Ep100 >= 0.795`), `BindingDB cluster >= 0.685 / 0.615` (`Loss < 0.68`, `Ep100 >= 0.66`, $`\Delta_{\text{int}} \ge +0.08`$). |
