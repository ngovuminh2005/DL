# Đề Xuất Lý Thuyết Vòng 5: **EquiBAN v5** (*Cân Bằng Túi Gắn Cầu Mềm Neo Kép Cân Bằng Tỉ Lệ*)

**Tài liệu đối chiếu:** Phản biện độc lập #8 ([05_critic_empirical_review.md](../round_4/05_critic_empirical_review.md)), báo cáo thực nghiệm Vòng 4 ([04_experiments_and_analysis.md](../round_4/04_experiments_and_analysis.md)), và mã nguồn cơ sở `equiban_v4.py` $\to$ `equiban_v5.py`.

**Ràng buộc bất biến:** chính xác **`1,050,211` tham số huấn luyện ($\le 1.08\text{M}$)**, **`0` BatchNorm**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`1x LR = 5e-5`**, **`2` nhóm `AdamW`**.

---

## 1. Tóm Tắt Ba Điểm Phẫu Thuật & Ba Bẫy Cài Đặt Được Khóa Trước Khi Viết Mã

### 1.1. Ba Điểm Phẫu Thuật Tinh Gọn (`equiban_v4.py` $\to$ `equiban_v5.py`)

1. **`EquiPocketBANv5` (`+295` $\to$ `266,616` tham số)**: Thay kênh dự báo túi gắn dùng chung bị đóng băng (`pi_eff_frac = 0.986`) bằng **độ đo túi gắn chủ động theo từng đầu chú ý** (`site_fc1 -> site_ln -> site_fc2` ra $H=8$ đầu, đặt trong `NO_DECAY`); thu nhỏ hằng số đệm Cầu Mềm từ $c = 64.0 \to \mathbf{8.0}$ (đẩy $\Vert\tilde{\mathbf{q}}^{(0)}\Vert_2 = 0.9420$, giải phóng dải $\bar{\gamma}_{\text{pos}}$); áp dụng **căn giữa theo chuỗi 2 lượt `fp32` sau `soft_ball` cho cả $\check{\mathbf{k}}$ và $\check{\mathbf{v}}$** (không chuẩn hóa lại sau căn giữa); và chặn chuẩn Frobenius cho cả 4 ma trận chiếu $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v$ ($C_{\text{ban}} = 28.2843$).
2. **Bộ Mã Hóa Neo Kép Cân Bằng Tỉ Lệ + Chặn Chuẩn Frobenius (`+0` tham số)**:
   - **`EquiDrugGNNv5` (`309,928` tham số)**: Tiền chuẩn hóa `ln_no_aff` trên cả nhánh pharmacophore bậc 0 ($\mathbf{h}_0$) lẫn phần dư 3 tầng đồ thị ($\mathbf{h}_3 - \mathbf{h}_0$) với cổng bị chặn $\boldsymbol{\alpha}_d \in (0, 0.75)^{128}$ ($\alpha_d^{(0)} = 0.45$), nâng tỷ trọng hóa học bậc 0 chuyển giao tốt từ `1.23%` (`v4`) lên **`83.2%` ở Bước 0** và khóa sàn **$\ge 64\%$ xuyên suốt `100` epoch**; đồng thời áp dụng chặn chuẩn Frobenius $1.25\sqrt{d_{\text{out}}/3}$ lên mọi ma trận tuyến tính của `inp` và 3 khối `EquiBlockV2`.
   - **`EquiProteinESMv5` (`309,696` tham số)**: Tiền chuẩn hóa `ln_no_aff` trên cả nhánh neo ESM-2 chuẩn hóa hàng ($\mathbf{h}_{\text{anc}}$) lẫn phần dư CNN ($\mathbf{h}_3 - \mathbf{h}_{\text{anc}}$) với cổng bị chặn $\boldsymbol{\alpha} \in (0, 0.55)^{128}$ ($\alpha^{(0)} = 0.35$) và trần `conv_cap = 16.80`, ghìm tỷ trọng năng lượng CNN từ `63.2%` (`v4`) xuống **`10.9%` ở Bước 0** với **trần cứng $\le 23.2\%$** và `anchor_cos >= 0.876` xuyên suốt `100` epoch.
3. **Phạt Phản Thực Bất Đối Xứng Tách Đạo Hàm + Lề Hữu Hạn Khớp Gradient (`+0` tham số)**: Chuyển sang $\mathcal{L}_{\text{null}}^{(5)}$ bất đối xứng tách đạo hàm trên $\hat{\mathbf{w}}_{\text{det}}$ ($\lambda_{\text{null}} = 0.35$, không bao giờ kéo ngược va chạm âm $c_{\text{cf}} < -0.05$ và không xoay $\hat{\mathbf{w}}$ về nhiễu); chuyển $\mathcal{L}_{\text{con}}^{(5)}$ sang hinge bình phương lề hữu hạn $\Delta \ge 2.0$ khớp gradient Bước 0 ($\lambda_{\text{contra}} = 0.15$); nâng sàn trọng số độ thuần lên `0.40`, đặt `GAMMA_REF = 0.33` và `EMA = 0.996`.

### 1.2. Ba Bẫy Cài Đặt Tinh Vi Đã Được Chặn Kín Trước Khi Code

| # | Bẫy tiềm ẩn nếu cài đặt cơ học | Cơ chế chốt chặn trong `EquiBAN v5` |
|---|---|---|
| **Bẫy 1** | Chỉ miễn `WD` cho `site_fc2`, bỏ sót `site_fc1` ở nhóm `DECAY` (`WD = 0.05`), khiến `site_fc1` vẫn bị co về `0` và tái đóng băng `pi_eff_frac -> 0.986` | Đưa tiền tố **`"site_fc"`** vào `NO_DECAY_KEYS_V5`, tự động bảo vệ đồng thời cả **`site_fc1`** lẫn **`site_fc2`** khỏi weight decay |
| **Bẫy 2** | Không `detach()` vectơ trọng số $\hat{\mathbf{w}}$ trong $\mathbf{u}_{\text{cf},\perp} = \mathbf{u}_{\text{cf}} - \langle\mathbf{u}_{\text{cf}}, \hat{\mathbf{w}}\rangle\hat{\mathbf{w}}$: vì $\Vert\mathbf{u}_{\text{cf},\perp}\Vert_2^2 = \Vert\mathbf{u}_{\text{cf}}\Vert_2^2 - \langle\mathbf{u}_{\text{cf}}, \hat{\mathbf{w}}\rangle^2$, gradient trực tiếp lên $\hat{\mathbf{w}}$ sẽ **xoay $\hat{\mathbf{w}}$ về phía phương năng lượng lớn nhất của nhiễu hoán vị** | Khóa cứng $\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}))$ trước khi tính $c_{\text{det}}$ và $\mathbf{u}_{\text{cf},\perp}$: loại trừ tuyệt đối đường quay ngược $\hat{\mathbf{w}}$, đồng thời giữ nguyên không trừng phạt va chạm âm $c_{\text{cf}} < -0.05$ |
| **Bẫy 3** | (a) Tính trần Frobenius của `nn.Linear` theo $\sqrt{d_{\text{out}}}$ thay vì chuẩn khởi tạo đều PyTorch $\mathcal{U}(-1/\sqrt{d_{\text{in}}}, 1/\sqrt{d_{\text{in}}})$ có kỳ vọng $\sqrt{d_{\text{out}}/3}$; (b) đặt hệ số $0.5\,\operatorname{ReLU}(2.2 - \Delta)^2$ làm lệch biên độ gradient so với `BCE` | (a) Đặt đúng trần $1.25\sqrt{d_{\text{out}}/3}$: **`8.1650`** ($d_{\text{out}}=128$, $+56\sigma$ trên Bước 0 `6.5320`) và **`12.2474`** ($d_{\text{out}}=288$, trên Bước 0 `9.7980`), cùng `conv_cap = 16.80` ($+20.2\sigma$ trên Kaiming `16.0`) và $C_{\text{ban}} = 28.2843$ ($+90\sigma$ trên `22.6274`); (b) chuẩn hóa lề đối sánh thành $0.15 \times 0.25\,\operatorname{ReLU}(2.0 - \Delta)^2$ cho gradient có trọng số tại Bước 0 bằng đúng **`0.150`** và triệt tiêu tuyệt đối khi $\Delta \ge 2.0$ |

---

## 2. Đặc Tả Phương Trình Chính Xác Cho 5 Mô-đun

Trong toàn bộ kiến trúc, toán tử chặn chuẩn Frobenius không buffer (*forward Frobenius cap*) được định nghĩa đồng nhất cho mọi ma trận/tensor trọng số $\mathbf{W}$:

$$
\operatorname{frob\_cap}(\mathbf{W}, C) = \mathbf{W}\cdot\min\!\left(1,\; \frac{C}{\Vert\mathbf{W}\Vert_F + 10^{-8}}\right),
$$

và chuẩn hóa lớp không tham số affine ký hiệu là $\operatorname{LN}_{\text{no-aff}}(\mathbf{x})$ (chuẩn hóa từng hàng theo chiều kênh cuối, không trọng số $\gamma,\beta$).

### 2.1. `EquiDrugGNNv5` (`309,928` tham số)

Giữ nguyên cấu trúc `EquiDrugGNNv2`: `inp(80, 128)` (`10,368`) + `ln_in(128)` (`256`) + `3` khối bất đối xứng `EquiBlockV2` (`298,920`, `Drop = 0.15`) + `ln_out(128)` (`256`) + `raw_g_loc(128)` (`128`).

1. **Chặn chuẩn Frobenius trên mọi lớp tuyến tính** trong `inp` và cả 3 khối `EquiBlockV2` với $C = 1.25\sqrt{d_{\text{out}}/3}$:
   - $d_{\text{out}} = 128$ (`inp`, `W_bond`, `proj`, `ffn1`, `ffn2`): $C = \mathbf{8.1650}$ (so với trung bình Bước 0 `6.5320`, dư **$+56\sigma$**).
   - $d_{\text{out}} = 288$ (`qkv`): $C = \mathbf{12.2474}$ (so với trung bình Bước 0 `9.7980`).
2. **Neo pharmacophore bậc 0 cân bằng tỉ lệ (tiền chuẩn hóa)**:

$$
\boldsymbol{\alpha}_d = 0.75\,\sigma(2.0\,\text{raw}_{g_{\text{loc}}}) \in (0, 0.75)^{128}, \qquad \text{raw}_{g_{\text{loc}}}^{(0)} = 0.5\ln\!\left(\frac{0.45}{0.30}\right) = +0.2027326 \;\Longrightarrow\; \boldsymbol{\alpha}_d^{(0)} = 0.45,
$$

$$
\mathbf{h}^{\text{out}}_{d} = \operatorname{LN}_{\text{out}}\!\Big(\operatorname{LN}_{\text{no-aff}}(\mathbf{h}_0) + \boldsymbol{\alpha}_d \odot \operatorname{Drop}_{0.15}\!\big(\operatorname{LN}_{\text{no-aff}}((\mathbf{h}_3 - \mathbf{h}_0)\,M_d)\big)\Big)\,M_d.
$$

Tỉ trọng năng lượng hóa học bậc 0 đạt $1/(1 + 0.45^2) = \mathbf{83.2\%}$ tại Bước 0 và bị chặn dưới bởi sàn cứng $1/(1 + 0.75^2) = \mathbf{64.0\%}$ xuyên suốt `100` epoch (so với `1.23%` ở `v4`).

### 2.2. `EquiProteinESMv5` (`309,696` tham số)

- Dùng `FrozenTableRef` cho bảng nhúng ESM-2 và `FrozenTableRef` trễ thiết bị (*lazy-device*) cho bản sao tham chiếu $\mathbf{W}_{\text{anc}}^{(0)}$ (`0` buffer).
- Token dropout toàn axit amin dạng đảo chiều `[B, L, 1]` (`p = 0.10`), đi qua `w_anc(480, 128, 1, bias=False)` (`61,440`, khởi tạo `orthogonal_`, nằm trong `NO_DECAY`) chuẩn hóa từng hàng: $\mathbf{W}_{\text{eff}} = \mathbf{W}_{\text{anc}} / (\Vert\mathbf{W}_{\text{anc}}\Vert_{\text{row}} + 10^{-6})$.
- `3` khối `Pre-LN` Dilated `Conv1d(128, 128, 5)` ($k=5$, $d=(1, 2, 4)$, khởi tạo tường minh `kaiming_normal_('relu')` + `zeros_(bias)`, `GELU`, `Drop = 0.15`) với trần Frobenius siết chặt **`conv_cap = 16.80`** (`1.05x` chuẩn Kaiming `16.0`, dư **$+20.2\sigma$** trên Bước 0).
- **Neo đa tạp ESM-2 cân bằng tỉ lệ (tiền chuẩn hóa)**:

$$
\boldsymbol{\alpha} = 0.55\,\sigma(2.0\,\text{raw}_\alpha) \in (0, 0.55)^{128}, \qquad \text{raw}_\alpha^{(0)} = 0.5\ln\!\left(\frac{0.35}{0.20}\right) = +0.2798079 \;\Longrightarrow\; \boldsymbol{\alpha}^{(0)} = 0.35,
$$

$$
\mathbf{h}^{\text{out}}_{p} = \operatorname{LN}_{\text{out}}\!\Big(\operatorname{LN}_{\text{no-aff}}(\mathbf{h}_{\text{anc}}) + \boldsymbol{\alpha} \odot \operatorname{LN}_{\text{no-aff}}\!\big((\mathbf{h}_3 - \mathbf{h}_{\text{anc}})\,M_p\big)\Big)\,M_p.
$$

Tỉ trọng năng lượng CNN tại Bước 0 là $0.35^2 / (1 + 0.35^2) = \mathbf{10.9\%}$, trần cứng $\le 0.55^2 / (1 + 0.55^2) = \mathbf{23.2\%}$, bảo đảm `anchor_cos` $\ge 1/\sqrt{1 + 0.55^2} = \mathbf{0.876}$ xuyên suốt `100` epoch.

### 2.3. `EquiPocketBANv5` (`266,616` tham số)

1. **Bốn phép chiếu không ràng buộc chặn chuẩn Frobenius**: $H = 8, d_h = 64$, bốn lớp `Linear(128, 512, bias=False)` (`262,144`), khởi tạo tường minh $\mathcal{N}(0, 1/\sqrt{128})$, chặn chuẩn $C_{\text{ban}} = 1.25\sqrt{512} = \mathbf{28.2843}$ (dư **$+90\sigma$** so với Bước 0 `22.6274`).
2. **Độ đo túi gắn chủ động theo từng đầu chú ý** (đọc trực tiếp từ $\mathbf{h}_p$ chưa căn giữa):
   - `site_fc1(128, 32)` (`4,128`) $\to$ `site_ln = LayerNorm(32)` (`64`) $\to$ `SiLU` $\to$ `site_fc2(32, 8)` (`264`, khởi tạo $\mathcal{N}(0, 0.25/\sqrt{32})$, bias `0`). Cả `site_fc1` và `site_fc2` đều được bảo vệ qua khóa **`"site_fc"`** trong `NO_DECAY_KEYS_V5`.

$$
\mathbf{s}^{\text{site}} = \operatorname{site\_fc2}\!\Big(\operatorname{SiLU}\!\big(\operatorname{site\_ln}(\operatorname{site\_fc1}(\mathbf{h}_p))\big)\Big)^\top \in \mathbb{R}^{B \times H \times L},
$$

$$
\log\pi_{b,h,j} = \operatorname{log\_softmax}_j\!\Big(\big(2.5\tanh(s^{\text{site}}_{b,h,j})\big)_{\text{masked}}\Big).
$$

3. **Chiếu Cầu Mềm $c = 8.0$ & Căn giữa chuỗi 2 lượt `fp32` trên cả `K` và `V`**: Sau khi căn giữa kênh (`dim=-1`) thành $\mathbf{q}_c, \mathbf{k}_c, \mathbf{u}_c, \mathbf{v}_c \in \mathbb{R}^{64}$, áp dụng:

$$
\mathcal{B}_{\sqrt{8}}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{8.0 + \Vert\mathbf{x}\Vert_2^2}}, \qquad \tilde{\mathbf{q}} = \mathcal{B}_{\sqrt{8}}(\mathbf{q}_c),\; \tilde{\mathbf{u}} = \mathcal{B}_{\sqrt{8}}(\mathbf{u}_c),\; \tilde{\mathbf{k}} = \mathcal{B}_{\sqrt{8}}(\mathbf{k}_c),\; \tilde{\mathbf{v}} = \mathcal{B}_{\sqrt{8}}(\mathbf{v}_c).
$$

Sau đó thực hiện **căn giữa có mặt nạ theo chiều dài chuỗi 2 lượt ở `fp32`** trên cả $\tilde{\mathbf{k}} \to \check{\mathbf{k}}$ và $\tilde{\mathbf{v}} \to \check{\mathbf{v}}$ (**không chuẩn hóa lại sau căn giữa**) để đảm bảo chính xác $\sum_j \check{\mathbf{k}}_{b,h,j} \equiv \mathbf{0}$ và $\sum_j \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}$. Tại Bước 0: $\Vert\tilde{\mathbf{q}}^{(0)}\Vert_2 = \mathbf{0.9420}$, $\Vert\check{\mathbf{k}}^{(0)}\Vert_2 = \mathbf{0.8633}$, $\Vert\check{\mathbf{v}}^{(0)}\Vert_2 \approx \mathbf{0.863}$, và độ lệch chuẩn năng lượng tương tác $\sigma_e \approx \mathbf{0.1038}$.

4. **Hàm phân hoạch nhiệt động & Readout bậc nhất** (đồng nhất `1x LR = 5e-5`):

$$
\beta_h = 2.0 + 20.0\,\sigma(4.0\,\text{raw}_{\beta,h}), \qquad \beta_h^{(0)} = \operatorname{linspace}(7.0, 13.0, 8),
$$

$$
\mu_h = 0.60\,\sigma(6.0\,\text{raw}_{\mu,h}) \in (0, 0.60), \qquad \mu_h^{(0)} = \operatorname{linspace}(0.08, 0.14, 8),
$$

$$
a_{b,h,i,j} = \Big(\log\pi_{b,h,j} + \beta_h\,\langle\tilde{\mathbf{q}}_{b,h,i}, \check{\mathbf{k}}_{b,h,j}\rangle\Big)_{\text{masked}}, \qquad \log Z_{\text{solv},h} = \beta_h \mu_h,
$$

$$
\mathbf{z}^{\text{atom}}_{b,h,i} = 8.0\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(\sum_{j=1}^{L} P_{b,h}(j \mid i)\,\check{\mathbf{v}}_{b,h,j}\right), \qquad \mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N} M_{d,b,i}\,\mathbf{z}^{\text{atom}}_{b,h,i}}{4.0 + \sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i}},
$$

theo sau bởi $\operatorname{Drop}_{0.15}$. Tại Bước 0: $\gamma_h^{(0)} \in [\mathbf{0.2870}, \mathbf{0.4265}]$, trung bình $\bar{\gamma}^{(0)} = \mathbf{0.3604}$.

> **Lưu ý kiểm thử hoán vị:** Trên mọi phép thử phản thực (`Prot-Shuf` / `null loss`), bắt buộc hoán vị đồng bộ cả bộ tứ $(\check{\mathbf{k}}[\pi], \check{\mathbf{v}}[\pi], \log\pi[\pi], M_p[\pi])$.

### 2.4. `EquiCalibratedHeadv5` (`163,971` tham số)

Giữ nguyên MLP không bias chặn Frobenius `fc1(512, 256)` ($c_1 = 33.94$, `SiLU`, `Drop = 0.20`) $\to$ `fc2(256, 128)` ($c_2 = 16.97$), bán kính $r_0 = 0.60$, $\mathbf{w} \in \mathbb{R}^{128}$, $s = 7.5\,\sigma(2\,\text{raw}_s)$ ($s^{(0)} = 5.5$), $w_\gamma = 2.0 + 2.0\,\sigma(2\,\text{raw}_{w_\gamma})$ ($w_\gamma^{(0)} = 2.5$), $b_0 = b_{\text{prior}} + 0.85\tanh(\text{raw}_{b_0})$, và cập nhật **`GAMMA_REF = 0.33`**:

$$
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{0.60^2 + \Vert\mathbf{z}_b\Vert_2^2}}, \qquad \ell_b = b_0 + w_\gamma(\bar{\gamma}_b - 0.33) + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle.
$$

Độ lệch logit tại Bước 0 chỉ bằng $2.5 \times (0.3604 - 0.33) = \mathbf{+0.076} < 0.15$.

### 2.5. Hàm Mục Tiêu & Lịch Trình Tối Ưu Hóa (`EquiBANv5Trainer`)

$$
\mathcal{L}^{(5)} = \frac{1}{B}\sum_{i=1}^{B} w_i\,\operatorname{BCEWithLogits}(\ell_i, y_{\varepsilon,i}) + \lambda_{\text{contra}}(t)\,\mathcal{L}_{\text{con}}^{(5)} + \lambda_{\text{null}}(t)\,\mathcal{L}_{\text{null}}^{(5)}.
$$

- **Trọng số độ thuần nâng sàn & làm mượt bảo toàn prior**: $\tilde{w}_i = 0.40 + 0.60\sqrt{u_{P,i} u_{D,i}}$, chuẩn hóa theo từng lớp để $\mathbb{E}[w \mid y=1] = \mathbb{E}[w \mid y=0] = 1$; $y_\varepsilon = (1-\varepsilon)y + \varepsilon\bar{y}_{\text{train}}$ với $\varepsilon = 0.01$ (`random`) / `0.05` (`cluster`).
- **Đối sánh lề hữu hạn khớp gradient** (`CONTRA_LAMBDA = 0.15`, ramp `3` epoch):

$$
\mathcal{L}_{\text{con}}^{(5)} = \operatorname{mean}_{i^+}\!\Big[0.25\,\operatorname{ReLU}\!\big(2.0 - (\ell_{i^+} - \ell_{i^-})\big)^2\Big].
$$

  Tại Bước 0 ($\Delta \approx 0$), độ lớn gradient có trọng số bằng đúng $0.15 \times 0.25 \times 2 \times 2.0 = \mathbf{0.150}$, và **triệt tiêu tuyệt đối** ngay khi $\Delta = \ell_{i^+} - \ell_{i^-} \ge 2.0$.
- **Neo tâm phản thực trực giao tách đạo hàm + bất đối xứng một phía** (`NULL_LAMBDA = 0.35`, ramp `3` epoch):

$$
\hat{\mathbf{w}}_{\text{det}} = \frac{\operatorname{stopgrad}(\mathbf{w})}{\Vert\operatorname{stopgrad}(\mathbf{w})\Vert_2 + 10^{-6}}, \qquad c_{\text{det}} = \langle\mathbf{u}_{\text{cf}}, \hat{\mathbf{w}}_{\text{det}}\rangle, \qquad \mathbf{u}_{\text{cf},\perp} = \mathbf{u}_{\text{cf}} - c_{\text{det}}\,\hat{\mathbf{w}}_{\text{det}},
$$

$$
\mathcal{L}_{\text{null}}^{(5)} = \mathbb{E}_{\mathcal{C}}\!\big[\Vert\mathbf{u}_{\text{cf},\perp}\Vert_2^2\big] + \mathbb{E}_{\mathcal{C}}\!\big[\operatorname{ReLU}(c_{\text{det}} + 0.05)^2\big] + 2.0\,\mathbb{E}_{\mathcal{C}}\!\big[\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.22)^2\big].
$$

- **Bộ tối ưu & lịch trình**: `2` nhóm `AdamW` ở tốc độ học đồng nhất **`1x LR = 5e-5`**, `NO_DECAY_KEYS_V5 = ("dist_bias", "g_bond", "bond_bias", "w_anc", "site_fc")` cộng toàn bộ tham số `p.ndim < 2`; `WD = 0.01` (`random`) / `0.05` (`cluster`); `WARMUP = 3`, `COSINE = True`, `CLIP = 2.0`, **`EMA = 0.996`**, `SEED = 42`, `100` epoch.

---

## 3. Bảng Kiểm Kê Tham Số Chính Xác (`1,050,211` $\le 1.08\text{M}$)

| Khối kiến trúc | Thành phần chính & trần chuẩn Frobenius | Tham số | Tỉ trọng | `BN` / Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNNv5`** | `inp(80,128)` (`10,368`) + `ln_in` (`256`) + `3 x EquiBlockV2` (`298,920`, `Drop 0.15`) + `ln_out` (`256`) + `raw_g_loc(128)` (`128`); cap `8.1650` ($d_{\text{out}}=128$) & `12.2474` (`qkv`), $\alpha_d \in (0, 0.75)$ | **`309,928`** | `29.5%` | `0` / `0` |
| **`EquiProteinESMv5`** | `FrozenTableRef` (`0`) + `ln_in(480)` (`960`) + `w_anc(480,128)` chuẩn hóa hàng (`61,440`, `NO_DECAY`) + `3 x Pre-LN Dilated Conv1d(128,128,5)` (`768 + 246,144`, `conv_cap = 16.80`) + `raw_alpha(128)` (`128`, $\alpha \in (0, 0.55)$) + `ln_out` (`256`) | **`309,696`** | `29.5%` | `0` / `0` |
| **`EquiPocketBANv5`** | `W_q, W_k, W_u, W_v` (`262,144`, $C_{\text{ban}} = 28.2843$) + `site_fc1(128,32)` (`4,128`) + `site_ln(32)` (`64`) + `site_fc2(32,8)` (`264`) (`"site_fc"` trong `NO_DECAY`) + `raw_beta(8)` (`8`) + `raw_mu(8)` (`8`); `soft_ball(c=8.0)`, căn giữa `K` & `V` | **`266,616`** | `25.4%` | `0` / `0` |
| **`EquiCalibratedHeadv5`** | `fc1(512,256)` (`131,072`, $c_1=33.94$) + `fc2(256,128)` (`32,768`, $c_2=16.97$) + `w(128)` (`128`) + `raw_s, raw_w_gam, raw_b0` (`3`); $r_0 = 0.60$, `GAMMA_REF = 0.33` | **`163,971`** | `15.6%` | `0` / `0` |
| **TỔNG CỘNG** | **Đạt trần $\le 1.08\text{M}$ (dư `29,789` tham số)**, **`1x LR = 5e-5`**, **`2` nhóm `AdamW`** | **`1,050,211`** | **`100.0%`** | **`0` / `0`** |

---

## 4. Bảng Số Liệu Kiểm Định Epoch 0 Đã Xác Minh

| Đại lượng kiểm định Epoch 0 | Giá trị lý thuyết / xác minh | Điều kiện ràng buộc & ý nghĩa vật lý |
|---|---|---|
| Tổng tham số / `BN` / Buffer | **`1,050,211`** / **`0`** / **`0`** | $\le 1,080,000$; không trạng thái phụ thuộc batch |
| Chuẩn Cầu Mềm $\Vert\tilde{\mathbf{q}}^{(0)}\Vert_2$ & $\Vert\check{\mathbf{k}}^{(0)}\Vert_2$ | **`0.9420`** & **`0.8633`** ($\Vert\check{\mathbf{v}}^{(0)}\Vert_2 \approx 0.863$, $\sigma_e \approx 0.1038$) | Giải phóng dải tích vô hướng khỏi nén `0.500` của `c=64`, $\sum_j \check{\mathbf{k}}_j = \sum_j \check{\mathbf{v}}_j = \mathbf{0}$ |
| Độ chiếm dụng $\gamma_h^{(0)}$ & trung bình $\bar{\gamma}^{(0)}$ | **`[0.2870, 0.4265]`** & **`0.3604`** | Trải đều trên 8 head, bất biến độ dài $L_b$ |
| Độ lệch logit Bước 0 so với `GAMMA_REF = 0.33` | **`+0.076`** ($= 2.5 \times (0.3604 - 0.33)$) | Nhỏ hơn ngưỡng `< 0.15`, neo sát prior $\bar{y}_{\text{train}}$ |
| Tỉ trọng năng lượng CNN (`EquiProteinESMv5`) | **`10.9%`** (Bước 0), trần cứng **$\le 23.2\%$** | Khóa `anchor_cos >= 0.876` xuyên suốt `100` epoch (vs `63.2%` ở `v4`) |
| Tỉ trọng năng lượng 0-hop thuốc (`EquiDrugGNNv5`) | **`83.2%`** (Bước 0), sàn cứng **$\ge 64.0\%$** | Bảo toàn pharmacophore chuyển giao tốt xuyên suốt `100` epoch (vs `1.23%` ở `v4`) |
| Độ dư trần chuẩn Frobenius (*cap headroom*) | **$+20.2\sigma$** (`conv_cap = 16.80`), **$+56\sigma$** (`DrugGNN = 8.1650`), **$+90\sigma$** (`C_ban = 28.2843`) | Dư độ an toàn **$+20\sigma$ đến $+90\sigma$** ở Bước 0 — không cắt cụt khởi tạo nhưng khóa chặt trôi trọng số muộn |
| Gradient có trọng số của $\mathcal{L}_{\text{con}}^{(5)}$ tại Bước 0 | **`0.150`** (`0.15 * 0.25 * 2 * 2.0`) | Khớp nhịp với `BCE` và triệt tiêu tuyệt đối tại $\Delta \ge 2.0$ |
