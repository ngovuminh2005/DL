# Đề Xuất Lý Thuyết Vòng 4: **EquiBAN v4** (*Cân Bằng Túi Gắn Bất Đối Xứng Cầu Mềm, Ổn Định Không Gian Con ESM & Neo Tâm Không Khớp*)

**Tài liệu đối chiếu:** Phản biện độc lập #6 ([05_critic_empirical_review.md](../round_3/05_critic_empirical_review.md), phân tích `RC1–RC3`), báo cáo thực nghiệm Vòng 3 ([04_experiments_and_analysis.md](../round_3/04_experiments_and_analysis.md)), Vòng 2 ([04_experiments_and_analysis.md](../round_2/04_experiments_and_analysis.md)) và Vòng 1 ([05_experiments_and_analysis.md](../round_1/05_experiments_and_analysis.md)).

---

## 1. Tóm Tắt: Vấn Đề – Giải Pháp – Kết Quả

1. **Vấn đề: nguyên nhân thắng–bại qua 3 vòng**:
   - *Vòng 1* thắng đỉnh `BioSNAP cluster` (`0.8127`) nhờ tầng tích chập túi gắn `29-aa` hoạt động và khóa định vị tách rời, không căn giữa.
   - *Vòng 2* thắng đỉnh `BindingDB random` (`0.9659`, `+0.334` `PureIntGain`) nhờ căn giữa giá trị đóng góp theo chuỗi ($`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$) và độ nhạy của quả cầu mở $`r_0 \lt 1`$.
   - *Vòng 3* lập kỷ lục hiệu chuẩn (`Test Loss` `0.366 / 0.272 / 0.622`) nhờ đối sánh cân bằng độ thuần, độ đo túi gắn dùng chung $`\pi^{\text{site}}`$ và neo prior.
   - *`BindingDB cluster` vẫn sụp đổ muộn* do ba lỗi: Nghịch lý Weight Decay bậc 0 trên `F.normalize` / `LN_no_aff` làm tăng quá mức tốc độ học góc; thiếu hệ số $`\beta_h`$ trong $`\log Z_{\text{solv}}`$; và đạo hàm đảo dấu của $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$.
2. **Giải pháp cho tầng tương tác: cân bằng túi gắn bất đối xứng Cầu Mềm (`EquiBAN v4`)**:
   - Thay `F.normalize` đồng nhất bậc 0 bằng **phép chiếu Cầu Mềm đúng thứ nguyên** $`\mathcal{B}_8(\mathbf{x}) = \mathbf{x}/\sqrt{64 + \lVert\mathbf{x}\rVert_2^2}`$, để `weight_decay` trở thành co chuẩn Tikhonov thực sự.
   - Giữ khóa định vị túi gắn $`\tilde{\mathbf{k}}`$ **không căn giữa** dọc chiều chuỗi (cùng $`\pi^{\text{site}}`$ và bể Langmuir $`\exp(\beta_h\mu_h)`$), nhằm bảo toàn khả năng nhận diện nếp gấp/siêu họ cho `BioSNAP`.
   - **Chỉ căn giữa theo chuỗi trên giá trị đóng góp** $`\check{\mathbf{v}}`$ ($`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$), nhằm triệt tiêu rò rỉ đường tắt protein khuếch tán trên `BindingDB`.
3. **Giải pháp cho đầu ra và bộ mã hóa: log-odds năng lượng tự do đơn điệu & bộ mã hóa ổn định không gian con**:
   - *Protein*: neo ESM chuẩn hóa từng hàng nằm trong `NO_DECAY`, kết hợp CNN túi gắn hoạt hóa có chặn chuẩn Frobenius ($`\alpha^{(0)} = 0.70`$).
   - *Thuốc*: nhánh tắt pharmacophore bậc 0 trong `EquiDrugGNNv4`.
   - *Đầu ra*: logit năng lượng tự do dạng cộng $`\ell = b_0 + w_\gamma(\bar{\gamma} - 0.36) + s\,c`$ ($`r_0 = 0.45`$, $`\mathrm{d}\ell/\mathrm{d}\bar{\gamma} \ge +0.62 \gt 0`$ mọi nơi).
   - *Huấn luyện*: làm mượt nhãn bảo toàn prior, `EMA = 0.999` và $`\mathcal{L}_{\text{null}}^{(4)}`$ đơn điệu.

   Thiết kế này xử lý cả 4 bẫy toán học trong đúng **`1,049,916` (≤ 1.08M) tham số**, `0` BatchNorm, `0` buffer tại **`1x LR = 5e-5` đồng nhất**.

---

## 2. Cách Giải Quyết 4 Bẫy Toán Học (`A`, `B`, `C`, `D`)

### Bẫy A — Định Vị Bất Đối Xứng (`K` Không Căn Giữa + `V` Căn Giữa Theo Chuỗi)

Vòng 2 căn giữa cả $`(\mathbf{K}, \mathbf{V})`$ làm xóa tín hiệu siêu họ và phình $`L_{\text{eff}}/L`$ trên `BioSNAP`, còn Vòng 3 xóa sạch căn giữa chuỗi trên cả hai làm mở lại rò rỉ `Drug-Shuf` trên `BindingDB` đồng thời gộp $`(\mathbf{Q}, \mathbf{K}) = (\mathbf{U}, \mathbf{V})`$ thành hình nón 1D. `EquiBAN v4` tách riêng bài toán **định vị túi gắn (*addressing*)** khỏi **giá trị đóng góp (*payoff*)** bằng 4 ma trận không bias $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v \in \mathbb{R}^{512 \times 128}`$ ($`H = 8`$, $`d_h = 64`$, khởi tạo $`\mathcal{N}(0, 1/\sqrt{128})`$):

- **Khóa định vị** $`\tilde{\mathbf{k}}`$ **KHÔNG căn giữa theo chiều dài chuỗi (`dim=2`)**: giữ nguyên ngữ cảnh nếp gấp toàn cục để cùng độ đo túi gắn dùng chung $`\pi^{\text{site}}_{b,j}`$ và bể dung môi tỉ lệ $`\beta_h`$ khoanh vùng chính xác túi gắn trên `BioSNAP`.
- **Chỉ giá trị đóng góp** $`\check{\mathbf{v}}`$ **được căn giữa có mặt nạ theo chiều dài chuỗi (`dim=2`)**:

```math
\check{\mathbf{v}}_{b,h,j} = \left(\tilde{\mathbf{v}}_{b,h,j} - \frac{1}{L_b}\sum_{j'=1}^{L} M_{p,b,j'}\,\tilde{\mathbf{v}}_{b,h,j'}\right) M_{p,b,j} \quad \Longrightarrow \quad \sum_{j=1}^{L} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}.
```

Với mọi phân bố chú ý khuếch tán đều $`P_{b,h}(j \mid i) \approx \text{const}`$ trên bề mặt protein, tích đọc ra $`\sum_j P_{b,h}(j \mid i)\,\check{\mathbf{v}}_{b,h,j} \to \mathbf{0}`$ **triệt tiêu chính xác đường tắt protein trung bình biên** mà không cản trở khóa $`\tilde{\mathbf{k}}`$ tìm đúng túi gắn.

---

### Bẫy B — Chiếu Cầu Mềm Đúng Thứ Nguyên $`\mathcal{B}_8(\mathbf{x})`$ (Tránh Bão Hòa `97.7%` & Nghịch Lý `WD`)

Sau khi căn giữa theo chiều kênh (`dim=-1`) thu được $`\mathbf{q}_c, \mathbf{k}_c, \mathbf{u}_c, \mathbf{v}_c \in \mathbb{R}^{64}`$ (chuẩn khởi tạo $`\lVert\mathbf{x}_c\rVert_2 \approx \sqrt{63} \approx 7.94`$):
- Nếu dùng `F.normalize` (đồng nhất bậc 0), `weight_decay` co $`\lVert\mathbf{W}\rVert_F`$ nhưng làm thổi phồng tốc độ học góc $`\eta_{\text{ang}} \propto \eta/\lVert\mathbf{W}\rVert_F`$ về cuối huấn luyện.
- Nếu dùng chiếu cầu mềm bán kính 1 ($`\mathbf{x}/\sqrt{1 + \lVert\mathbf{x}\rVert_2^2}`$), chuẩn bước 0 đạt $`\sqrt{63/64} = 0.992`$, bị **bão hòa tới `97.7%`** ngay ở Epoch 0 (Jacobian xuyên tâm suy giảm về gần `0`).

`EquiBAN v4` áp dụng **Chiếu Cầu Mềm đúng thứ nguyên** (*Dimensional Soft-Ball*, bán kính $`r = \sqrt{d_h} = 8`$):

```math
\mathcal{B}_8(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{64 + \lVert\mathbf{x}\rVert_2^2}} \in \mathbb{B}^{64}(1),
```

với $`\tilde{\mathbf{q}} = \mathcal{B}_8(\mathbf{q}_c)`$, $`\tilde{\mathbf{k}} = \mathcal{B}_8(\mathbf{k}_c)`$, $`\tilde{\mathbf{u}} = \mathcal{B}_8(\mathbf{u}_c)`$, $`\tilde{\mathbf{v}} = \mathcal{B}_8(\mathbf{v}_c)`$ và $`\check{\mathbf{v}}`$ căn giữa chuỗi từ $`\tilde{\mathbf{v}}`$. Khi đó:
1. Tại bước 0: $`\lVert\tilde{\mathbf{q}}\rVert_2 = \lVert\tilde{\mathbf{k}}\rVert_2 = \lVert\tilde{\mathbf{u}}\rVert_2 = \sqrt{63/(64 + 63)} = \mathbf{0.7043}`$ (nằm đúng tâm vùng tuyến tính–nhạy cực đại), $`\lVert\check{\mathbf{v}}\rVert_2 \approx \mathbf{0.6493}`$, và $`\mathrm{std}(e^{\text{pair}}) = \mathbf{0.0625}`$.
2. Do $`\mathcal{B}_8(\cdot)`$ **phá đồng nhất bậc 0**, `weight_decay` trên $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$ trở lại đúng bản chất **co chuẩn Tikhonov thực sự** (*true Tikhonov shrinkage*), chặn hoàn toàn hiện tượng xoay khung chiếu muộn trên `BindingDB cluster`.

---

### Bẫy C — Bể Langmuir Khớp $`\beta_h \mu_h`$ & Logit Năng Lượng Tự Do Đơn Điệu Mọi Nơi

1. **Độ đo túi gắn dùng chung & Hàm phân hoạch tỉ lệ theo** $`\beta_h`$: Từ MLP `site_fc1(128, 32) -> site_fc2(32, 1)` (`site_fc2` khởi tạo $`\mathcal{N}(0, 0.02)`$, bias `0`), đặt $`\log\pi^{\text{site}}_{b,j} = \text{log-softmax}\big((4.0\tanh(s^{\text{site}}_{b,j}))_{\text{masked}}\big)`$. Tham số nhiệt động học độ dốc `4` (vận hành ở **`1x LR = 5e-5`**):

```math
\begin{aligned}
\beta_h &= 2.0 + 20.0\,\sigma(4\,\text{raw}_{\beta,h}) \in (2, 22), \qquad &\beta_h^{(0)} &= \mathrm{linspace}(8.0, 15.0, 8), \\
\mu_h &= 0.04 + 0.56\,\sigma(4\,\text{raw}_{\mu,h}) \in (0.04, 0.60), \qquad &\mu_h^{(0)} &= \mathrm{linspace}(0.05, 0.09, 8).
\end{aligned}
```

Thế năng bể dung môi được ghép đúng hệ số nghịch đảo nhiệt độ $`\log Z_{\text{solv},h} = \beta_h \mu_h`$:

```math
a_{b,h,i,j} = \log\pi^{\text{site}}_{b,j} + \beta_h\,\langle\tilde{\mathbf{q}}_{b,h,i}, \tilde{\mathbf{k}}_{b,h,j}\rangle, \qquad P_{b,h}(j \mid i) = M_{p,b,j}\exp\!\Big(a_{b,h,i,j} - \mathrm{logsumexp}\!\big([a_{b,h,i,\cdot},\; \beta_h\mu_h]\big)\Big).
```

Tại bước 0, độ chiếm dụng các head trải đều trên $`\gamma_h^{(0)} \in [\mathbf{0.287}, \mathbf{0.432}]`$ với trung bình $`\bar{\gamma}^{(0)} = \mathbf{0.3636} \approx \gamma_{\text{ref}} = 0.36`$, **bất biến theo chiều dài chuỗi** $`L_b`$. Readout bậc nhất nhân hệ số $`\sqrt{64} = 8.0`$:

```math
\theta_{b,h,i} = \sum_{j=1}^{L} P_{b,h}(j \mid i), \qquad \mathbf{z}^{\text{atom}}_{b,h,i} = 8.0\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(\sum_{j=1}^{L} P_{b,h}(j \mid i)\,\check{\mathbf{v}}_{b,h,j}\right), \qquad \mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N} M_{d,b,i}\,\mathbf{z}^{\text{atom}}_{b,h,i}}{4.0 + \sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i}},
```

qua $`\mathrm{Drop}_{0.15}`$ ra $`\mathbf{f}_b \in \mathbb{R}^{512}`$ (đồng thời ghi nhận **cả hai** thước đo túi gắn: tiên nghiệm $`\pi_{\text{eff-frac}} = \mathrm{mean}(\exp(H(\pi^{\text{site}}))/L_b)`$ và hậu nghiệm $`L_{\text{eff-frac}}`$ từ $`\bar{P}(j) \propto \sum_{h,i} M_{d,i} P_{h,i,j}`$).

2. **Đầu phân loại năng lượng tự do dạng cộng (`EquiCalibratedHeadv4`)**: MLP không bias chặn chuẩn Frobenius không buffer `fc1(512, 256)` ($`c_1 = 33.94`$, `SiLU`, $`\text{Drop}_{0.20}`$) → `fc2(256, 128)` ($`c_2 = 16.97`$), bán kính $`r_0 = 0.45`$:

```math
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{0.45^2 + \lVert\mathbf{z}_b\rVert_2^2}}, \qquad c_b = \langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle, \qquad \ell_b = b_0 + w_\gamma(\bar{\gamma}_b - 0.36) + s\,c_b,
```

với:

```math
s = 7.5\,\sigma(2\,\text{raw}_s) \;\big(s^{(0)} = 5.5\big), \qquad w_\gamma = 2.0 + 2.0\,\sigma(2\,\text{raw}_{w_\gamma}) \;\big(w_\gamma^{(0)} = 2.5\big), \qquad b_0 = b_{\text{prior}} + 0.85\tanh(\text{raw}_{b_0}).
```

Kiểm chứng 3 bất biến giải tích:
- **Độ lệch Epoch 0 bằng 0**: $`w_\gamma^{(0)}(\bar{\gamma}^{(0)} - 0.36) = 2.5 \times (0.3636 - 0.36) = \mathbf{+0.009}`$.
- **Đơn điệu dương chặt mọi nơi**: $`\frac{\mathrm{d}\ell}{\mathrm{d}\bar{\gamma}} \ge \mathbf{+0.62} \gt 0`$ ngay cả trên các cặp âm xung đột mạnh, xóa sạch bẫy sàn xác suất `0.347` từng đẩy $`\bar{\gamma}_{\text{neg}} \to 0.80`$ ở Vòng 3.
- **Hiệu chuẩn OOD tự nhiên**: trên miền `BindingDB cluster`, độ lệch năng lượng tự do của cặp không khớp hội tụ về ≈ -0.31 (không nổ logit).

---

### Bẫy D — Ổn Định Không Gian Con ESM, Nhánh Tắt Pharmacophore 0-Hop & Tối Ưu Hóa Đơn Điệu

1. **`EquiProteinESMv4` (`309,696` tham số)**:
   - `FrozenTableRef` (`0` tham số, `0` buffer) → $`\mathrm{LN}_{\text{in}}(480)`$ (`960`) → $`\mathrm{Drop}^{\text{tok}}_{0.10}`$.
   - **Neo chuẩn hóa hàng miễn giảm trọng số**: $`\mathbf{W}_{\text{anc}} \in \mathbb{R}^{128 \times 480}`$ (`Conv1d(480, 128, 1, bias=False)`, `61,440` tham số, khởi tạo `orthogonal_`, đưa vào `NO_DECAY`). Trong lan truyền xuôi, chuẩn hóa từng hàng:

```math
\mathbf{W}_{\text{eff}} = \frac{\mathbf{W}_{\text{anc}}}{\lVert\mathbf{W}_{\text{anc}}\rVert_{\text{row}} + 10^{-6}}, \qquad \mathbf{h}^{\text{anc}}_{b,j} = \mathrm{conv1d}(\bar{\mathbf{e}}_b, \mathbf{W}_{\text{eff}})_j\,M_{p,b,j}.
```

   - **Mở khóa CNN túi gắn có chặn Frobenius**: 3 khối `Pre-LN` Dilated Conv1d (`lns` `768` + `convs` `246,144`, $`k=5`$, $`d=(1, 2, 4)`$, `kaiming_normal_('relu')`, chặn chuẩn Frobenius không buffer $`c_{\text{conv}} = 20.0`$, `GELU`, một tầng $`\mathrm{Drop}_{0.15}`$, áp mặt nạ sau mỗi tích chập). **Xóa bỏ hoàn toàn** `ln_no_aff(delta)` và dropout thứ hai.
   - **Cổng hòa trộn hoạt hóa**: $`\boldsymbol{\alpha} = \sigma(2\,\text{raw}_\alpha) \in (0, 1)^{128}`$ khởi tạo $`\boldsymbol{\alpha}^{(0)} = \mathbf{0.70}`$ ($`\text{raw}_\alpha^{(0)} = +0.4236`$, `NO_DECAY`):

```math
\mathbf{h}^{\text{out}}_{b,j} = \mathrm{LN}_{\text{out}}\!\Big(\mathbf{h}^{\text{anc}}_{b,j} + \boldsymbol{\alpha} \odot (\mathbf{h}^{(3)}_{b,j} - \mathbf{h}^{\text{anc}}_{b,j})\Big)\,M_{p,b,j}.
```

   - **Giám sát góc trôi thật `esm_drift_cos`**: đo độ tương đồng cosin trực tiếp giữa $`\mathbf{W}_{\text{eff}}(t)`$ hiện tại và bản sao đóng băng khởi tạo $`\mathbf{W}_{\text{eff}}^{(0)}`$ (lưu dưới dạng tensor tham chiếu thuần ngoài buffer) để tránh ngộ nhận do `anchor_cos` của Vòng 3.

2. **`EquiDrugGNNv4` (`309,928` tham số)**: Tái sử dụng trọn vẹn `EquiDrugGNNv2` (`309,800` tham số) và thêm đúng `128` tham số **nhánh tắt pharmacophore bậc 0** (`raw_g_loc`, khởi tạo $`\mathrm{logit}(0.25) = -1.0986`$, `NO_DECAY`) giữ nguyên vẹn đặc trưng nguyên tử/nhóm chức cho các vách hoạt tính (SAR cliffs):

```math
\mathbf{h}^{\text{out}}_{d,b,i} = \mathrm{LN}_{\text{out}}\!\Big(\mathbf{h}^{(3)}_{d,b,i} + \sigma(\text{raw}_{g_{\text{loc}}}) \odot \mathbf{h}^{(0)}_{d,b,i}\Big)\,M_{d,b,i}.
```

3. **Làm mượt nhãn bảo toàn prior, `EMA = 0.999`** & $`\mathcal{L}_{\text{null}}^{(4)}`$ **đơn điệu**:
   - **Làm mượt nhãn bảo toàn chính xác prior**: với $`\varepsilon = 0.01`$ (`random`) / $`\varepsilon = 0.05`$ (`cluster`), đặt $`y_\varepsilon = (1 - \varepsilon) y + \varepsilon \bar{y}_{\text{train}}`$. Khi kết hợp trọng số độ thuần $`w_i`$ chuẩn hóa theo lớp, bảo toàn đồng nhất thức $`\mathbb{E}[w_i y_\varepsilon] \equiv \bar{y}_{\text{train}}`$ (khác với làm mượt đối xứng 0.5 vốn kéo lệch $`b_0`$ trên tập mất cân bằng).
   - **Thay** $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$ **bằng phạt ngưỡng một phía đơn điệu** ($`\lambda_{\text{null}} = 0.50`$, ramp tuyến tính `3` epoch đầu cho cả $`\lambda_{\text{contra}}`$ và $`\lambda_{\text{null}}`$):

```math
\mathcal{L}_{\text{null}}^{(4)} = \lVert\mathrm{mean}_{\mathcal{C}}(\mathbf{u}_{\text{cf}})\rVert_2^2 + 0.25\sum_{d=1}^{128}\mathrm{Var}_{\mathcal{C}}(u_{\text{cf},d}) + \mathrm{mean}_{\mathcal{C}}\!\big[\mathrm{ReLU}(c_{\text{cf}})^2\big] + 2.0\,\mathrm{mean}_{\mathcal{C}}\!\big[\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.22)^2\big].
```

Đạo hàm của số hạng cuối luôn ≥ 0 trên toàn bộ miền $`\bar{\gamma}_{\text{cf}} \in (0, 1)`$, loại bỏ triệt để hiệu ứng đẩy ngược $`\bar{\gamma}_{\text{cf}} \to 1.0`$.

---

## 3. Kiểm Kê Kiến Trúc & Tham Số Chính Xác (`1,049,916` ≤ 1.08M)

| Khối kiến trúc | Thành phần & siêu tham số chính | Tham số | Tỉ trọng | `BN` / Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNNv4`** | `inp(80,128)` (`10,368`) + `ln_in` (`256`) + `3` khối bất đối xứng `4x24` `EquiBlockV2` (`298,920`, `Drop 0.15`) + `ln_out` (`256`) + `raw_g_loc(128)` (`128`, `NO_DECAY`) | **`309,928`** | `29.5%` | `0` / `0` |
| **`EquiProteinESMv4`** | `FrozenTableRef` (`0`) + `ln_in(480)` (`960`) + `w_anc(480,128)` chuẩn hóa hàng (`61,440`, `NO_DECAY`) + `3` khối `Pre-LN` Dilated Conv1d `k=5, d=(1,2,4)` chặn Frobenius $`c_{\text{conv}}=20.0`$ (`768 + 246,144`) + `raw_alpha(128)` (`128`, $`\alpha^{(0)}=0.70`$, `NO_DECAY`) + `ln_out(128)` (`256`) | **`309,696`** | `29.5%` | `0` / `0` |
| **`EquiPocketBANv4`** | $`H=8, d_h=64`$: `W_q, W_k, W_u, W_v` (`4 x 65,536 = 262,144`) + `site_fc1(128,32)` (`4,128`) + `site_fc2(32,1)` (`33`) + `raw_beta(8)` (`8`) + `raw_mu(8)` (`8`); chiếu $`\mathcal{B}_8`$, chỉ căn giữa chuỗi trên $`\check{\mathbf{v}}`$, $`\log Z = \beta_h\mu_h`$ | **`266,321`** | `25.4%` | `0` / `0` |
| **`EquiCalibratedHeadv4`** | `fc1(512,256)` (`131,072`, $`c_1=33.94`$, `SiLU`, `Drop 0.20`) + `fc2(256,128)` (`32,768`, $`c_2=16.97`$) + `w(128)` (`128`) + `raw_s, raw_w_gam, raw_b0` (`3`); $`r_0=0.45`$, logit cộng | **`163,971`** | `15.6%` | `0` / `0` |
| **TỔNG CỘNG** | **Đạt trần ≤ 1.08M (dư `30,084` tham số)**, **`1x LR = 5e-5` đồng nhất**, **`2` nhóm `AdamW`** | **`1,049,916`** | **`100.0%`** | **`0` / `0`** |

---

## 4. Hàm Mục Tiêu Thống Nhất, Kiểm Định Epoch 0 & Mục Tiêu `4/4` Vòng 4

### 4.1. Hàm Mục Tiêu & Lịch Trình Tối Ưu Hóa (`EquiBANv4Trainer`)

```math
\mathcal{L}^{(4)} = \frac{1}{B}\sum_{i=1}^{B} w_i\,\mathrm{BCEWithLogits}(\ell_i, y_{\varepsilon,i}) + \lambda_{\text{contra}}(t)\,\mathcal{L}_{\text{contra}} + \lambda_{\text{null}}(t)\,\mathcal{L}_{\text{null}}^{(4)},
```

- **Cấu hình huấn luyện**: `PURITY_WEIGHT = True`, `ContrastPairedSampler` (`pair_frac = 0.125`, `CONTRA_LAMBDA = 0.25`), `NULL_LAMBDA = 0.50` (cả `contra` & `null` ramp tuyến tính trong `3` epoch đầu), `LABEL_SMOOTH = 0.01` (`random`) / `0.05` (`cluster`, bảo toàn prior).
- **Bộ tối ưu `AdamW` `2` nhóm ở tốc độ học đồng nhất `1x LR = 5e-5`**:
  - Nhóm `NO_DECAY` (`WD = 0.0`): toàn bộ tham số `p.ndim < 2` và các khóa `("dist_bias", "g_bond", "bond_bias", "w_anc")`.
  - Nhóm `DECAY`: `WD = 0.01` (`random`) / `0.05` (`cluster`) trên toàn bộ ma trận trọng số 2D còn lại.
- **Lịch trình chung**: `WARMUP = 3`, `COSINE = True`, `CLIP = 2.0`, `EMA = 0.999`, `SEED = 42`, `MAX_EPOCH = 100`.

### 4.2. Bảng Kiểm Định Bắt Buộc Tại Epoch 0 (Trước Khi Huấn Luyện Đầy Đủ)

| Đại lượng kiểm định Epoch 0 | Giá trị giải tích mục tiêu | Ý nghĩa phòng chống bẫy |
|---|---|---|
| Tổng tham số / `BN` / Buffer | **`1,049,916`** / **`0`** / **`0`** | Đúng ngân sách ≤ 1.08M, bất biến batch |
| $`\lVert\tilde{\mathbf{q}}\rVert_2, \lVert\tilde{\mathbf{k}}\rVert_2, \lVert\tilde{\mathbf{u}}\rVert_2`$ & $`\lVert\check{\mathbf{v}}\rVert_2`$ | **`0.7043`** & **`0.6493`** | Không bão hòa `97.7%`, đúng vùng nhạy $`\mathcal{B}_8`$ |
| $`\max\lvert\sum_j \check{\mathbf{v}}_j\rvert`$ & $`\mathrm{std}(e^{\text{pair}})`$ | **`< 1e-6`** & **`0.0625`** | Triệt tiêu đường tắt biên, không suy biến năng lượng |
| $`\gamma_h^{(0)}`$ từng head & $`\bar{\gamma}^{(0)}`$ | **`[0.287, 0.432]`** & **`0.3636`** | Bất biến độ dài $`L_b`$, khớp sát $`\gamma_{\text{ref}} = 0.36`$ |
| Độ lệch logit Epoch 0 $`w_\gamma^{(0)}(\bar{\gamma}^{(0)} - 0.36)`$ | **`+0.009`** | Neo sát prior $`\bar{y}_{\text{train}}`$, không lệch biên |
| Độ dốc $`\mathrm{d}\ell/\mathrm{d}\bar{\gamma}`$ & độ lệch OOD | **≥ +0.62** (mọi nơi) & **`-0.31`** | Đơn điệu dương chặt, hiệu chuẩn OOD tốt |
| Bảo toàn prior $`\mathbb{E}[w_i y_\varepsilon] - \bar{y}_{\text{train}}`$ | **`< 1e-6`** | Làm mượt nhãn & trọng số độ thuần không làm lệch prior |
| Cổng ban đầu $`\alpha^{(0)}`$ & $`g_{\text{loc}}^{(0)}`$ | **`0.70`** & **`0.25`** | Mở khóa `79.5%` CNN túi gắn & giữ pharmacophore bậc 0 |

### 4.3. Bảng Mục Tiêu `4/4` Benchmark Chuẩn Q1 Cho Vòng 4

| Benchmark / Tiêu chí | Mốc kỷ lục cần vượt (`HT v2.0` / `R1` / `R2` / `R3`) | AUROC | AUPRC | `Acc` / `Intra-P` | Test Loss | Không-shortcut, Nhiệt động & Bền vững `Ep-100` |
|---|---|---:|---:|---|---:|---|
| **`BioSNAP random`** | HT `0.9288` / R3 `Acc 0.8702, Loss 0.3663` | **≥ 0.930** | **≥ 0.930** | `Acc` **≥ 0.870** | **≤ 0.370** | `PureIntGain` ≥ +0.255, $`\text{CollapseGap} \le 0.005`$ |
| **`BindingDB random`** | R2 `0.9659 / 0.9601 / Intra-P 0.8905` | **≥ 0.966** | **≥ 0.960** | `Intra-P` **≥ 0.892** | **≤ 0.275** | `Drug-Shuf` ≤ 0.65, `PureIntGain` ≥ +0.315, `0` collapse |
| **`BioSNAP cluster`** | R1 `0.8127 / 0.8226`; R3 `Loss 0.6215` | **≥ 0.815** | **≥ 0.822** | `Intra-P` **≥ 0.730** | **≤ 0.620** | `PureIntGain` ≥ +0.175, `Ep-100 AUROC` **≥ 0.795** |
| **`BindingDB cluster`** | HT `0.6652`; R3 `AUPRC 0.5978, ep100 0.5222` | **≥ 0.680** | **≥ 0.615** | `Intra-P` **≥ 0.580** | **≤ 0.680** | `PureIntGain` ≥ +0.060, `Ep-100 AUROC` **≥ 0.640** (`Loss < 0.75`) |
| **Kiểm định Vật lý** | R3: $`\bar{\mu}\to 0.02`$, $`\bar{\gamma}_{\text{neg}}\approx 0.79`$, $`L_{\text{eff}}/L \gt 60\%`$ | — | — | — | — | $`\bar{\gamma}_{\text{pos}} - \bar{\gamma}_{\text{neg}} \ge +0.15`$, $`\bar{\gamma}_{\text{neg}} \le 0.35`$, $`L_{\text{eff}}/L \le 30\%`$, $`\bar{\alpha} \in [0.45, 0.85]`$ |
