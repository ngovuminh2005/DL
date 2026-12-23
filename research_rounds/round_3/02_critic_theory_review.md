# Phản Biện Độc Lập #5 — Tiền Kiểm Lý Thuyết & Tối Ưu Hóa Vòng 3: **EquiBAN v3**

**Tài liệu được phản biện:** [01_theorist_proposal.md](01_theorist_proposal.md)

## Kết Luận: **CHẤP THUẬN CÓ ĐIỀU KIỆN (`CONDITIONAL GO`) — YÊU CẦU 6 ĐIỂM SỬA TOÁN HỌC & CÀI ĐẶT (`919,228` THAM SỐ ≤ 1.08M, `0` `BatchNorm`, `0` BUFFER)**

Về khung ý tưởng, `EquiBAN v3` hợp nhất đúng hướng các bài học Vòng 1–2 (`R3-1`–`R3-5`) trong ngân sách rất gọn. Tuy nhiên, **tiền kiểm toán học và động lực học tối ưu trước khi viết mã cho thấy bản đề xuất hiện tại chắc chắn sẽ huấn luyện thất bại**. Các vấn đề gồm:

- **3 lỗi giải tích nghiêm trọng**: đảo dấu gradient độ chiếm dụng trên mẫu âm; khóa dấu $`\mathbf{a}_h`$ kèm tràn sàn MGF ở $`\mu_{\max}=2.5`$; và sụp đổ nhánh neo ESM-2 thành hằng số do `b_anc`.
- **3 bẫy cài đặt/biên**: đại số log-space và đồng bộ `log_pi`; phân bố cặp của `ContrastPairedSampler`; chuẩn hóa trọng số BCE/contrastive.

Thực hiện đủ **6 điểm sửa** dưới đây sẽ xử lý các lỗ hổng động lực học này, đồng thời cắt thêm `128` tham số dư (`919,356 -> 919,228`).

---

## 1. Phân Tích 3 Lỗi Giải Tích Nghiêm Trọng Đã Phát Hiện

### 1.1. Lỗi Nghiêm Trọng A (`OccupancyGatedUnitBallHead`): Đảo Dấu Gradient Mẫu Âm, Trần Logit `-1.42` & Kẽ Hở Suy Giảm `44x` Ở $`\mathcal{L}_{\text{null}}`$

Trong đặc tả gốc, phép đặt cổng đối xứng $`\tilde{\mathbf{z}}_b = \bar{\gamma}_b \mathbf{u}_b`$ (với $`\mathbf{u}_b = \mathbf{z}_b / \sqrt{1 + \lVert\mathbf{z}_b\rVert_2^2}`$ và $`c_b = \langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle \in (-1, 1)`$) cho đạo hàm theo độ chiếm dụng:

```math
\frac{\partial \ell_b}{\partial \bar{\gamma}_b} = w_\gamma + s\,c_b.
```

Từ đó phát sinh 3 vấn đề nghiêm trọng:

1. **Đảo dấu gradient độ chiếm dụng trên hầu hết mẫu âm**: Với $`w_\gamma = 1.0, s = 6.0`$, hễ $`c_b \lt -0.17`$ thì $`\partial\ell_b/\partial\bar{\gamma}_b \lt 0`$ — gradient BCE **đẩy ngược** $`\gamma_{\text{neg}}`$ **tăng lên `0.6–0.8`** nhằm khuếch đại logit âm thay vì đẩy mẫu âm về bể dung môi.
2. **Trần cứng `-1.42` cho mẫu âm bị dung môi loại bỏ**: Khi $`\bar{\gamma}_b \to 0`$, phần tương tác $`s\bar{\gamma}_b c_b \to 0`$ khiến logit bị kẹt tại trần $`\ell \approx -1.42`$ (tương ứng sàn $`\text{BCE} \approx 0.217\text{ nats}`$), không thể tự tin bác bỏ cặp không gắn.
3. **Suy giảm `4x–44x` trên** $`\mathcal{L}_{\text{null}}`$: Áp phạt không khớp lên tensor đã qua cổng $`\tilde{\mathbf{z}}_{\text{cf}} = \bar{\gamma}_{\text{cf}}\mathbf{u}_{\text{cf}}`$ làm hàm phạt bị nhân hệ số suy giảm $`\bar{\gamma}_{\text{cf}}^2`$ (`4x–44x`), tạo kẽ hở để nhánh biểu diễn $`\mathbf{u}_{\text{cf}}`$ giấu shortcut sau giá trị $`\bar{\gamma}_{\text{cf}}`$ nhỏ.

**Cách sửa (`Sửa #1` & `Sửa #2`, `+0` tham số):**

- **Giữ** $`\mathbf{u}_b`$ **không qua cổng và thay bằng cổng gắn dương bất đối xứng trơn** $`C^\infty`$ ($`\varepsilon = 0.05`$):

```math
\begin{aligned}
\mathbf{u}_b &= \frac{\mathbf{z}_b}{\sqrt{1 + \lVert\mathbf{z}_b\rVert_2^2}}, \qquad c_b = \langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle, \\
g_\varepsilon(\bar{\gamma}_b, c_b) &= \frac{1 + \bar{\gamma}_b}{2}\,c_b - \frac{1 - \bar{\gamma}_b}{2}\left(\sqrt{c_b^2 + 0.05^2} - 0.05\right), \\
\ell_b &= b_0 + w_\gamma(\bar{\gamma}_b - 0.48) + s\,g_\varepsilon(\bar{\gamma}_b, c_b), \qquad w_\gamma = 0.5 + 2.0\,\sigma(\text{raw}_{w_\gamma}) \in (0.5, 2.5),\;\; w_\gamma^{(0)} = 1.5.
\end{aligned}
```

Cơ chế này đảm bảo:
  - $`\partial\ell_b/\partial\bar{\gamma}_b \ge +0.305 \gt 0`$ với **mọi** $`c_b \in [-1, 1]`$ (triệt tiêu hoàn toàn đảo dấu gradient độ chiếm dụng);
  - Phá trần `-1.42`: đạt $`\ell_{\text{neg}} = -4.91`$ tại $`\gamma_{\text{neg}} = 0.15`$ và $`\ell_{\text{pos}} = +4.19`$ tại $`\gamma_{\text{pos}} = 0.70`$;
  - Độ dốc hữu hiệu tại gốc ở Epoch 0 là **`4.44` ≤ 6.0** (thỏa `R3-3`).
- **Áp** $`\mathcal{L}_{\text{null}}^{(3)}`$ **trực tiếp lên** $`\mathbf{u}_{\text{cf}}`$ **không qua cổng** kèm trọng số phương sai độ chiếm dụng tăng gấp đôi ($`+2.0\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}_{\text{cf}})`$):

```math
\mathcal{L}_{\text{null}}^{(3)} = \mathrm{Var}_{\mathcal{C}}(\mathbf{u}_{\text{cf}}) + 0.25\,\lVert\mathrm{mean}_{\mathcal{C}}(\mathbf{u}_{\text{cf}})\rVert_2^2 + \mathrm{mean}_{\mathcal{C}}\!\big[\max(0, \langle\hat{\mathbf{w}}, \mathbf{u}_{\text{cf}}\rangle)^2\big] + 2.0\,\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}_{\text{cf}}),
```

khép hoàn toàn kẽ hở suy giảm $`\bar{\gamma}_{\text{cf}}^2`$.

---

### 1.2. Lỗi Nghiêm Trọng B (`TiedPocketBANv3`): Khóa Dấu $`\mathbf{a}_h = +\mathbf{1}_{64}`$, Tràn Sàn MGF Ở $`\mu_{\max} = 2.5`$ & Ngưỡng $`\tau_{\text{site}} = 2.5`$

Kiểm toán phổ năng lượng song tuyến và hành vi tiệm cận của phân bố cân bằng trên `TiedPocketBANv3` phát hiện 3 lỗi liên hoàn:

1. **Khóa dấu** $`\mathbf{a}_h^{(0)} = +\mathbf{1}_{64}`$ **dưới `1x LR = 5e-5` (`Sửa #3a`)**: Với lịch AdamW cosine đồng nhất `1x LR = 5e-5` trong `100` epoch, tổng ngân sách dịch chuyển cực đại chỉ $`\sum_t \eta_t \approx 0.75 \lt 1.0`$. Do đó mọi tọa độ $`a_{h,c}`$ **không thể đổi dấu trong suốt 100 epoch**, bị kẹt vĩnh viễn ở $`a_{h,c} \ge +0.25`$ với độ lệch DC dương (loại bỏ kênh đẩy kỵ nước/tĩnh điện trái dấu).
   - **Cách sửa (`#3a`)**: Khởi tạo `a_bilin` theo dấu bất định đối xứng $`(+\mathbf{1}_{32}, -\mathbf{1}_{32})`$ trên mỗi head — giữ đúng chuẩn đơn vị, cho $`\mathrm{Var}(e^{\text{pair}}) = 1/64.02`$ và triệt tiêu hoàn toàn độ lệch đồng pha (*zero common-mode bias*).
2. **Tràn sàn MGF ở** $`\mu_{\max} = 2.5`$ **khi** $`\beta \ge 18`$ (**`Sửa #3b`**): Đối với cặp ngẫu nhiên không gắn, hàm sinh mô-men Gauss (*MGF floor*) cho $`\mathbb{E}[\exp(\beta e)] \approx \exp(\beta^2/126) \in [13.1, 23.9]`$ tại $`\beta \in [18, 20]`$ (tương ứng $`\ln \in [2.57, 3.17] \gt 2.5 = \mu_{\max}`$). Trần $`\mu_{\max} = 2.5`$ bị tràn trực tiếp, khóa chặt các cặp ngẫu nhiên vào $`\bar{\gamma} \ge 0.52\text{--}0.66`$.
   - **Cách sửa (`#3b`)**: Mở rộng biên thế hóa học dung môi lên (-0.5, 5.0):

```math
\mu_h = -0.5 + 5.5\,\sigma(2\,\text{raw}_{\mu,h}) \in (-0.5, 5.0), \qquad \mu_h^{(0)} = \mathrm{linspace}(0.30, 0.90, 8).
```

3. **Túi gắn chưa đủ sắc nét tại** $`\tau_{\text{site}} = 2.5`$ (**`Sửa #3c`**): Ở chế độ cổng chưa bão hòa ($`\lvert s^{\text{site}}\rvert = 0.75`$), $`\tau_{\text{site}} = 2.5`$ chỉ nén được $`L_{\text{eff}}/L = 33.0\% \gt 25\%`$ (vượt ngưỡng `R3-2`).
   - **Cách sửa (`#3c`)**: Nâng **`tau_site = 3.0`**, đưa $`L_{\text{eff}}/L`$ xuống **`23.8%` ≤ 25%**.

---

### 1.3. Lỗi Nghiêm Trọng C (`EquiProteinESMv3`): Sụp Đổ Neo ESM-2 Thành Vectơ Hằng Do `b_anc` Trong `LN_no_aff`

Trong phép chiếu neo $`\mathrm{LN}_{\text{no-aff}}(\mathbf{W}_{\text{anc}}\bar{\mathbf{e}} + \mathbf{b}_{\text{anc}})`$, $`\mathbf{b}_{\text{anc}}`$ không chịu phạt `Weight Decay` (`WD = 0`) trong khi $`\mathbf{W}_{\text{anc}}`$ chịu `WD = 0.05` (trên miền `cluster`). Vì $`\mathrm{LN}_{\text{no-aff}}`$ bất biến tỉ lệ, quá trình tối ưu dễ dàng co $`\mathbf{W}_{\text{anc}}`$ và đẩy $`\lVert\mathbf{b}_{\text{anc}}\rVert \gg \lVert\mathbf{W}_{\text{anc}}\bar{\mathbf{e}}\rVert`$, khiến **toàn bộ nhánh neo ESM-2 sụp đổ thành một vectơ hằng bất biến theo residue** và bị `lns[0] + LN_out` bỏ qua hoàn toàn — phá hỏng đảm bảo hình học `85.7%` của `R3-1`.

**Cách sửa (`Sửa #5`, `-128` tham số):**
- Đặt **`bias=False`** cho $`\mathbf{W}_{\text{anc}}`$ (`Conv1d(480, 128, 1, bias=False)`) và khởi tạo trực giao **`nn.init.orthogonal_`** để bảo toàn hình học ESM-2 nguyên vẹn từ bước 0, giảm `128` tham số (`309,824 -> 309,696`), chốt tổng mạng đúng **`919,228` tham số**.

---

## 2. Các Bẫy Cài Đặt & Biên Đã Được Bịt Kín (`Sửa #4` & `Sửa #6`)

1. **Đại số không gian log & hoán vị đồng bộ `log_pi` (`TiedPocketBANv3`, `Sửa #4`)**:
   - Căn giữa $`\mathbf{u}, \mathbf{v}`$ theo từng head dọc `dim=-1` trước khi chuẩn hóa đơn vị.
   - Tính ưu tiên túi gắn trong không gian log với mặt nạ trước `log_softmax`:
     `log_pi = log_softmax((3.0 * tanh(s_site)).masked_fill(~pmask, -inf), dim=-1)`.
   - Che mặt nạ **SAU phép cộng** cho trọng số không gian log:
     `a = (log_pi[:, None, None, :] + beta * e_pair).masked_fill(~pmask[:, None, None, :], -inf)`
     để chặn hoàn toàn lỗi tràn `NaN` hoặc rò rỉ padding hữu hạn.
   - Hàm `project()` bắt buộc trả về đủ bốn thành phần `(q_hat, u_hat, v_hat, log_pi)`, và cả `_null_loss` lẫn `_probe` phải **hoán vị đồng bộ `(v_hat[pi], log_pi[pi], pmask[pi])`** (tránh ghép đặc trưng protein `pi` với túi gắn `log_pi` của protein cũ).

2. **`ContrastPairedSampler`**, $`\mathcal{L}_{\text{contra}}`$ & **chuẩn hóa trọng số `BCE` (`Sửa #6`)**:
   - **Phân bổ đều cặp đối sánh trên toàn bộ** $`K = \lfloor N/B\rfloor`$ **batch**: Chia đều toàn bộ $`M_{\text{avail}}`$ cặp rời nhau trái nhãn cho mọi batch trong epoch, loại bỏ tình trạng đuôi epoch cạn cặp (`pair-starved tail`).
   - **Không tái chuẩn hóa theo tổng batch cho `BCE`**: Dùng trực tiếp `(w_b * bce_b).mean()` với trọng số $`w_i`$ đã chuẩn hóa toàn tập huấn luyện (tránh chia `w_b.sum()` cục bộ làm méo prior lớp).
   - **Phát hiện toàn phần & chuẩn hóa theo neo dương** $`i^+`$: Quét mọi cặp cùng thực thể trái nhãn trong batch bằng broadcast tensor GPU trên `(pid, did, y)`, và chuẩn hóa $`\mathcal{L}_{\text{contra}}`$ **theo từng neo dương** $`i^+`$ để tránh các protein/thuốc bậc cao áp đảo bậc hai hàm mục tiêu.

---

## 3. Bảng 6 Điểm Sửa Bắt Buộc & Kiểm Kê Tham Số Chính Xác (`919,228` ≤ 1.08M)

### 3.1. Bảng 6 Điểm Sửa Bắt Buộc Trước Khi Viết Mã

| # | Khối bị ảnh hưởng | Lỗi phát hiện được | Điểm sửa bắt buộc | Thay đổi tham số |
|---|---|---|---|---:|
| **#1** | `OccupancyGatedUnitBallHead` | Cổng đối xứng đảo dấu $`\partial\ell/\partial\bar{\gamma} \lt 0`$ khi $`c_b \lt -0.17`$ & trần âm `-1.42` | Cổng gắn dương trơn $`g_\varepsilon(\bar{\gamma}_b, c_b)`$ ($`\varepsilon=0.05`$), $`w_\gamma \in (0.5, 2.5)`$ ($`w_\gamma^{(0)}=1.5`$), tâm `0.48` ($`\partial\ell/\partial\bar{\gamma} \ge +0.305`$, $`\ell_{\text{neg}}=-4.91`$, độ dốc `4.44`). | `+0` |
| **#2** | $`\mathcal{L}_{\text{null}}^{(3)}`$ | Phạt trên $`\tilde{\mathbf{z}}_{\text{cf}}`$ bị suy giảm $`\bar{\gamma}_{\text{cf}}^2`$ (`4x–44x`) | Áp $`\mathcal{L}_{\text{null}}^{(3)}`$ trực tiếp lên $`\mathbf{u}_{\text{cf}}`$ không qua cổng và đặt $`+2.0\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}_{\text{cf}})`$. | `+0` |
| **#3** | `TiedPocketBANv3` | Khóa dấu $`\mathbf{a}_h^{(0)}=+\mathbf{1}`$ (`1x LR`), tràn MGF ở $`\mu_{\max}=2.5`$, $`L_{\text{eff}}/L=33\%`$ | Khởi tạo $`\mathbf{a}_h^{(0)}=(+\mathbf{1}_{32}, -\mathbf{1}_{32})`$; mở $`\mu_h \in (-0.5, 5.0)`$ ($`\mu_h^{(0)} \in [0.30, 0.90]`$); nâng $`\tau_{\text{site}}=3.0`$ ($`L_{\text{eff}}/L=23.8\%`$). | `+0` |
| **#4** | `TiedPocketBANv3` & Probe | Rò rỉ padding cộng `-inf` & lệch `log_pi` khi tráo phản thực | Căn giữa `dim=-1`; mask `a` **sau** khi cộng `log_pi + beta * e_pair`; trả `(q_hat, u_hat, v_hat, log_pi)` và hoán vị đồng bộ `(v_hat[pi], log_pi[pi], pmask[pi])`. | `+0` |
| **#5** | `EquiProteinESMv3` | `b_anc` (`WD=0`) đè `W_anc` (`WD=0.05`) trong `LN_no_aff`, làm sụp neo ESM-2 | Đặt `bias=False` trên `W_anc` (`Conv1d(480, 128, 1, bias=False)`) + khởi tạo `nn.init.orthogonal_`. | **`-128`** |
| **#6** | Sampler & Loss | Đuôi epoch cạn cặp, chia lại `w_b.sum()` méo prior, hub bậc cao lấn át $`\mathcal{L}_{\text{contra}}`$ | Rải đều $`M_{\text{avail}}`$ cặp qua đủ $`K`$ batch; dùng `(w_b * bce_b).mean()`; phát hiện đủ cặp qua GPU broadcast trên `(pid, did, y)` và chuẩn hóa $`\mathcal{L}_{\text{contra}}`$ theo từng neo dương $`i^+`$. | `+0` |

### 3.2. Kiểm Kê Tham Số Sau 6 Điểm Sửa

| Khối kiến trúc | Trạng thái sau kiểm toán | Tham số | Tỉ trọng |
|---|---|---:|---:|
| **`EquiDrugGNNv2`** | Giữ nguyên từ Vòng 2 (`4-Bond MPNN` + chú ý trắc địa bất đối xứng 4 × 24) | **`309,800`** | `33.70%` |
| **`EquiProteinESMv3`** | `bias=False` trên `W_anc` + `nn.init.orthogonal_` (`-128` tham số) | **`309,696`** | `33.69%` |
| **`TiedPocketBANv3`** | Signature $`(+\mathbf{1}_{32}, -\mathbf{1}_{32})`$, $`\mu_h \in (-0.5, 5.0)`$, $`\tau_{\text{site}}=3.0`$, log-space masking | **`135,761`** | `14.77%` |
| **`OccupancyGatedUnitBallHead`** | Cổng gắn dương trơn $`g_\varepsilon(\bar{\gamma}_b, c_b)`$, $`w_\gamma \in (0.5, 2.5)`$, $`\mathbf{u}_{\text{cf}}`$ không qua cổng | **`163,971`** | `17.84%` |
| **TỔNG CỘNG** | **`0` `BatchNorm`, `0` buffer, `1x LR = 5e-5` đồng nhất, `2` nhóm `AdamW` (`WD` / `no-WD`)** | **`919,228`** | **`100.00%`** |
