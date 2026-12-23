# Phản Biện Độc Lập #6 — Hậu Kiểm Thực Nghiệm & Phân Tích Mã Nguồn Vòng 3 (`EquiBAN v3`)

**Tài liệu đối chiếu:** [04_experiments_and_analysis.md](04_experiments_and_analysis.md), [01_theorist_proposal.md](01_theorist_proposal.md), [02_critic_theory_review.md](02_critic_theory_review.md), [03_claude_impl_notes.md](03_claude_impl_notes.md) và mã nguồn cài đặt `equiban_v3.py`.

## Kết Luận: **SỬA CHỮA LỚN — MAJOR REVISION (VÒNG 4)**

Vòng 3 (`EquiBAN v3`) đạt hiệu chuẩn xác suất và độ ổn định tốt nhất từ trước tới nay trên miền phân bố `random` và giai đoạn sớm của `cluster`, đồng thời chứng minh vai trò nhân quả của cặp cơ chế cân bằng độ thuần + đối sánh.

Tuy nhiên, bốn thất bại còn lại khiến kết quả chưa đạt chuẩn Q1. Chúng cho thấy nút thắt không còn nằm ở siêu tham số rời rạc mà ở **ba lỗi cơ chế–toán học ở cấp độ mã nguồn** (`RC1–RC3`). Vì vậy cần 5 điểm sửa có trọng tâm để chuyển sang **`EquiBAN v4`** (`1,049,916` tham số ≤ 1.08M, `0` BatchNorm, `0` buffer, đồng nhất `1x LR = 5e-5`).

---

## 1. Thành Tựu Và Bốn Thất Bại Khiến Vòng 3 Chưa Đạt Chuẩn Q1

### Những Kết Quả Cần Giữ Lại Cho Vòng 4

1. **Mức tốt nhất qua các vòng về `Test Loss`** & $`\text{ECE}_{15}`$ **trên `3/4` benchmark** và giai đoạn sớm của tập thứ 4:
   - `BioSNAP random`: `Loss = 0.3663`, `ECE = 0.0610` (`Best Ep 100`, `Acc = 0.8702`).
   - `BindingDB random`: `Loss = 0.2716`, `ECE = 0.0440` (`Best Ep 90`).
   - `BioSNAP cluster`: `Loss = 0.6215`, `ECE = 0.1058` (`Best Ep 20`).
   - `BindingDB cluster`: `Loss = 0.7086` (ep 9, đáy `0.6672` tại ep 2), `AUPRC = 0.5978` (**vượt `HT v2.0` `0.5939`**).
2. **Triệt tiêu hoàn toàn sụp đổ trên cả 2 tập `random`**: $`\text{CollapseGap} = \mathbf{0.0000}`$ (`BioSNAP random`) và -0.0003 (`BindingDB random`).
3. **Chứng minh nhân quả `V3-Full > V3-A`** (bật `Purity-Weight + ContrastPairedSampler` trên cùng kiến trúc):
   - `BioSNAP cluster`: nâng `AUROC` (`0.7782 -> 0.7806`), hạ `Test Loss` (`0.6326 -> 0.6215`), giảm **`ECE` `-16.6%`** (`0.1269 -> 0.1058`) và tăng độ bền `Ep-100` (`0.7598 -> 0.7670`).
   - `BindingDB cluster`: đẩy đỉnh `AUPRC` tăng **`+0.0208`** (`0.5770 -> 0.5978`).

### Bốn Thất Bại Quyết Định (Blocking Failures)

| # | Benchmark / Cơ chế | Hồi quy / Bất thường định lượng | Tác động chuẩn Q1 |
|---|---|---|---|
| **F1** | **`BioSNAP cluster`** | Tụt **`-0.0321`** so với R1 (`0.8127 -> 0.7806`), thua `HT v2.0` (`0.7895`, `Intra-Prot 0.7276` vs `0.6799`, `PureIntGain +0.1754` vs `+0.1302`) | Không vượt mốc R1 & baseline OOD |
| **F2** | **`BindingDB random`** | Tụt so với R2: `AUROC` **`-0.0058`** (`0.9659 -> 0.9601`), `AUPRC` (`0.9601 -> 0.9505`), `Intra-Prot` (`0.8905 -> 0.8798`), `PureIntGain` **`-0.0642`** (`+0.3343 -> +0.2701`), `Drug-Shuf` xấu đi (`0.6316 -> 0.6900`) | Rơi xuống dưới cả `DrugBAN` & `HT v2.0` (`0.9631`) |
| **F3** | **`BindingDB cluster`** | Vẫn thuần đường tắt protein ở đỉnh sớm (`Drug-Shuf = 0.6502`, `PureIntGain = +0.0102`, `Intra-Prot = 0.5224`) và sụp từ `ep 9: 0.6603` xuống **`ep 100: 0.5222`** (`Loss = 1.3346`, `CollapseGap = 0.1382`) | Chưa học được tương tác thật OOD & sụp đổ muộn |
| **F4** | **Bể Grand-Canonical** | Sụp đổ trên cả `4/4` benchmark: $`\bar{\mu}`$ rơi `0.60 -> 0.017–0.185`, $`\bar{\gamma}_{\text{neg}}`$ bão hòa **`0.772–0.813`**, $`L_{\text{eff}}/L`$ loãng `60.3–86.3%`, `train_null` phình `0.06 -> 0.157` | Lý thuyết nhiệt động không vận hành đúng thực nghiệm |

---

## 2. Phân Tích Nguyên Nhân Gốc Ở Cấp Độ Mã Nguồn (`RC1–RC3`)

### Nhóm `RC1` — Tắc Nghẽn Dung Lượng, Hình Nón 1D & Rò Rỉ Shortcut (`RC1A–1E`)

- **`RC1A` — Khóa cứng `79.5%` bộ mã hóa protein vào `3.85%` phương sai (`EquiProteinESMv3`)**:
  - Đặt $`\alpha = 0.20`$ khiến toàn bộ khối `Dilated Conv1d` (`29-aa` receptive field, chiếm `79.5%` tham số encoder protein) chỉ đóng góp đúng:

```math
\frac{\alpha^2}{1 + \alpha^2} = \frac{0.20^2}{1 + 0.20^2} = \mathbf{3.85\%}
```

phương sai biểu diễn. Mô hình giải tích dự đoán thẳng độ tương đồng cosin neo ở trạng thái dừng:

```math
\cos_{\text{anc}} = \frac{1}{\sqrt{1 + 0.207^2}} = \mathbf{0.9792},
```

khớp chính xác đến 3 chữ số thập phân với dải đo thực nghiệm `0.9776–0.9800`. Dưới `LR = 5e-5` đồng nhất, Jacobian của $`\alpha`$ chỉ đạt `0.1333`, khiến $`\alpha`$ đóng băng từ `0.200` lên vỏn vẹn `0.207–0.211`. Song song đó, `ln_no_aff(delta)` xóa sạch độ tương phản biên độ giữa vùng túi gắn và bề mặt protein (*pocket-vs-surface magnitude contrast*), lại chịu thêm hiệu ứng double dropout.
- **`RC1B` — Sụp đổ hình nón 1 chiều trong `TiedPocketBANv3`**:
  - Buộc chung trọng số $`(\mathbf{Q}, \mathbf{K}) = (\mathbf{U}, \mathbf{V})`$ với vector chéo $`\mathbf{a}_{\text{bilin}}`$ ép mọi tiếp xúc có trọng số chú ý cao rơi vào hình nón 1D cố định dấu dạng $`\mathrm{sign}(a_h)\,u^2`$. Khi đó, bài toán **định vị túi gắn (*addressing*)** bị trói cứng vào **giá trị năng lượng đóng góp (*payoff*)**, làm mô hình mù trước các vách hoạt tính giữa những chất đồng đẳng (*congeneric SAR cliffs*) — nguyên nhân trực tiếp kéo tụt `BindingDB random` và `Intra-Prot`.
- **`RC1C` — Xóa căn giữa trục chuỗi (`dim=2`) mở lại rò rỉ đường tắt biên**:
  - Bỏ hoàn toàn bước căn giữa theo chiều dài chuỗi trên $`\mathbf{v}`$ cho phép tích trung bình biên $`\bar{\mathbf{u}} \cdot \bar{\mathbf{v}}_p`$ rò rỉ nguyên vẹn qua bản đồ chú ý khuếch tán ($`L_{\text{eff}}/L \gt 60\%`$), trực tiếp đẩy `Drug-Shuf` bật ngược lên `0.6900` (`BindingDB random`, từ `0.6316` ở R2) và `0.6502` (`BindingDB cluster`).
- **`RC1D / RC1E` — Độ nhạy đầu phân loại & cửa sổ nhớ `EMA` quá ngắn**:
  - $`r_0 = 1.0`$ cắt giảm **`2.86x`** độ lớn Jacobian tại gốc; $`\beta_h`$ tăng chậm (`8.3–9.8` so với `15.1` ở R2); `LABEL_SMOOTH = 0.0` bị khóa cứng; `EMA = 0.995` chỉ tạo cửa sổ nhớ `0.43` epoch trên `BindingDB cluster` (so với `EMA = 0.999` cho `2.1` epoch), không đủ lọc nhiễu gradient khi chuyển pha OOD.

### Nhóm `RC2` — Sụp Đổ Toán Học Của Bể Grand-Canonical (`RC2A–2D`)

- **`RC2A` — Thiếu thừa số** $`\beta_h`$ **trong năng lượng bể dung môi**:
  - Đặt $`\log Z_{\text{solv}} = \mu_h`$ (thay vì $`\beta_h \mu_h`$) làm thế hóa học $`\mu_h`$ lép vế trước sàn cumulant Gauss $`\beta_h^2 / (2 d_h)`$ khi $`\beta_h`$ tăng, khiến bể dung môi không bao giờ đủ sức cạnh tranh với trạng thái gắn.
- **`RC2B / RC2C` — Bẫy lớp âm của cổng bất đối xứng** $`g(c, \bar{\gamma})`$:
  - Công thức cổng bất đối xứng $`g(c, \bar{\gamma})`$ kết hợp trần $`w_\gamma \le 2.5`$ tạo một sàn xác suất không gắn cao tới $`p = \mathbf{0.347}`$. Để kéo xác suất mẫu âm xuống dưới `0.347`, bộ tối ưu buộc phải đạt $`c \lt -0.55`$, và cách rẻ nhất là **đẩy** $`\bar{\gamma}`$ **TĂNG LÊN** thay vì hạ về 0 — giải thích trực tiếp tại sao $`\bar{\gamma}_{\text{neg}}`$ bão hòa ở `0.772–0.813` và $`\bar{\mu}`$ rơi về `0.017`.
- **`RC2D` — Đạo hàm đổi dấu của** $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$:
  - Trên miền $`\bar{\gamma} \gt 0.50`$, hàm mục tiêu phụ $`\mathrm{Var}(\bar{\gamma}_{\text{cf}}) \propto \gamma^2(1-\gamma)^2`$ có **đạo hàm âm**:

```math
\frac{\mathrm{d}}{\mathrm{d}\gamma}\Big[\gamma^2(1-\gamma)^2\Big] = 2\gamma(1-\gamma)(1-2\gamma) \lt 0 \qquad (\forall\,\gamma \in (0.5, 1)).
```

Vì $`\bar{\gamma}`$ khởi điểm và vận hành trên `0.50`, chính thành phần phạt $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$ lại chủ động **đẩy** $`\bar{\gamma}_{\text{cf}} \to 1.0`$ và phá vỡ `train_null` (`0.06 -> 0.157`).

### Nhóm `RC3` — Chỉ Số Neo ESM-2 Gây Ngộ Nhận & Nghịch Lý Weight Decay Đồng Nhất Bậc 0

- **Đo nhầm mục tiêu neo**: Chỉ số `anchor_cos = 0.979` trong Vòng 3 chỉ đo góc cosin với ma trận **học được** $`\mathbf{W}_{\text{anc}}(t)`$, **KHÔNG phải** đa tạp ESM-2 đóng băng ban đầu. Tổng `127K` tham số tuyến tính không bị khóa hình học trong $`(\mathbf{W}_{\text{anc}}, \mathbf{W}_v)`$ thừa sức ghi nhớ toàn bộ `~500` protein nguồn trên `BindingDB cluster`.
- **Nghịch lý Weight Decay đồng nhất bậc 0 (*0-homogeneous Weight-Decay Paradox*)**:
  - Vì đầu ra sau `LayerNorm` / chuẩn hóa cầu là **đồng nhất bậc 0** theo chuẩn ma trận trọng số $`\mathbf{W}_{\text{anc}}, \mathbf{W}_u, \mathbf{W}_v`$, áp dụng weight decay làm co dần chuẩn Frobenius $`\lVert\mathbf{W}\rVert_F`$ qua các epoch. Hệ quả là tốc độ học góc hữu hiệu tỉ lệ nghịch với chuẩn trọng số:

```math
\eta_{\text{ang}} \propto \frac{\eta}{\lVert\mathbf{W}\rVert_F}
```

bị **thổi phồng liên tục trong giai đoạn epoch `15–100`**, làm xoay lệch toàn bộ khung chiếu nguồn và đẩy mô hình sụp đổ mạnh trên OOD (`BindingDB cluster ep 100 = 0.5222`).

---

## 3. Bản Thiết Kế 5 Điểm Sửa Cho Vòng 4 (`EquiBAN v4`)

**Ràng buộc cố định**: tổng tham số huấn luyện **`1,049,916` ≤ 1.08M**, **`0` BatchNorm**, **`0` buffer**, tốc độ học đồng nhất **`1x LR = 5e-5`**, `seed = 42`.

| # | Mô-đun (`Tham số`) | Thay đổi kỹ thuật chốt cho `EquiBAN v4` | Khắc phục trực tiếp |
|---|---|---|---|
| **1** | **`EquiDrugGNNv4`** (`309,928`) | Thêm nhánh tắt pharmacophore nguyên tử bậc 0 có cổng: $`\mathbf{h}_{\text{out}} = \mathrm{LN}_{\text{out}}(\mathbf{h}_3 + \sigma(g_{\text{loc}})\,\mathbf{h}_0) \odot \mathbf{M}_d`$ (khởi tạo `0.25`) | Giữ tín hiệu nhóm chức cục bộ cho SAR cliffs (`RC1B`) |
| **2** | **`EquiProteinESMv4`** (`309,696`) | Chuẩn hóa hàng $`\mathbf{W}_{\text{anc}}`$ (khởi tạo trực giao `orthogonal_`, đưa vào `NO_DECAY`); 3 tầng `Pre-LN` dilated Conv1d giới hạn chuẩn Frobenius ($`k=5`$, $`d=(1,2,4)`$, `GELU`, một tầng dropout `0.15`, $`c_{\text{conv}} = 16.97`$); xóa `ln_no_aff(delta)` & dropout thứ hai; mở cổng $`\alpha = \sigma(2\,\text{raw}_{\alpha})`$ khởi tạo `0.70` | Mở khóa `79.5%` Conv1d, giữ tương phản túi gắn & khắc phục Nghịch lý WD (`RC1A`, `RC3`) |
| **3** | **`EquiPocketBANv4`** (`266,321`) | Khôi phục tách riêng $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$ + nhánh chia sẻ `site_fc1/2` ($`\log\pi`$); căn giữa chuỗi $`(\mathbf{K}, \mathbf{V})`$ kèm chiếu cầu mềm & tái căn giữa $`\check{\mathbf{v}}`$ ($`\sum_j \check{\mathbf{v}}_j = \mathbf{0}`$); bể Langmuir tỉ lệ theo $`\beta`$: $`\log Z_{\text{solv}} = \beta_h \mu_h`$ với $`\beta_h \in [2, 20]`$ (độ dốc `4`, khởi tạo `linspace(8, 14)`), $`\mu_h \in [0.08, 0.75]`$ (khởi tạo `linspace(0.20, 0.36)`); ghi nhận hậu nghiệm túi gắn $`L_{\text{eff}}/L`$ | Phá hình nón 1D, chặn rò rỉ `Drug-Shuf` & khôi phục động lực học bể dung môi (`RC1B`, `RC1C`, `RC1D`, `RC2A`) |
| **4** | **`EquiCalibratedHeadv4`** (`163,971`) | Bán kính $`r_0 = 0.45`$; logit năng lượng tự do dạng cộng tuyến tính: $`\ell = b_0 + w_\gamma(\bar{\gamma} - 0.45) + s\,c`$, với $`w_\gamma \in [2.0, 6.0]`$ (khởi tạo `3.5`), $`s \in (0, 8.0]`$ (khởi tạo `6.0`) | Khôi phục Jacobian tại gốc & xóa sạch bẫy lớp âm (`RC1D`, `RC2B/C`) |
| **5** | $`\mathcal{L}_{\text{null}}^{(4)}`$ + **Làm mượt + `EMA`** (`+0`) | Giữ `purity_weights` + `ContrastPairedSampler` (`CONTRA = 0.25`); thay $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$ bằng $`\mathcal{L}_{\text{null}}^{(4)}`$ đơn điệu với $`\lambda_{\text{null}} = 0.50`$; làm mượt nhãn bảo toàn prior `LABEL_SMOOTH = 0.01` (`random`) / `0.05` (`cluster`); `EMA = 0.999`, `CLIP = 2.0`, `WARMUP = 3`, `NO_DECAY = ("dist_bias", "g_bond", "bond_bias", "w_anc")` | Chặn đạo hàm ngược `gamma_cf`, kéo dài bộ nhớ OOD `2.1` epoch & khóa WD (`RC1E`, `RC2D`, `RC3`) |

Công thức tường minh của hàm neo tâm phản thực Vòng 4 ($`\mathcal{L}_{\text{null}}^{(4)}`$, xóa bỏ hoàn toàn cực đại giả của $`\mathrm{Var}(\bar{\gamma}_{\text{cf}})`$):

```math
\mathcal{L}_{\text{null}}^{(4)} = 2.5\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.22)^2 + \lVert\overline{\mathbf{u}}_{\text{cf}}\rVert_2^2 + 0.25\sum \mathrm{Var}(\mathbf{u}_{\text{cf}}) + \mathrm{ReLU}(c_{\text{cf}})^2.
```

---

## 4. Bảng Mục Tiêu Kiểm Chứng Phản Biện (Falsifiable Q1 Targets) Cho Vòng 4

Để được chấp thuận chuẩn Q1 mà không cần Vòng 5, `EquiBAN v4` (`seed = 42`, `LR = 5e-5`, ≤ 1.08M tham số) phải vượt đồng thời các ngưỡng thực nghiệm và vật lý có thể bác bỏ sau:

| Benchmark / Kiểm định | Mốc tốt nhất hiện có (`HT v2.0` / `R1` / `R2` / `R3`) | AUROC | AUPRC | `Intra-Prot` / `Acc` | Test Loss | Không-shortcut, Nhiệt động & Ổn định `Ep-100` |
|---|---|---:|---:|---|---:|---|
| **`BioSNAP random`** | HT `0.9288` / R3 `Acc 0.8702, Loss 0.3663` | **≥ 0.930** | **≥ 0.930** | `Acc` **≥ 0.870** | **≤ 0.37** | `PureIntGain` ≥ +0.255, $`\text{CollapseGap} \le 0.005`$ |
| **`BindingDB random`** | R2 `0.9659 / 0.9601 / Intra-P 0.8905` | **≥ 0.966** | **≥ 0.960** | `Intra-P` **≥ 0.892** | **≤ 0.275** | `Drug-Shuf` ≤ 0.65, `PureIntGain` ≥ +0.315, `0` collapse |
| **`BioSNAP cluster`** | R1 `0.8127 / 0.8226`; R3 `Loss 0.6215` | **≥ 0.815** | **≥ 0.822** | `Intra-P` **≥ 0.730** | **≤ 0.62** | `PureIntGain` ≥ +0.175, `Ep-100 AUROC` **≥ 0.795** |
| **`BindingDB cluster`** | HT `0.6652`; R3 `AUPRC 0.5978, ep100 0.5222` | **≥ 0.680** | **≥ 0.615** | `Intra-P` **≥ 0.580** | **≤ 0.68** | `PureIntGain` ≥ +0.060, **`Ep-100 AUROC` ≥ 0.640** (`Loss < 0.75`) |
| **Vật lý Grand-Canonical** | R3: $`\bar{\mu}\to 0.02`$, $`\bar{\gamma}_{\text{neg}} \approx 0.79`$, $`L_{\text{eff}}/L \gt 60\%`$ | — | — | — | — | $`\bar{\gamma}_{\text{pos}} - \bar{\gamma}_{\text{neg}} \ge +0.15`$, $`\bar{\gamma}_{\text{neg}} \le 0.35`$, $`L_{\text{eff}}/L \le 30\%`$, $`\bar{\alpha} \in [0.45, 0.85]`$ |
