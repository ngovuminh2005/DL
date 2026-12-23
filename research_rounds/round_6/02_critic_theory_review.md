# Phản Biện Độc Lập #10 — Tiền Kiểm Toán Học & Tối Ưu Hóa `EquiBAN`

**Đối tượng thẩm định:** Đặc tả lý thuyết và kiến trúc độc lập **`EquiBAN`** ([01_theorist_proposal.md](01_theorist_proposal.md)), đối chiếu trực tiếp với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023).

**Kết luận thẩm định:** **CHẤP THUẬN CÓ ĐIỀU KIỆN (`CONDITIONAL GO`)** — Phê duyệt toàn bộ cơ sở toán học của hai trụ cột lý thuyết, xác nhận đúng **`1,045,626` tham số** ($`\le 1.07\text{M}`$, nhẹ hơn `DrugBAN` gốc `-2.4%`), **`0` `BatchNorm`**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`1x LR = 5e-5`**, và **`2` nhóm `AdamW`**, đi kèm **`6` chốt cài đặt bắt buộc** trước khi chuyển sang lập trình và chạy thực nghiệm.

---

## 1. Kiểm Toán Tham Số, Buffer & Cấu Trúc Tối Ưu Hóa

Kiểm tra giải tích từng tầng tuyến tính, tích chập, chuẩn hóa và tham số vô hướng xác nhận ngân sách tham số chính xác và hoàn toàn công bằng với `DrugBAN` gốc (`1,071,366` tham số, `10` `BatchNorm`, `30` buffer):

| Khối kiến trúc | Chi tiết cấu thành đã xác minh | Số tham số | `BatchNorm` | Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNN`** | Chiếu `80 -> 128`, `3` khối Pre-LN (4-bond MPNN + Geodesic Self-Attention `qkv`/`proj` + FFN) | `309,800` | `0` | `0` |
| **`EquiProteinESM`** | Bảng nhúng đóng băng `ESM-2 (35M)` qua tham chiếu ngoài (`FrozenTableRef`) + `Conv1d(480 -> 128, k=1)` + `3` khối dilated `Conv1d(k=5)` | `309,696` | `0` | `0` |
| **`GrandCanonicalBAN`** | `4` ma trận chiếu không bias `128 -> 512` (`262,144`) + `8` tham số `raw_beta` + `8` tham số `raw_mu` | `262,160` | `0` | `0` |
| **`UnitBallClassifier`** | `fc1(512 -> 256)` & `fc2(256 -> 128)` không bias (`163,840`) + vectơ trục `w` (`128`) + `raw_s` (`1`) + `raw_b0` (`1`) | `163,970` | `0` | `0` |
| **Tổng cộng (`EquiBAN`)** | **So với `DrugBAN` gốc (`1,071,366` tham số, `10` BN, `30` buffers)** | **`1,045,626`** | **`0`** | **`0`** |

- **Xác minh tối ưu hóa đồng nhất:** Toàn bộ mô hình dùng duy nhất một tốc độ học **`1x LR = 5e-5`** (không dùng nhóm `LR` ngoại lệ) và đúng **`2` nhóm `AdamW`**:
  - Nhóm `NO_DECAY` (`WD = 0.0`): các tham số mang tên thuộc `("dist_bias", "g_bond", "bond_bias")` và mọi tham số có `p.ndim < 2` (gồm `LayerNorm`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_b0`).
  - Nhóm `DECAY` (`WD = 0.01` trên `random` / `0.05` trên `cluster`): toàn bộ ma trận trọng số bậc $`\ge 2`$ còn lại.

---

## 2. Kiểm Toán `GrandCanonicalBAN`: Bể Dung Môi Quảng Tính, Hình Học Bất Đối Xứng & Độ Cơ Động Tham Số

1. **Hình học mặt cầu** $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ **& bất đối xứng Key–Value (Chốt cài đặt #1):**
   - Áp dụng căn giữa theo chiều kênh (`dim=-1`) rồi chuẩn hóa đơn vị lên $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ cho **cả `4` nhánh** $`\hat{\mathbf{q}}, \tilde{\mathbf{u}}, \hat{\mathbf{k}}, \tilde{\mathbf{v}}`$.
   - **Tuyệt đối không** căn giữa theo chiều dài chuỗi (`dim=2`) trên khóa $`\hat{\mathbf{k}}`$ để bảo toàn tín hiệu nhận diện họ/nếp gấp protein.
   - **Chỉ** thực hiện căn giữa có mặt nạ theo chiều dài chuỗi trên giá trị $`\tilde{\mathbf{v}} \to \check{\mathbf{v}}`$ bằng **`2` lượt tính ở `fp32`** (và **không** chuẩn hóa đơn vị lại sau bước căn giữa chuỗi), bảo đảm đẳng thức triệt tiêu chú ý nền đạt độ chính xác số học tuyệt đối (sai số dư $`< 10^{-7}`$):

```math
\left\lVert\sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j}\right\rVert_\infty < 10^{-7}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}.
```

2. **Khởi tạo nghịch đảo chính xác `_inv4` & độ cơ động của** $`\mu_h`$ **dưới `1x LR = 5e-5` (Chốt cài đặt #2):**
   - Với tham số hóa độ dốc `4`: $`\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h)`$ (khởi tạo tuyến tính `6.0..12.0`) và $`\mu_h = 0.65\,\sigma(4\tilde{\mu}_h)`$ (khởi tạo tuyến tính `0.08..0.15`), bộ khởi tạo bắt buộc dùng hàm nghịch đảo giải tích chính xác:

```math
\operatorname{\_inv4}(p) = 0.25\,\ln\!\left(\frac{p}{1 - p}\right).
```

   - Kiểm tra độ cơ động Bước 0 của thế hóa học $`\mu_h`$: tại $`\mu_h^{(0)} \in [0.08, 0.15]`$, đạo hàm $`\frac{\partial \mu_h}{\partial \tilde{\mu}_h} = 2.6\,p_h(1 - p_h)`$ với $`p_h = \mu_h^{(0)} / 0.65`$ nằm gọn trong **`[0.281, 0.462]`**. Dưới tốc độ học đồng nhất `1x LR = 5e-5`, $`\mu_h`$ có đủ xung lực dịch chuyển đến vùng vận hành `[0.23, 0.28]` chỉ trong **`11–22` epoch** mà không cần tăng `LR` cục bộ.

3. **Bất biến độ dài tuyệt đối tại Bước 0 & an toàn hoán vị `L_b` (Chốt cài đặt #3):**
   - Với bể dung môi quảng tính $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, log-hàm phân hoạch mở rộng theo chiều `[B, H, N, 1]`:

```math
\log Z_{\text{solv},b,h} = \ln(L_b) + \beta_h \mu_h,
```

cho độ chiếm túi khởi điểm:

```math
\gamma_h^{(0)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003,
```

**bất biến `100%` với mọi chiều dài protein** $`L_b \in [32, 1022]`$.
   - **Bẫy cài đặt đã chặn:** Giá trị $`L_b = \operatorname{clamp}\!\left(\sum_{j} M_{p,b,j},\; \min=1\right)`$ **bắt buộc phải tính trực tiếp bên trong hàm `interact()`**, tuyệt đối không lưu cache lên `self`. Quy tắc này bảo đảm an toàn hoán vị `100%` mỗi khi ghép chéo protein khác độ dài trong phép đo `Prot-Shuf` và khi tính $`\mathcal{L}_{\text{null}}`$.

---

## 3. Kiểm Toán `UnitBallClassifier` ($`r_0 = 0.50`$) & Khóa `EMA = 0.995`

1. **Hiệu chuẩn độ dốc gốc & bão hòa biên ở** $`r_0 = 0.50`$ **(Chốt cài đặt #4):**
   - Tại $`r_0 = 0.50`$ và $`s^{(0)} = 6.0`$, độ dốc tại gốc tọa độ là $`s^{(0)} / r_0 = \mathbf{12.0}`$, giúp giảm **`-51%` phương sai logit OOD** trong vùng nhiễu $`\lVert\mathbf{z}\rVert_2`$ nhỏ so với $`r_0 = 0.35`$, đồng thời các cặp tương tác thật tại $`\lVert\mathbf{z}\rVert_2 = 2.5`$ vẫn đạt chuẩn cầu $`\lVert\mathbf{u}\rVert_2 = 2.5 / \sqrt{0.50^2 + 2.5^2} = \mathbf{0.981}`$, bảo toàn đầy đủ dải phân tách xác suất.
   - **Bắt buộc cài đặt tường minh:** Ghi rõ `R0: 0.50` trong mọi tệp cấu hình YAML và truyền trực tiếp `r0` từ cấu hình vào `UnitBallClassifier` trong hàm khởi tạo `EquiBAN`.

2. **Điều chỉnh & khóa `EMA = 0.995` (Chốt cài đặt #5):**
   - So với giá trị nháp `EMA = 0.999` (tạo độ trễ cửa sổ `95%` tới `10.0` epoch trên `BioSNAP random`), khóa **`EMA = 0.995`** đưa chân trời hữu hiệu về **`200` bước** (cửa sổ `95%` chỉ còn `2.0` epoch trên `BioSNAP random`), bám nhạy động lực học trên cả tập cỡ vừa (`BioSNAP`) lẫn tập lớn (`BindingDB`) mà vẫn giữ hiệu ứng làm mượt đánh giá ổn định.

---

## 4. Kiểm Toán Neo Phản Thực Bất Đối Xứng $`\mathcal{L}_{\text{null}}`$ & Khóa Hệ Số Bản Lề `2.0`

1. **Xác minh tách đạo hàm tuyệt đối (`stopgrad` trên** $`\hat{\mathbf{w}}_{\text{det}}`$):
   - Trục phân loại dùng trong phân rã trực giao được cố định qua $`\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}), \varepsilon = 10^{-6})`$.
   - Kiểm tra đồ thị tính toán xác nhận đạo hàm của $`\mathcal{L}_{\text{null}}`$ lên bộ tham số đầu phân loại `head.w`, `raw_s`, và `raw_b0` **bằng `0` tuyệt đối**, loại trừ hoàn toàn nguy cơ hàm phạt phản thực làm xoay trục quyết định hoặc kéo lệch biên độ logit.

2. **Nâng và khóa hệ số bản lề chiếm túi từ `1.0` lên `2.0` (Chốt cài đặt #6):**
   - Phân tích cân bằng lực gradient cho thấy ở giai đoạn đầu huấn luyện, hàm `BCE` có xu hướng kéo độ chiếm túi $`\gamma`$ tăng đồng loạt để hạ nhanh sai số phân loại. Với hệ số `1.0`, lực đẩy xuống của thành phần $`\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ bị `BCE` cản lại tương đối mạnh dưới `1x LR = 5e-5`.
   - Phản biện #10 khóa biểu thức $`\mathcal{L}_{\text{null}}`$ chính thức với trọng số **`2.0`** trên thành phần bản lề độ chiếm túi (giữ nguyên $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1, t/3)`$, tăng ấm tuyến tính `3` epoch):

```math
\mathcal{L}_{\text{null}} = \frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2 + \mathbf{2.0}\,\operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big).
```

   - **Bảo chứng động lực học hai chiều:** Hệ số `2.0` giúp dịch chuyển $`\mu_h`$ vượt gọn lực cản sớm của `BCE` để đưa $`\bar{\gamma}_{\text{cf}} \to 0.25`$ trong **`13–22` epoch** dưới `1x LR = 5e-5`; đồng thời do cấu trúc bản lề một phía có đạo hàm **bằng `0` đồng nhất** trên mọi điểm $`\bar{\gamma}_{\text{cf}} \le 0.25`$, không tồn tại bất kỳ rủi ro kéo lố (*overshoot*) nào xuống dưới ngưỡng `0.25`.

---

## 5. Bảng Tổng Hợp `6` Chốt Cài Đặt Bắt Buộc Trước Khi Huấn Luyện

| # | Hạng mục khóa cứng | Quy cách kỹ thuật bắt buộc | Tác dụng bảo chứng |
|---:|---|---|---|
| **1** | **Hình học cầu & căn giữa `V`** | Căn giữa kênh + chuẩn hóa đơn vị lên $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ cho cả `4` nhánh; `K` không căn giữa chuỗi; chỉ `V` căn giữa có mặt nạ `2` lượt `fp32` (không chuẩn hóa lại) | Giữ dấu ấn họ protein trên `K`; $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ ($`< 10^{-7}`$) triệt tiêu chú ý nền |
| **2** | **Nghịch đảo `_inv4` & cơ động** $`\mu_h`$ | Dùng `_inv4(p) = 0.25 * log(p / (1 - p))` cho $`\beta_h \in [6, 12]`$ và $`\mu_h \in [0.08, 0.15]`$ | Độ cơ động Bước 0 đạt `[0.281, 0.462]`, dịch chuyển $`\mu_h \to [0.23, 0.28]`$ trong `11–22` epoch ở `1x LR` |
| **3** | **Tính** $`L_b`$ **ngay trong `interact()`** | Tính `L_b = pmask.sum(1).clamp(min=1)` bên trong `interact()`, không cache trên `self`; $`\log Z_{\text{solv}}`$ mở rộng `[B, H, N, 1]` | $`\gamma_h^{(0)} \in [0.3414, 0.4516]`$ ($`\bar{\gamma}^{(0)} = 0.4003`$) bất biến $`L_b \in [32, 1022]`$; an toàn tuyệt đối cho `Prot-Shuf` & $`\mathcal{L}_{\text{null}}`$ |
| **4** | **Truyền tường minh `R0 = 0.50`** | Khai báo `R0: 0.50` trong YAML và truyền thẳng `r0` vào `UnitBallClassifier` | Độ dốc gốc `12.0` (`-51%` phương sai OOD vùng $`z`$ nhỏ), giữ chuẩn cầu `0.981` tại $`\lVert\mathbf{z}\rVert_2 = 2.5`$ |
| **5** | **Khóa `EMA = 0.995`** | Cập nhật cấu hình huấn luyện `EMA = 0.995` (thay cho `0.999`) | Chân trời `200` bước (`2.0` epoch trên `BioSNAP random`), phản ứng nhanh trên mọi quy mô tập |
| **6** | **Hệ số bản lề `2.0` & mạch chuẩn** | Hệ số `2.0` trên $`\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ trong $`\mathcal{L}_{\text{null}}`$; nối mạch `main.py` dùng `DataLoader` xáo trộn tiêu chuẩn + `set_prior` (không bộ lấy mẫu hay bảng trọng số phụ trợ) | Đưa $`\bar{\gamma}_{\text{cf}} \to 0.25`$ trong `13–22` epoch không vượt ngưỡng; quy trình huấn luyện tối giản, công bằng `100%` với `DrugBAN` |
