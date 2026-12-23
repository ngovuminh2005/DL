# Phản Biện Độc Lập — Tiền Kiểm Toán Học & Tối Ưu Hóa `EquiBAN`

**Đối tượng thẩm định:** Đặc tả lý thuyết và kiến trúc **`EquiBAN`** ([01_theorist_proposal.md](01_theorist_proposal.md)), đối chiếu trực tiếp với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023).

**Kết luận thẩm định:** **CHẤP THUẬN CÓ ĐIỀU KIỆN (`CONDITIONAL GO`)** — Phê duyệt nền tảng toán học của hai cơ chế cốt lõi, xác nhận chính xác **`1,045,626` tham số huấn luyện** (nhẹ hơn `-2.4%` so với `1,071,366` tham số của `DrugBAN`), **`0` `BatchNorm`**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`LR = 5e-5`** với **`2` nhóm `AdamW`**, đồng thời khóa **`6` yêu cầu cài đặt bắt buộc** trước khi viết mã và chạy thực nghiệm.

---

## 1. Kiểm Toán Tham Số, Buffer Và Phân Nhóm Tối Ưu Hóa

Kiểm tra giải tích kích thước từng tầng tuyến tính, tích chập, chuẩn hóa và tham số vô hướng xác nhận ngân sách tham số khớp tuyệt đối và công bằng với `DrugBAN` gốc:

| Khối kiến trúc | Cấu phần chi tiết đã xác minh | Số tham số | `BatchNorm` | Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNN`** | Chiếu `80 -> 128`, `3` khối Pre-LN (4-bond MPNN + tự chú ý khoảng cách `qkv`/`proj` + FFN) | `309,800` | `0` | `0` |
| **`EquiProteinESM`** | Bảng `ESM-2 (35M)` đóng băng qua tham chiếu ngoài (`FrozenTableRef`) + `Conv1d(480 -> 128, k = 1)` + `3` khối dilated `Conv1d(k = 5)` | `309,696` | `0` | `0` |
| **`GrandCanonicalBAN`** | `4` ma trận chiếu không bias `128 -> 512` (`262,144`) + `8` tham số `raw_beta` + `8` tham số `raw_mu` | `262,160` | `0` | `0` |
| **`UnitBallClassifier`** | `fc1(512 -> 256)` & `fc2(256 -> 128)` không bias (`163,840`) + trục `w` (`128`) + `raw_s` (`1`) + `raw_b0` (`1`) | `163,970` | `0` | `0` |
| **Tổng cộng (`EquiBAN`)** | **Đối chiếu với `DrugBAN` gốc (`1,071,366` tham số, `10` BN, `30` buffers)** | **`1,045,626`** | **`0`** | **`0`** |

- **Cấu trúc tối ưu hóa đồng nhất:** Toàn bộ mô hình dùng duy nhất một tốc độ học **`LR = 5e-5`** (không tạo nhóm tốc độ học riêng lẻ) với **`2` nhóm `AdamW`**:
  - Nhóm `NO_DECAY` (`7,290` tham số, `WD = 0.0`): các tham số thuộc `("dist_bias", "g_bond", "bond_bias")` và mọi tensor có `ndim < 2` (`LayerNorm`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_b0`).
  - Nhóm `DECAY` (`1,038,336` tham số, `WD = 0.01` trên `Random` / `0.05` trên `Cluster`): toàn bộ các ma trận trọng số còn lại.

---

## 2. Kiểm Toán Cơ Chế 1 (`GrandCanonicalBAN` & `UnitBallClassifier`)

### 2.1. Tách biệt xử lý khóa `K` và giá trị `V` (Yêu cầu cài đặt #1)

- **Lý do kỹ thuật:** Cả bốn nhánh $`\hat{\mathbf{q}}, \tilde{\mathbf{u}}, \hat{\mathbf{k}}, \tilde{\mathbf{v}}`$ đều phải được trừ trung bình theo chiều kênh (`dim = -1`) rồi chuẩn hóa đơn vị lên mặt cầu $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$. Tuy nhiên, tuyệt đối **không** trừ trung bình theo chiều chuỗi (`dim = 2`) trên khóa $`\hat{\mathbf{k}}`$ để giữ lại dấu ấn nhận diện họ protein; **chỉ** trừ trung bình có mặt nạ theo chiều chuỗi trên giá trị $`\tilde{\mathbf{v}} \to \check{\mathbf{v}}`$ bằng **`2` lượt tính ở `fp32`** (và không chuẩn hóa đơn vị lại sau bước này), đảm bảo tổng chuỗi triệt tiêu với độ chính xác số học cao:

```math
\left\lVert\sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j}\right\rVert_\infty \lt 10^{-7}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}
```

### 2.2. Hàm khởi tạo nghịch đảo chính xác và độ linh hoạt của $`\mu_h`$ dưới `LR = 5e-5` (Yêu cầu cài đặt #2)

- Với công thức tham số hóa có hệ số độ dốc `4` là $`\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h)`$ (khởi tạo `6.0..12.0`) và $`\mu_h = 0.65\,\sigma(4\tilde{\mu}_h)`$ (khởi tạo `0.08..0.15`), bộ khởi tạo phải dùng hàm nghịch đảo giải tích chính xác:

```math
\mathrm{inv}_4(p) = 0.25\,\ln\!\left(\frac{p}{1 - p}\right)
```

- Kiểm tra đạo hàm tại Bước 0: với $`\mu_h^{(0)} \in [0.08, 0.15]`$, đạo hàm $`\frac{\partial \mu_h}{\partial \tilde{\mu}_h} = 2.6\,p_h(1 - p_h)`$ (trong đó $`p_h = \mu_h^{(0)} / 0.65`$) nằm trong khoảng **`[0.281, 0.462]`**, đủ linh hoạt để $`\mu_h`$ di chuyển mượt dưới tốc độ học chung `LR = 5e-5` mà không bị bão hòa đuôi sigmoid.

### 2.3. Bất biến độ dài chuỗi tại Bước 0 và tính động $`L_b`$ trong `interact()` (Yêu cầu cài đặt #3)

- Với trạng thái dung môi tỷ lệ theo chiều dài chuỗi $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, log-trọng số dung môi có dạng:

```math
\log Z_{\text{solv},b,h} = \ln(L_b) + \beta_h \mu_h
```

cho xác suất gắn khởi điểm hoàn toàn độc lập với độ dài chuỗi $`L_b \in [32, 1022]`$:

```math
\gamma_h^{(0)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003
```

- **Chốt an toàn hoán vị:** Độ dài thực $`L_b = \mathrm{clamp}\!\left(\sum_{j} M_{p,b,j},\; \min = 1\right)`$ **bắt buộc phải tính trực tiếp bên trong hàm `interact()`** từ mặt nạ protein truyền vào, tuyệt đối không lưu tạm lên thuộc tính `self`. Quy định này ngăn hoàn toàn lỗi lệch độ dài khi ghép chéo protein khác kích thước ở Cơ chế 2 và khi đo `Prot-Shuf`.

### 2.4. Bán kính cầu mở $`r_0 = 0.50`$ và hệ số làm mượt `EMA = 0.995` (Yêu cầu cài đặt #4 & #5)

- **Bán kính chuyển tiếp** ($`r_0 = 0.50`$): Với $`s^{(0)} = 6.0`$, độ dốc tại tâm cầu $`s^{(0)} / r_0 = 12.0`$ giúp giảm `-51%` phương sai logit OOD ở vùng đặc trưng nhỏ so với mức $`r_0 = 0.35`$, trong khi các cặp tương tác thật tại $`\lVert\mathbf{z}\rVert_2 = 2.5`$ vẫn đạt chuẩn cầu `0.981`. Yêu cầu khai báo tường minh `R0: 0.50` trong tệp cấu hình YAML.
- **Điều chỉnh `EMA` từ `0.999` về `0.995`:** Giá trị `EMA = 0.999` tạo độ trễ cửa sổ `95%` tới `10` epoch trên tập cỡ vừa như `BioSNAP`. Khóa **`EMA = 0.995`** đưa chân trời trung bình về `200` bước cập nhật (~`2` epoch trên `BioSNAP Random`), giúp mô hình đánh giá bám kịp quá trình hội tụ trên cả `BioSNAP` lẫn `BindingDB`.

---

## 3. Kiểm Toán Cơ Chế 2 (Phạt Ghép Lệch Cặp) & Khóa Hệ Số Bản Lề `2.0`

1. **Tách đạo hàm tuyệt đối trên trục phân loại:** Trục $`\hat{\mathbf{w}}_{\text{det}} = \mathrm{normalize}(\mathrm{stopgrad}(\mathbf{w}), \varepsilon = 10^{-6})`$ bảo đảm số hạng phạt ghép lệch cặp có đạo hàm bằng `0` tuyệt đối lên `head.w`, `raw_s` và `raw_b0`.
2. **Nâng hệ số bản lề xác suất gắn từ `1.0` lên `2.0` (Yêu cầu cài đặt #6):** Ở các epoch đầu, hàm `BCE` có xu hướng kéo xác suất gắn $`\gamma`$ tăng nhanh để giảm sai số phân lớp. Để cân bằng lực gradient dưới tốc độ học đồng nhất `LR = 5e-5`, hệ số trên bản lề $`\mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2`$ được nâng và khóa ở mức **`2.0`** (giữ nguyên $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1, t / 3)`$):

```math
\mathcal{L}_{\text{null}} = \frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \mathrm{ReLU}(c_{\text{cf},i} + 0.05)^2 + 2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big)
```

Do bản lề một phía có đạo hàm bằng `0` đồng nhất ngay khi $`\bar{\gamma}_{\text{cf},i} \le 0.25`$, hệ số `2.0` giúp đưa xác suất gắn của cặp ghép lệch về ngưỡng an toàn nhanh hơn mà không bao giờ gây ép lố xuống quá thấp.

---

## 4. Bảng Tổng Hợp 6 Yêu Cầu Cài Đặt Bắt Buộc Trước Khi Huấn Luyện

| # | Hạng mục khóa cứng | Quy cách cài đặt bắt buộc | Tính chất được bảo chứng |
|---:|---|---|---|
| **1** | **Tách vai trò `(K, V)`** | Trừ trung bình kênh + chuẩn hóa lên $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ cho `4` nhánh; giữ nguyên `K` dọc chuỗi; chỉ trừ trung bình chuỗi `2` lượt `fp32` trên `V` | Giữ dấu ấn họ protein trên `K`; đảm bảo $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ (dư dưới `1e-7`) để xóa chú ý nền |
| **2** | **Khởi tạo nghịch đảo `_inv4`** | Dùng `_inv4(p) = 0.25 * log(p / (1 - p))` cho $`\beta_h \in [6, 12]`$ và $`\mu_h \in [0.08, 0.15]`$ | Đạo hàm Bước 0 đạt `[0.281, 0.462]`, tham số di chuyển mượt dưới `LR = 5e-5` |
| **3** | **Tính động** $`L_b`$ **trong `interact()`** | Tính `L_b = pmask.sum(1).clamp(min=1)` ngay trong `interact()`, không lưu cache trên `self` | $`\bar{\gamma}^{(0)} = 0.4003`$ bất biến độ dài; an toàn `100%` khi hoán vị protein ở $`\mathcal{L}_{\text{null}}`$ và `Prot-Shuf` |
| **4** | **Khai báo `R0 = 0.50`** | Đặt `R0: 0.50` trong cấu hình YAML và truyền trực tiếp vào `UnitBallClassifier` | Độ dốc tâm cầu `12.0`, giảm `-51%` phương sai nhiễu OOD và giữ chuẩn cầu `0.981` cho cặp gắn thật |
| **5** | **Khóa `EMA = 0.995`** | Đặt `EMA: 0.995` thống nhất cho cả cấu hình `Random` và `Cluster` | Cửa sổ làm mượt `200` bước, không bị trễ pha trên tập vừa và lớn |
| **6** | **Bản lề `2.0` & `DataLoader` chuẩn** | Đặt trọng số `2.0` cho $`\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$; huấn luyện bằng `DataLoader` xáo trộn tiêu chuẩn | Cân bằng lực đẩy về trạng thái dung môi mà không ép lố; quy trình huấn luyện công bằng `100%` với `DrugBAN` |
