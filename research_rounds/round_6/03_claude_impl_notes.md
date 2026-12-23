# Ghi Chú Cài Đặt Và Kiểm Định Đơn Vị Cho `EquiBAN`

**Phạm vi cài đặt:** Mô-đun kiến trúc `EquiBAN` (`228` dòng mã PyTorch thuần), hai tệp cấu hình huấn luyện (`Random` & `Cluster`) và luồng điều phối đánh giá chuẩn.

**Quy chuẩn đối chiếu:** So sánh trực tiếp, độc lập và đồng nhất quy trình dữ liệu với mô hình nền tảng **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023).

---

## 1. Kiểm Kê Kiến Trúc, Ngân Sách Tham Số Và Bộ Tối Ưu Hóa

Toàn bộ bốn mô-đun kiến trúc, hàm phạt ghép lệch cặp nội batch, bộ trích xuất biến nội tại và phép đo hoán vị kháng đường tắt của **`EquiBAN`** được cài đặt gọn trong **`228` dòng** mã nguồn sạch, hoàn toàn không dùng `BatchNorm` hay bất kỳ buffer lưu thống kê nào:

| Mô-đun cài đặt | Cấu phần chi tiết | Số tham số | `BatchNorm` | Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNN`** | Mã hóa đồ thị thuốc `80 -> 128` + `3` khối Pre-LN (4-bond MPNN + tự chú ý khoảng cách + FFN) | `309,800` | `0` | `0` |
| **`EquiProteinESM`** | Tham chiếu ngoài `ESM-2 (35M)` đóng băng (`FrozenTableRef`) + `Conv1d(480 -> 128, k = 1)` + `3` khối dilated `Conv1d` | `309,696` | `0` | `0` |
| **`GrandCanonicalBAN`** | `4` ma trận chiếu không bias `128 -> 512` (`262,144`) + `8` tham số `raw_beta` + `8` tham số `raw_mu` | `262,160` | `0` | `0` |
| **`UnitBallClassifier`** | `fc1(512 -> 256)` & `fc2(256 -> 128)` không bias (`163,840`) + `w` (`128`) + `raw_s` (`1`) + `raw_b0` (`1`) | `163,970` | `0` | `0` |
| **Tổng cộng (`EquiBAN`)** | **Nhẹ hơn `-2.4%` so với `DrugBAN` gốc (`1,071,366` tham số, `10` BN, `30` buffers)** | **`1,045,626`** | **`0`** | **`0`** |

- **Bộ tối ưu hóa `AdamW` `2` nhóm đồng nhất tốc độ học:** Toàn bộ `77` tensor tham số huấn luyện dùng chung một tốc độ học **`LR = 5e-5`** (tăng ấm tuyến tính `3` epoch + lịch giảm cosine, cắt chuẩn gradient `CLIP = 2.0`, `LABEL_SMOOTH = 0.0`):
  - **Nhóm `DECAY` (`1,038,336` tham số / `26` tensor):** các ma trận trọng số có số chiều từ `2` trở lên không nằm trong danh sách ngoại lệ, dùng `WD = 0.01` ở cấu hình `Random` (`BATCH_SIZE = 64`) và `WD = 0.05` ở cấu hình `Cluster` (`BATCH_SIZE = 32`).
  - **Nhóm `NO_DECAY` (`7,290` tham số / `51` tensor, `WD = 0.0`):** toàn bộ tensor có `ndim < 2` (`LayerNorm`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_b0`) cùng các tham số cấu trúc đồ thị `dist_bias`, `g_bond`, `bond_bias`.

---

## 2. Xác Nhận 6 Yêu Cầu Kiểm Toán Toán Học Trong Mã Nguồn

Cả `6` yêu cầu từ bản thẩm định lý thuyết ([02_critic_theory_review.md](02_critic_theory_review.md)) đều đã được kiểm chứng trực tiếp trong mã nguồn:

| # | Yêu cầu kỹ thuật | Cách cài đặt và xác minh thực tế |
|---:|---|---|
| **1** | **Khởi tạo nghịch đảo `_inv4`** | Hàm `_inv4(sig) = 0.25 * torch.log(sig / (1.0 - sig))` đặt chính xác $`\beta_h^{(0)} \in [6.0, 12.0] \subset (1, 20)`$ và $`\mu_h^{(0)} \in [0.08, 0.15] \subset (0, 0.65)`$ khớp với hàm kích hoạt $`\sigma(4x)`$. |
| **2** | **Tách vai trò khóa `K` và giá trị `V`** | Hàm `_center` trừ trung bình kênh (`dim = -1`) rồi chuẩn hóa đơn vị lên $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ cho cả `4` nhánh; khóa `k_hat` được giữ nguyên dọc theo chuỗi, trong khi `v_check` trừ trung bình có mặt nạ theo chiều chuỗi (`dim = 2`) bằng `2` lượt `fp32` mà không chuẩn hóa lại. |
| **3** | **Tính động** $`L_b`$ **trong `interact()`** | `L_b = pmask.sum(1).clamp(min=1)` được tính trực tiếp từ mặt nạ protein ngay trong `interact()` (không lưu tạm trên `self`), tạo $`\log Z_{\text{solv}} = \ln(L_b) + \beta_h \mu_h`$ dạng `[B, H, N, 1]`, đảm bảo an toàn tuyệt đối khi tráo protein. |
| **4** | **Cầu đơn vị mở** ($`r_0 = 0.50`$) | Khai báo `R0: 0.50` trong cả hai tệp YAML và truyền thẳng vào `UnitBallClassifier` ($`s_{\max} = 8.0`$, $`s^{(0)} = 6.0`$, độ dốc tại gốc $`s^{(0)} / r_0 = 12.0`$, $`b_0`$ neo quanh tiên nghiệm nhãn huấn luyện qua `set_prior`). |
| **5** | **Khóa `EMA = 0.995`** | Đặt `EMA: 0.995` (cửa sổ hiệu dụng `200` bước) cho cả hai cấu hình; bản sao `EMA` dùng chung tham chiếu bảng `ESM-2` đóng băng mà không tạo thêm buffer. |
| **6** | **Phạt ghép lệch cặp tách đạo hàm & `DataLoader` chuẩn** | Hàm `_null_loss` tách đạo hàm trục quyết định $`\hat{\mathbf{w}}_{\text{det}} = \mathrm{normalize}(\mathrm{stopgrad}(\mathbf{w}))`$, khóa trọng số **`2.0`** cho bản lề xác suất gắn ($`\lambda_{\text{null}} = 0.50`$, tăng ấm `3` epoch), và huấn luyện trên `DataLoader` xáo trộn tiêu chuẩn. |

Công thức số hạng phạt ghép lệch cặp cài đặt chính xác trong `_null_loss`:

```math
\mathcal{L}_{\text{null}} = \frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \mathrm{ReLU}(c_{\text{cf},i} + 0.05)^2 + 2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big)
```

trong đó tập hợp lệ $`\mathcal{C}`$ loại bỏ mọi cặp trùng thuốc, trùng protein hoặc trùng với cặp tương tác dương đã biết trong tập huấn luyện (`train_pos_keys`).

---

## 3. Kết Quả Kiểm Định Bước 0 Và Chạy Thử Nghiệm (`Smoke Test`)

Toàn bộ bài kiểm tra tính chất toán học tại Bước 0 và bài chạy thử `1` epoch hoàn chỉnh đều vượt ngưỡng yêu cầu:

| Phép kiểm định | Điều kiện kiểm tra | Kết quả đo thực tế | Kết luận |
|---|---|---|---|
| **Trừ trung bình chuỗi trên `v_check` vs `k_hat`** | Chuỗi dài `L = 64` và `L = 768` | Tổng dư dọc chuỗi của `v_check`: **`4e-7`** (`L = 64`) và **`2.4e-6`** (`L = 768`); `k_hat` bảo toàn tổng khác không (`0.8` và `2.7`) | **Đạt** |
| **Bất biến độ dài chuỗi tại Bước 0** | Tăng chiều dài `12×` (`L = 64 -> 768`) | $`\bar{\gamma}(64) = 0.394`$ so với $`\bar{\gamma}(768) = 0.397`$ (chênh lệch chỉ **`0.003`**); từng đầu $`\gamma_h^{(0)} \in [0.31, 0.46]`$ (trung bình **`0.40`**) | **Đạt** |
| **Bất biến vùng đệm (*Padding Invariance*)** | So sánh cùng chuỗi khi thêm/bớt đệm đuôi | Sai số tuyệt đối lớn nhất **`4e-9`** | **Đạt** |
| **Truyền xuôi/ngược trên batch thật `BindingDB`** | Forward + backward Bước 0 | $`\bar{\gamma}^{(0)} = 0.332`$ (dải từng đầu `[0.236, 0.371]`); `100%` gradient hữu hạn | **Đạt** |
| **Tách đạo hàm của** $`\mathcal{L}_{\text{null}}`$ **lên đầu phân loại** | Lan truyền ngược riêng từ $`\mathcal{L}_{\text{null}}`$ | Thuộc tính `.grad` của `head.w`, `head.raw_s`, `head.raw_b0` đều bằng **`None`** (`0` tuyệt đối) | **Đạt** |
| **Chạy thử `1` epoch trên `BioSNAP Cluster`** | Cấu hình `Cluster`, `MAX_EPOCH = 1` (`34s`) | Đạt `AUROC = 0.626`; xác suất gắn trung bình $`\bar{\gamma}_{\text{pos}} = 0.280 \gt \bar{\gamma}_{\text{neg}} = 0.266`$ | **Đạt** |
| **Xuất nhật ký kiểm toán `metrics_extended.json`** | Kiểm tra tệp đầu ra sau `1` epoch | Ghi đủ `n_params = 1045626`, các biến nội tại (`s`, `b0`, `mu_mean`, `beta_mean`, `gamma_pos`, `gamma_neg`, `z_rms`, `L_eff_frac`) và `4` chỉ số hoán vị `3` seed | **Đạt** |

---

## 4. Kết Luận Sẵn Sàng Thực Nghiệm

Mã nguồn `EquiBAN` (`228` dòng, `1,045,626` tham số huấn luyện, `0` `BatchNorm`, `0` buffer, `LR = 5e-5`) đã thỏa mãn trọn vẹn đặc tả lý thuyết và cả `6` yêu cầu kiểm toán số học, sẵn sàng cho toàn bộ các đợt thực nghiệm đối chiếu trên bốn benchmark chuẩn, kiểm chứng nhân quả khớp backbone và đánh giá ngoại suy tách thực thể.
