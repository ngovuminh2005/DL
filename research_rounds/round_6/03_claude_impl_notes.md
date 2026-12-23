# Ghi Chú Cài Đặt & Kiểm Định `EquiBAN`

**Tệp nguồn & cấu hình:** `equiban_v6.py` (`228` dòng), `configs/EquiBAN_v6.yaml`, `configs/EquiBAN_v6_cluster.yaml`, và nhánh tích hợp trong `main.py`.

**Đối chiếu chuẩn:** So sánh trực tiếp với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) ở trạng thái hoàn toàn độc lập, tối giản và công bằng về ngân sách tham số lẫn quy trình dữ liệu.

---

## 1. Kiểm Kê Kiến Trúc, Tham Số & Bộ Tối Ưu Hóa

Toàn bộ kiến trúc, bộ huấn luyện, chuẩn đoán nội tại và probe hoán vị của **`EquiBAN`** gói gọn trong **`228` dòng** mã nguồn sạch tại `equiban_v6.py`, không dùng bất kỳ tầng `BatchNorm` hay buffer lưu trữ thống kê nào:

| Khối mô-đun | Chi tiết cài đặt trong `equiban_v6.py` | Số tham số | `BatchNorm` | Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNN`** | Bộ mã hóa đồ thị nguyên tử (Pre-LN MPNN + Geodesic Self-Attention + FFN) | `309,800` | `0` | `0` |
| **`EquiProteinESM`** | Nhúng `ESM-2 (35M)` đóng băng qua tham chiếu ngoài + `Conv1d(480 -> 128, k=1)` + `3` khối dilated `Conv1d` | `309,696` | `0` | `0` |
| **`GrandCanonicalBAN`** | `4` ma trận chiếu không bias `128 -> 512` (`262,144`) + `8` `raw_beta` + `8` `raw_mu` | `262,160` | `0` | `0` |
| **`UnitBallClassifier`** | `fc1(512 -> 256)` & `fc2(256 -> 128)` không bias (`163,840`) + `w` (`128`) + `raw_s` (`1`) + `raw_b0` (`1`) | `163,970` | `0` | `0` |
| **Tổng cộng (`EquiBAN`)** | **Nhẹ hơn `-2.4%` so với `DrugBAN` gốc (`1,071,366` tham số, `10` BN, `30` buffer)** | **`1,045,626`** | **`0`** | **`0`** |

- **Bộ tối ưu hóa đồng nhất `2` nhóm `AdamW`:** Toàn bộ `77` tensor tham số huấn luyện dùng chung duy nhất tốc độ học **`1x LR = 5e-5`** (warmup `3` epoch + lịch giảm cosine, cắt chuẩn gradient `CLIP = 2.0`, `LABEL_SMOOTH = 0.0`):
  - **Nhóm `DECAY` (`26` tensor):** các ma trận trọng số bậc $\ge 2$ không thuộc danh sách ngoại lệ, dùng `WD = 0.01` (`configs/EquiBAN_v6.yaml`, `BATCH_SIZE = 64`) hoặc `WD = 0.05` (`configs/EquiBAN_v6_cluster.yaml`, `BATCH_SIZE = 32`).
  - **Nhóm `NO_DECAY` (`51` tensor, `WD = 0.0`):** toàn bộ tensor bậc $< 2$ (`LayerNorm`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_b0`) cùng các tham số cấu trúc `dist_bias`, `g_bond`, `bond_bias`.

---

## 2. Xác Nhận Đủ `6` Chốt Kiểm Toán Trong Mã Nguồn

Mọi ràng buộc giải tích và động lực học đều đã được khóa cứng trực tiếp trong `equiban_v6.py`, hai tệp YAML và `main.py`:

| # | Chốt kiểm toán | Xác minh trong mã nguồn |
|---:|---|---|
| **1** | **Nghịch đảo giải tích `_inv4`** | Hàm `_inv4(sig) = 0.25 * torch.log(sig / (1.0 - sig))` khởi tạo chính xác $\beta_h \in [6.0, 12.0] \subset (1, 20)$ và $\mu_h \in [0.08, 0.15] \subset (0, 0.65)$ theo $\sigma(4 \cdot \text{raw})$. |
| **2** | **Hình học bất đối xứng Key–Value** | `_center` căn giữa theo kênh (`dim=-1`) rồi chuẩn hóa đơn vị lên $\mathbb{S}^{63} \cap \mathbf{1}^\perp$ cho cả `4` nhánh ($\hat{\mathbf{q}}, \tilde{\mathbf{u}}, \hat{\mathbf{k}}, \tilde{\mathbf{v}}$); **chỉ** `v_check` căn giữa có mặt nạ theo chuỗi (`dim=2`) bằng `2` lượt `fp32` (không chuẩn hóa lại), còn `k_hat` giữ nguyên không căn giữa chuỗi. |
| **3** | **Tính $L_b$ bên trong `interact()`** | `L_b = pmask.sum(1).clamp(min=1)` được tính trực tiếp trong `interact()` (tuyệt đối không lưu cache trên `self`), xây dựng $\log Z_{\text{solv}} = \ln(L_b) + \beta_h \mu_h$ mở rộng dạng `[B, H, N, 1]`, bảo đảm an toàn hoán vị cho cả $\mathcal{L}_{\text{null}}$ lẫn `Prot-Shuf`. |
| **4** | **Đầu phân loại cầu mở $r_0 = 0.50$** | Khai báo tường minh `R0: 0.50` trong cả `configs/EquiBAN_v6.yaml` và `configs/EquiBAN_v6_cluster.yaml`, truyền thẳng `r0=e["R0"]` vào `UnitBallClassifier` ($s_{\max} = 8.0$, $s^{(0)} = 6.0$, độ dốc gốc $s^{(0)}/r_0 = 12.0$, $b_0$ neo quanh prior qua `set_prior`). |
| **5** | **Khóa `EMA = 0.995`** | Cấu hình đồng nhất `EMA: 0.995` (chân trời hiệu dụng `200` bước) cho cả miền `random` và `cluster`; bản sao EMA chia sẻ bảng nhúng ESM-2 đóng băng mà không sinh buffer. |
| **6** | **Neo phản thực tách đạo hàm & `DataLoader` chuẩn** | `_null_loss` tách đạo hàm trục quyết định $\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}))$ và khóa hệ số bản lề **`2.0`** trên $\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2$ ($\lambda_{\text{null}} = 0.50$, warmup `3` epoch). Trong `main.py`, `EquiBAN` chạy trên **`DataLoader` xáo trộn tiêu chuẩn** (không bộ lấy mẫu cặp, không bảng trọng số phụ trợ). |

Biểu thức hàm phạt phản thực cài đặt trong `_null_loss`:

$$
\mathcal{L}_{\text{null}} = \frac{1}{\vert\mathcal{C}\vert}\sum_{i \in \mathcal{C}}\Big(\Vert\mathbf{u}_{\text{cf},\perp,i}\Vert_2^2 + \operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2 + 2.0\,\operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big),
$$

trong đó mặt nạ $\mathcal{C}$ lọc cặp hoán vị không trùng thuốc, không trùng protein và không rơi vào tập cặp dương huấn luyện (`train_pos_keys`).

---

## 3. Kết Quả Kiểm Định Bước 0 & Smoke Test `1` Epoch

Toàn bộ các phép kiểm toán toán học ở Bước 0 (cả đầu vào tổng hợp lẫn batch thực tế) và phép chạy thử `1` epoch hoàn chỉnh đều đạt chuẩn tuyệt đối:

| Hạng mục kiểm định | Điều kiện đo | Kết quả ghi nhận | Trạng thái |
|---|---|---|---|
| **Căn giữa chuỗi `v_check` vs `k_hat`** | Chuỗi dài $L = 64$ / $L = 768$ | Dư tổng chuỗi `v_check`: **`4e-7`** (`L=64`) / **`2.4e-6`** (`L=768`); `k_hat` giữ nguyên không căn giữa (`0.8` / `2.7`) | **Đạt** |
| **Bất biến độ dài Bước 0** | Thay đổi `12x` ($L = 64 \to 768$) | $\bar{\gamma}(L=64) = \mathbf{0.394}$ vs $\bar{\gamma}(L=768) = \mathbf{0.397}$ (sai khác **`0.003`**); từng head $\gamma_h^{(0)} \in [0.31, 0.46]$ (trung bình **`0.40`**) | **Đạt** |
| **Bất biến đệm (*padding invariance*)** | So sánh chuỗi có/không đệm đuôi | Sai số lớn nhất **`4e-9`** | **Đạt** |
| **Batch thực tế `BindingDB` (Bước 0)** | Forward + backward đầy đủ | $\bar{\gamma}^{(0)} = \mathbf{0.332}$ (dải head `[0.236, 0.371]`); toàn bộ gradient hữu hạn (`finite`) | **Đạt** |
| **Tách đạo hàm $\mathcal{L}_{\text{null}}$** | Kiểm tra `.grad` của `head` từ riêng $\mathcal{L}_{\text{null}}$ | Đạo hàm lên `head.w`, `head.raw_s`, `head.raw_b0` đều chính xác là **`None`** (`0` tuyệt đối) | **Đạt** |
| **Smoke test `1` epoch `BioSNAP cluster`** | `configs/EquiBAN_v6_cluster.yaml`, `MAX_EPOCH=1` (`34s`) | `AUROC = 0.626`; tách sớm độ chiếm túi $\bar{\gamma}_{\text{pos}} = \mathbf{0.280} > \bar{\gamma}_{\text{neg}} = \mathbf{0.266}$ | **Đạt** |
| **Chuẩn hóa nhật ký `metrics_extended.json`** | Hậu kiểm JSON xuất sau `1` epoch | Xác nhận `n_params = 1045626`, đủ thống kê vật lý (`s`, `b0`, `mu_mean`, `beta_mean`, `gamma_pos`, `gamma_neg`, `z_rms`, `L_eff_frac`) và đủ `4` khóa probe hoán vị `3` seed (`probe_obs_auroc`, `drug_shuf_auroc`, `prot_shuf_auroc`, `pure_int_gain`) | **Đạt** |

---

## 4. Kết Luận Sẵn Sàng Huấn Luyện

Mã nguồn `equiban_v6.py`, bộ cấu hình `configs/EquiBAN_v6.yaml` / `configs/EquiBAN_v6_cluster.yaml` và nhánh điều phối `main.py` đã khớp `100%` với đặc tả lý thuyết và đủ `6` chốt kiểm toán: gọn **`228` dòng**, chính xác **`1,045,626` tham số** (`-2.4%` so với `DrugBAN`), `0` `BatchNorm`, `0` buffer, `1x LR = 5e-5`, `DataLoader` xáo trộn tiêu chuẩn, vượt qua trọn vẹn bài kiểm định vật lý Bước 0 và smoke test `1` epoch, sẵn sàng cho đợt huấn luyện đánh giá toàn diện trên các benchmark.
