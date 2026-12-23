# Phản Biện Độc Lập #9 — Tiền Kiểm Toán Học & Mã Nguồn Vòng 5: **EquiBAN v5**

**Tài liệu được phản biện:** [01_theorist_proposal.md](01_theorist_proposal.md) (đối chiếu từng dòng với `equiban_v2.py`, `equiban_v3.py`, `equiban_v4.py`, `configs.py`, và `main.py`).

## Kết Luận: **CHẤP THUẬN (`GO`) — PHÊ DUYỆT KIẾN TRÚC VÔ ĐIỀU KIỆN + KHÓA CHẶT `6` ĐIỂM CÀI ĐẶT CHÍNH XÁC (`1,050,211` THAM SỐ $\le 1.08\text{M}$, `0` `BatchNorm`, `0` BUFFER, ĐỒNG NHẤT `1x LR = 5e-5`)**

Toàn bộ thiết kế **`EquiBAN v5`** vượt qua kiểm toán tiền cài đặt ở mức phê duyệt kiến trúc vô điều kiện (**không yêu cầu sửa đổi phương trình hay ngân sách tham số**): tổng tham số **`1,050,211` $\le 1,080,000$** (dư `29,789` tham số), **`0` `BatchNorm`**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`1x LR = 5e-5`**, biên dự phòng trần chuẩn Frobenius ở Bước 0 trải rộng từ **$+20.2\sigma$ đến $+107.3\sigma$** (không cắt cụt khởi tạo), nhiệt động lực học Langmuir Bước 0 đạt $\gamma_h^{(0)} \in [0.2871, 0.4265]$ với trung bình $\bar{\gamma}^{(0)} = 0.3604$ so với `GAMMA_REF = 0.33` (độ lệch logit chỉ **`+0.076`**), và toàn bộ đạo hàm hàm mục tiêu ($\mathcal{L}_{\text{con}}^{(5)}$, $\mathcal{L}_{\text{null}}^{(5)}$ tách đạo hàm) đều chính xác. Điều kiện duy nhất trước khi huấn luyện là **khóa cứng `6` chốt cài đặt** ở Mục 2 để triệt tiêu các lỗi copy-paste âm thầm từ `v2`/`v4`.

---

## 1. Xác Minh Từng Mô-đun, Hình Dạng Lớp Tuyến Tính & Biên Dự Phòng Frobenius Bước 0

### 1.1. Bảng Kiểm Toán Chi Tiết Các Lớp Tuyến Tính Trong `EquiDrugGNNv5` (`309,928` tham số)

Mọi lớp tuyến tính trong `inp` và `3` khối `EquiBlockV2` đều áp trần chuẩn Frobenius theo đúng kỳ vọng khởi tạo đều PyTorch $C = 1.25\sqrt{d_{\text{out}}/3}$ (`8.1650` cho $d_{\text{out}}=128$ và `12.2474` cho `qkv` $d_{\text{out}}=288$):

| Lớp tuyến tính (`EquiDrugGNNv5`) | Kích thước ($d_{\text{in}} \to d_{\text{out}}$) | `bias` | Số khối | Chuẩn Bước 0 | Trần Frobenius $C$ | Biên dự phòng Bước 0 |
|---|---|---|---:|---:|---:|---:|
| `inp` | `80 -> 128` | `True` | `1x` | `6.5320` | **`8.1650`** | **$+56.6\sigma$** |
| `W_bond` | `128 -> 128` | `False` | `3x` | `6.5320` | **`8.1650`** | **$+71.6\sigma$** |
| `qkv` | `128 -> 288` | `False` | `3x` | `9.7980` | **`12.2474`** | **$+107.3\sigma$** |
| `proj` | `96 -> 128` | `False` | `3x` | `6.5320` | **`8.1650`** | **$+62.0\sigma$** |
| `ffn[0]` & `ffn[3]` | `128 -> 128` (cả hai) | `True` | `3x` | `6.5320` | **`8.1650`** | **$+71.6\sigma$** |

- **Cổng neo hóa học bậc 0 (`0-hop`)**: $\boldsymbol{\alpha}_d = 0.75\,\sigma(2\,\text{raw}_{g_{\text{loc}}})$ khởi tạo tại `0.45` cho tỷ trọng năng lượng hóa học Bước 0 chính xác **`83.16%`** và sàn cứng **$\ge 64.00\%$** xuyên suốt `100` epoch.

### 1.2. Tổng Hợp Xác Minh `4` Mô-đun Kiến Trúc (`1,050,211` tham số)

| Khối kiến trúc | Tham số | `BN` / Buffer | Các đại lượng giải tích & biên dự phòng Bước 0 đã xác minh |
|---|---:|---:|---|
| **`EquiDrugGNNv5`** | **`309,928`** | `0` / `0` | `5` nhóm lớp $d_{\text{out}}=128$ (`inp`, `W_bond`, `proj`, `ffn[0]`, `ffn[3]`) chặn tại `8.1650` ($+56.6\sigma$ đến $+71.6\sigma$); `qkv` (`128 -> 288`) chặn tại `12.2474` ($+107.3\sigma$); năng lượng `0-hop` Bước 0 **`83.16%`**, sàn cứng **$\ge 64.00\%$**. |
| **`EquiProteinESMv5`** | **`309,696`** | `0` / `0` | `conv_cap = 16.80` (dư **$+20.24\sigma$** trên chuẩn Kaiming `16.0000`); $\boldsymbol{\alpha} = 0.55\,\sigma(2\,\text{raw}_\alpha)$ khởi tạo `0.35` $\to$ năng lượng CNN Bước 0 **`10.91%`**, trần cứng **$\le 23.22\%$**, bảo đảm `anchor_cos >= 0.8762`. |
| **`EquiPocketBANv5`** | **`266,616`** | `0` / `0` | $C_{\text{ban}} = 28.28427$ (`28.2843`, dư **$+90.5\sigma$** trên `22.6274`); `soft_ball(c=8.0)` cho $\Vert\tilde{\mathbf{q}}^{(0)}\Vert_2 = \mathbf{0.9420}$, $\Vert\check{\mathbf{k}}^{(0)}\Vert_2 \approx \mathbf{0.863}$; $\mu_h = 0.60\,\sigma(6\,\text{raw}_{\mu,h})$ (`linspace 0.08..0.14`), $\beta_h$ (`linspace 7..13`); `site_fc1(128->32)` + `site_ln(32)` + `site_fc2(32->8)` bảo vệ bởi khóa `"site_fc"` trong `NO_DECAY_KEYS_V5`; Langmuir Bước 0 đạt $\gamma_h^{(0)} \in [\mathbf{0.2871}, \mathbf{0.4265}]$, trung bình $\bar{\gamma}^{(0)} = \mathbf{0.3604}$. |
| **`EquiCalibratedHeadv5`** | **`163,971`** | `0` / `0` | Giữ nguyên cấu trúc chặn chuẩn Frobenius (`fc1`/`fc2`) và quả cầu mở $r_0 = 0.60$; đồng bộ `GAMMA_REF = 0.33` cho độ lệch logit Bước 0 bằng $2.5\times(0.3604 - 0.33) = \mathbf{+0.076}$; đạo hàm $\mathcal{L}_{\text{con}}^{(5)}$ và $\mathcal{L}_{\text{null}}^{(5)}$ đã xác minh chính xác. |
| **TỔNG CỘNG** | **`1,050,211`** | **`0` / `0`** | **$\le 1,080,000$ (dư `29,789` tham số), đồng nhất `1x LR = 5e-5`, `2` nhóm `AdamW`.** |

---

## 2. Danh Mục `6` Chốt Cài Đặt Bắt Buộc (*Mandatory Implementation Lock-Ins*)

Sáu chốt sau bắt buộc thực thi đúng từng chi tiết trong `equiban_v5.py`, `main.py`, và các tệp YAML để loại trừ mọi lỗi kế thừa/copy-paste âm thầm:

| # | Phạm vi áp dụng | Rủi ro lỗi âm thầm nếu sơ suất | Yêu cầu khóa cứng bắt buộc |
|---|---|---|---|
| **1** | `EquiDrugGNNv5` | Kế thừa nhầm `EquiDrugGNNv4` hoặc tự viết lại FFN làm rơi mất một lớp `Dropout` trong `EquiBlockV2` hay gãy thuộc tính log `g_loc` | Kế thừa trực tiếp **`EquiDrugGNNv2`** (không kế thừa `v4`); áp `_capped_linear` cho `inp` và đủ **`5` lớp tuyến tính** trong mỗi `EquiBlockV2`, **giữ nguyên cả `2` lớp dropout của FFN (`ffn[2]` và `ffn[4]`)**; gắn alias `@property g_loc -> alpha_d`. |
| **2** | `EquiPocketBANv5` (`last_pi_eff_frac`) | Tái dùng công thức 2 chiều `[B, L]` từ `v4` cho tensor `log_pi` 3 chiều `[B, H, L]` gây sai trục chuẩn hóa entropy/tỷ lệ túi gắn | Tính tường minh trên lưới 3 chiều `[B, H, L]`: `ent_pi = -where(pmask[:, None, :], pi * log_pi, 0).sum(-1)` và `last_pi_eff_frac = (ent_pi.exp() / L_b[:, None]).mean(-1)`. |
| **3** | `build_purity_tables_v5` & `EquiBANv5Trainer._weights` | Chỉ nâng sàn `0.40` trong bảng tra cứu nhưng quên ghi đè `_weights` của trainer `v4` (vẫn dùng sàn cũ `0.25`), làm lệch trọng số hoặc phá vỡ bảo toàn prior | Đồng bộ sàn độ thuần **`0.40`** ở **cả hai nơi**: `build_purity_tables_v5` (`0.40 + 0.60 * sqrt(...)`) **và** phương thức ghi đè `EquiBANv5Trainer._weights`, đảm bảo chính xác $\mathbb{E}[w \mid y=1] = \mathbb{E}[w \mid y=0] = 1$. |
| **4** | `EquiPocketBANv5`, `_null_loss_v5`, `_perm_probe` | Quên căn giữa $\check{\mathbf{k}}$ ở `fp32` 2 lượt, thiếu trần Frobenius trên `W_q/W_k/W_u/W_v`, hoặc quên hoán vị `log_pi[pi]` đồng bộ trong phép thử phản thực | Khóa trần Frobenius **`28.28427125`** trên `W_q, W_k, W_u, W_v` + `soft_ball(c=8.0)` + **căn giữa theo chuỗi 2 lượt ở `fp32` có mặt nạ cho cả `k_check` và `v_check`**; đồng thời **hoán vị đồng bộ cả bộ tứ `(k_check[pi], v_check[pi], log_pi[pi], pmask[pi])`** trong cả `_null_loss_v5` lẫn `_perm_probe`. |
| **5** | `main.py` | Điều kiện chọn sampler chỉ kiểm tra cờ `v3`/`v4` khiến `v5` vô tình bỏ qua `ContrastPairedSampler` | Cập nhật điều kiện bảo vệ kích hoạt `ContrastPairedSampler` trong `main.py` để bao gồm tường minh **`is_v5`**. |
| **6** | Các tệp cấu hình YAML `v5` | Dựa vào giá trị mặc định của `configs.py` (`v4`) gây trôi ngầm siêu tham số | Khai báo **tường minh toàn bộ `8` giá trị `v5`** trong YAML: `EMA=0.996`, `SITE_TAU=2.5`, `CONV_CAP=16.80`, `ALPHA_MAX=0.55`, `ALPHA_INIT=0.35`, `CONTRA_LAMBDA=0.15`, `NULL_LAMBDA=0.35`, `GAMMA_REF=0.33`. |

> **Điều kiện giải ngân sang lập trình**: Triển khai ngay `equiban_v5.py`, cập nhật `configs.py` / `main.py` / bộ cấu hình YAML với đầy đủ **`6` chốt cài đặt** trên, vượt qua kiểm định số liệu Bước 0 (`1,050,211` tham số, `0` BN, `0` buffer, toàn bộ biên Frobenius & nhiệt động lực học khớp Bảng 1.1–1.2) trước khi chạy thực nghiệm chính thức Vòng 5.
