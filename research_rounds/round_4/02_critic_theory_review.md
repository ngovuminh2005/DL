# Phản Biện Độc Lập #7 — Tiền Kiểm Toán Học & Tối Ưu Hóa Vòng 4: **EquiBAN v4**

**Tài liệu được phản biện:** [01_theorist_proposal.md](01_theorist_proposal.md)

## Kết Luận: **CHẤP THUẬN CÓ ĐIỀU KIỆN (`CONDITIONAL GO`) — YÊU CẦU 5 ĐIỂM SỬA `+0` THAM SỐ (CHỐT CHÍNH XÁC `1,049,916` THAM SỐ ≤ 1.08M, `0` `BatchNorm`, `0` BUFFER, ĐỒNG NHẤT `1x LR = 5e-5`)**

Về nền tảng kiến trúc, `EquiBAN v4` giải đúng bản chất `4` bẫy toán học từ Vòng 1–3 trong đúng ngân sách tham số mục tiêu. Tuy nhiên, **kiểm toán giải tích và động lực học trước khi viết `equiban_v4.py`** đã kịp thời phát hiện:

- **3 lỗi động lực học khó thấy**: tê liệt đuôi sigmoid trên $`\mu_h`$; sụp đổ đỉnh 1-residue tại $`\tau_{\text{site}} = 4.0`$; khuếch đại phương sai logit OOD và đảo dấu xung đột tại $`r_0 = 0.45`$, đi kèm trọng số phạt phương sai `0.25` còn yếu trên $`\mathcal{L}_{\text{null}}^{(4)}`$.
- **4 bẫy mã nguồn khó phát hiện**: thiếu khởi tạo Kaiming tường minh cho tích chập; dropout sai trục residue; lưu $`\mathbf{w}_{\text{anc}}^{(0)}`$ làm lệch thiết bị/tạo buffer; và thiếu kiểm định hoán vị `3` seed đồng bộ `log_pi` ngay trong `_final_metrics`.

Cần hoàn tất **5 điểm sửa `+0` tham số** dưới đây trước khi lập trình. Tổng ngân sách giữ nguyên **`1,049,916` tham số**, và sau đó có thể chuyển sang cài đặt `equiban_v4.py`.

---

## 1. Chi Tiết 5 Điểm Sửa Bắt Buộc (`+0` Tham Số)

### 1.1. Sửa #1 — Tê Liệt Đuôi Sigmoid Trên $`\mu_h`$ (`mu` Sigmoid-Tail Paralysis)

- **Lỗi động lực học phát hiện được**: Công thức tham số hóa ban đầu $`\mu_h = 0.04 + 0.56\,\sigma(4\,\text{raw}_{\mu,h})`$ tại điểm khởi tạo $`\mu_1^{(0)} = 0.05`$ ép chặt đầu ra sigmoid về đuôi bão hòa $`\sigma_1 = 0.01786`$ (`~0.0179`), kéo đạo hàm xuống chỉ còn:

```math
\frac{\partial \mu_1}{\partial \text{raw}_{\mu,1}} = 4 \times 0.56 \times \sigma_1(1 - \sigma_1) = 0.0393,
```

chậm hơn **`14x`** so với vùng tuyến tính giữa. Với tốc độ học đồng nhất `1x LR = 5e-5`, $`\mu_1`$ không đủ quỹ đạo dịch chuyển để vươn tới ngưỡng tách bể `0.175` trong trọn `100` epoch trên `BioSNAP`.
- **Cách sửa (`+0` tham số)**: Đổi sang tham số hóa không dịch sàn với độ dốc `8` và trần cứng `0.48`, giữ nguyên chính xác vector khởi tạo $`\mu_h^{(0)} = \mathrm{linspace}(0.05, 0.09, 8)`$:

```math
\mu_h = 0.48\,\sigma(8\,\text{raw}_{\mu,h}) \in (0, 0.48), \qquad \text{raw}_{\mu,h}^{(0)} = 0.125\,\ln\!\left(\frac{\mu_h^{(0)}}{0.48 - \mu_h^{(0)}}\right).
```

- **Đảm bảo giải tích**: Giữ nguyên vẹn độ chiếm dụng Bước 0 $`\bar{\gamma}^{(0)} = \mathbf{0.3636}`$, đồng thời tăng độ cơ động Bước 0 lên **`9.1x`** (vươn tới $`\mu = 0.24`$ chỉ sau `10–15` epoch) trong khi trần cứng `0.48` chặn hoàn toàn sụp đổ bể dung môi kiểu Vòng 2.

---

### 1.2. Sửa #2 — Sụp Đổ Đỉnh 1-Residue Ở `site_tau = 4.0` & Khởi Tạo Tường Minh Chiếu Cầu Mềm

- **Lỗi động lực học phát hiện được**: Tại chiều dài đặc trưng $`L = 400`$, hệ số sắc nét `site_tau = 4.0` trong $`\log\pi^{\text{site}}`$ cho phép một residue đơn lẻ chiếm đoạt tới **`86.4%`** toàn bộ khối lượng xác suất $`\pi^{\text{site}}`$ ($`L_{\text{eff}} = 3.36\text{ aa}`$), gây **sụp đổ hạng `1`** (*rank-1 spike collapse*) trước khi mô hình kịp định vị vùng túi gắn sinh học.
- **Cách sửa (`+0` tham số)**:
  1. Khóa **`site_tau = 3.0`**: giới hạn tối đa `1` residue chỉ còn **`47.3%`**, trong khi một túi gắn thực gồm `20` residue vẫn giữ trọn **`95.0%`** khối lượng xác suất với tỷ lệ độ dài hữu hiệu $`L_{\text{eff}}/L = \mathbf{7.1\%}`$.
  2. Khởi tạo tường minh $`\mathcal{N}(0, 1/\sqrt{128})`$ cho cả 4 ma trận chiếu $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$: đảm bảo chuẩn Chiếu Cầu Mềm $`\mathcal{B}_8`$ ở Bước 0 đạt chính xác **`0.7043`** ($`\lVert\check{\mathbf{v}}\rVert_2 = \mathbf{0.6493}`$), và dưới `WD = 0.05` qua `100` epoch biên độ trọng số co êm theo hệ số **`0.9424`** với chuẩn Jacobian xuyên tâm bị chặn chặt ≤ 1/8.

---

### 1.3. Sửa #3 — Phương Sai Logit OOD & Đảo Dấu Xung Đột Ở `r_0 = 0.45`

- **Lỗi động lực học phát hiện được**: Bán kính quả cầu $`r_0 = 0.45`$ tạo độ dốc tại gốc quá gắt (`12.22–16.67`). Trên miền ngoài phân bố (`OOD`), ngay tại biên độ nhiễu nhỏ $`z_{\text{rms}} = 0.35`$, logit đã dao động tới **`4.30`**, đồng thời làm xuất hiện đảo dấu gradient cho các cặp xung đột (*clash*) ở vùng $`\bar{\gamma}`$ thấp.
- **Cách sửa (`+0` tham số)**: Nâng và khóa **`r_0 = 0.60`** trong $`\mathbf{u}_b = \mathbf{z}_b / \sqrt{0.60^2 + \lVert\mathbf{z}_b\rVert_2^2}`$.
- **Đảm bảo giải tích**: Giảm độ dốc tại gốc về vùng ổn định **`9.17–12.50`**, cắt **`-44%`** phương sai logit OOD ở vùng $`z`$ nhỏ, đồng thời vẫn bảo toàn trọn vẹn biên độ logit trên các cặp tương tác thật trong khoảng **`[-7.4, +6.3]`**.

---

### 1.4. Sửa #4 — Lỗ Hổng `0.25 * Var(u_cf)` Trong Neo Tâm Không Khớp $`\mathcal{L}_{\text{null}}^{(4)}`$

- **Lỗi động lực học phát hiện được**: Phân tích phân rã phương sai cho thấy **`100%`** độ rò rỉ AUROC trên các phép thử hoán vị đơn phương thức (`Drug-Shuf`, `Prot-Shuf`) đi qua thành phần tán xạ $`\mathrm{Var}_{\mathcal{C}}(\mathbf{u}_{\text{cf}})`$. Hệ số phạt `0.25 * Var` trong đề xuất gốc yếu hơn tín hiệu `BCE` tới **`32.5x`**, không đủ mạnh để chặn rò rỉ shortcut.
- **Cách sửa (`+0` tham số)**: Thay tổ hợp lệch bằng **tổng sai lệch–phương sai chính xác** (đặt đồng trọng số **`1.0`** cho cả bình phương kỳ vọng lẫn tổng phương sai từng chiều):

```math
\ell_u = \mathbb{E}_{\mathcal{C}}\!\big[\lVert\mathbf{u}_{\text{cf}}\rVert_2^2\big] \equiv \lVert\bar{\mathbf{u}}_{\text{cf}}\rVert_2^2 + \sum_{d=1}^{128}\mathrm{Var}_{\mathcal{C}}(u_{\text{cf},d}),
```

đưa thẳng vào hàm phạt không khớp đơn điệu:

```math
\mathcal{L}_{\text{null}}^{(4)} = \ell_u + \mathbb{E}_{\mathcal{C}}\!\big[\mathrm{ReLU}(c_{\text{cf}})^2\big] + 2.0\,\mathbb{E}_{\mathcal{C}}\!\big[\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.22)^2\big],
```

đồng thời khôi phục đầy đủ điều kiện loại va chạm thuốc **`(did != did[pi])`** trong mặt nạ mẫu phản thực `m_cf`.

---

### 1.5. Sửa #5 — Siết Trần CNN Protein & Bịt Kín 4 Bẫy Mã Nguồn Âm Thầm

Khóa đồng thời trần chuẩn tích chập và `4` quy chuẩn cài đặt bắt buộc trước khi sinh `equiban_v4.py`:

1. **Siết `c_conv = 18.0` + khởi tạo Kaiming tường minh (`Bẫy mã nguồn #1`)**: Hạ trần chuẩn Frobenius từ `20.0` xuống **`18.0`** (`1.125x` mốc Kaiming `16.0`, cắt **`-24%`** phương sai trường hợp xấu nhất qua 3 khối tích chập), kết hợp khởi tạo tường minh `kaiming_normal_(conv.weight, mode='fan_in', nonlinearity='relu')` và `zeros_(conv.bias)` — đạt đúng cân bằng Epoch 0 **`49% / 51%`** giữa nhánh neo ESM và nhánh CNN với độ tương đồng cosin **`0.700`**.
2. **Whole-residue inverted token dropout `[B, L, 1]` (`Bẫy mã nguồn #2`)**: Áp mặt nạ rơi trọn từng vị trí residue dạng `[B, L, 1]` kèm hệ số bù nghịch đảo thay cho dropout từng tọa độ, bảo toàn cấu trúc hình học không gian con ESM-2.
3. **Lưu** $`\mathbf{w}_{\text{anc}}^{(0)}`$ **qua `FrozenTableRef` lazy-device (`Bẫy mã nguồn #3`)**: Giữ bản sao khởi tạo dùng cho giám sát `esm_drift_cos` bên ngoài `state_dict` (`0` buffer) và tự động đồng bộ thiết bị khi chạy, chặn lỗi sập lệch `CPU/CUDA`.
4. **Tích hợp sẵn probe hoán vị `3` seed trong `_final_metrics` (`Bẫy mã nguồn #4`)**: Đo tự động `drug_shuf_auroc`, `prot_shuf_auroc`, và `pure_int_gain` khi kết thúc đánh giá test, bắt buộc **hoán vị đồng bộ `log_pi[pi]`** đi kèm `(k[pi], vc[pi], pmask[pi])` để tránh đo sai túi gắn chéo protein.

---

## 2. Bảng Tổng Hợp 5 Điểm Sửa Bắt Buộc (`+0` Tham Số)

| # | Khối bị ảnh hưởng | Lỗi phát hiện trước khi viết mã | Điểm sửa bắt buộc cho `equiban_v4.py` | Thay đổi tham số |
|---|---|---|---|---:|
| **#1** | `EquiPocketBANv4` ($`\mu_h`$) | Đuôi sigmoid $`\sigma_1 = 0.0179`$ ($`\partial\mu_1/\partial\text{raw} = 0.0393`$, chậm `14x`), không chạm `0.175` trong `100` ep | $`\mu_h = 0.48\,\sigma(8\,\text{raw}_{\mu,h}) \in (0, 0.48)`$ ở cùng $`\mu_h^{(0)} = \mathrm{linspace}(0.05, 0.09, 8)`$ (`9.1x` cơ động Bước 0, giữ $`\bar{\gamma}^{(0)} = 0.3636`$, trần cứng `0.48`) | `+0` |
| **#2** | `EquiPocketBANv4` ($`\pi^{\text{site}}, \mathbf{W}`$) | `site_tau = 4.0` cho 1 residue chiếm `86.4%` ($`L_{\text{eff}} = 3.36`$, sụp đổ hạng `1`) | Khóa `site_tau = 3.0` (`1` residue ≤ 47.3%, túi `20-aa` giữ `95.0%`, $`L_{\text{eff}}/L = 7.1\%`$) + khởi tạo tường minh $`\mathcal{N}(0, 1/\sqrt{128})`$ trên $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$ | `+0` |
| **#3** | `EquiCalibratedHeadv4` ($`r_0`$) | $`r_0 = 0.45`$ có độ dốc `12.22–16.67`, dao động OOD `4.30` ở $`z_{\text{rms}}=0.35`$ & đảo dấu xung đột ở $`\bar{\gamma}`$ thấp | Khóa `r_0 = 0.60` (độ dốc `9.17–12.50`, `-44%` phương sai logit OOD vùng $`z`$ nhỏ, giữ trọn dải tương tác `[-7.4, +6.3]`) | `+0` |
| **#4** | $`\mathcal{L}_{\text{null}}^{(4)}`$ & `m_cf` | `100%` rò rỉ `Drug-Shuf`/`Prot-Shuf` đi qua $`\mathrm{Var}(\mathbf{u}_{\text{cf}})`$; `0.25*Var` yếu hơn `BCE` `32.5x` | Dùng $`\ell_u = \mathbb{E}_{\mathcal{C}}[\lVert\mathbf{u}_{\text{cf}}\rVert_2^2] \equiv \lVert\bar{\mathbf{u}}_{\text{cf}}\rVert_2^2 + \sum_d \mathrm{Var}_{\mathcal{C}}(u_{\text{cf},d})`$ (trọng số `1.0` cả hai) + khôi phục `(did != did[pi])` trong `m_cf` | `+0` |
| **#5** | `EquiProteinESMv4` & Trainer | `c_conv = 20.0` dư biên phương sai + `4` bẫy cài đặt (`init`, `dropout`, `device/buffer`, `probe`) | Siết `c_conv = 18.0` (`-24%` phương sai) + `kaiming_normal_('relu')`/`zeros_` (`49%/51%`, $`\cos = 0.700`$); dropout `[B, L, 1]`; `FrozenTableRef` lazy-device cho $`\mathbf{w}_{\text{anc}}^{(0)}`$; probe `3` seed trong `_final_metrics` hoán vị đồng bộ `log_pi[pi]` | `+0` |

---

## 3. Kiểm Kê Ngân Sách Tham Số Đã Xác Minh (`1,049,916` ≤ 1.08M)

| Khối kiến trúc | Cấu hình khóa sau Phản biện #7 | Tham số | Tỉ trọng | `BN` / Buffer |
|---|---|---:|---:|---:|
| **`EquiDrugGNNv4`** | `EquiDrugGNNv2` + nhánh tắt pharmacophore `0-hop` `raw_g_loc(128)` (`NO_DECAY`) | **`309,928`** | `29.52%` | `0` / `0` |
| **`EquiProteinESMv4`** | `FrozenTableRef` (`0` buffer, lazy-device cho $`\mathbf{w}_{\text{anc}}^{(0)}`$), dropout `[B, L, 1]`, `w_anc` chuẩn hóa hàng (`NO_DECAY`), `3` khối Dilated Conv1d `c_conv = 18.0` + `kaiming_normal_`/`zeros_`, `raw_alpha` ($`\alpha^{(0)} = 0.70`$) | **`309,696`** | `29.50%` | `0` / `0` |
| **`EquiPocketBANv4`** | $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v \sim \mathcal{N}(0, 1/\sqrt{128})`$, chiếu $`\mathcal{B}_8`$, `site_tau = 3.0`, $`\mu_h = 0.48\,\sigma(8\,\text{raw}_{\mu,h})`$, chỉ căn giữa chuỗi trên $`\check{\mathbf{v}}`$, $`\log Z_{\text{solv},h} = \beta_h \mu_h`$ | **`266,321`** | `25.37%` | `0` / `0` |
| **`EquiCalibratedHeadv4`** | MLP chặn Frobenius ($`c_1 = 33.94, c_2 = 16.97`$), quả cầu mở `r_0 = 0.60`, logit năng lượng tự do dạng cộng, $`\mathcal{L}_{\text{null}}^{(4)}`$ dùng $`\mathbb{E}_{\mathcal{C}}[\lVert\mathbf{u}_{\text{cf}}\rVert_2^2]`$ | **`163,971`** | `15.62%` | `0` / `0` |
| **TỔNG CỘNG** | **Đạt trần ≤ 1,080,000 (dư `30,084` tham số), đồng nhất `1x LR = 5e-5`, `2` nhóm `AdamW`** | **`1,049,916`** | **`100.00%`** | **`0` / `0`** |

> **Điều kiện để chuyển sang bước cài đặt**: Cài đặt `equiban_v4.py` bắt buộc khóa nguyên vẹn cả `5` điểm sửa trên và vượt qua toàn bộ kiểm định giải tích Bước 0 (tham số `1,049,916`, `0` BN, `0` buffer, $`\lVert\tilde{\mathbf{q}}\rVert_2 = 0.7043`$, $`\lVert\check{\mathbf{v}}\rVert_2 = 0.6493`$, $`\bar{\gamma}^{(0)} = 0.3636`$, cân bằng neo/CNN `49%/51%` với $`\cos = 0.700`$, kiểm thử hoán vị `3` seed có đồng bộ `log_pi[pi]`) trước khi chạy huấn luyện chính thức.
