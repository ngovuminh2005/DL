# Đề Xuất Lý Thuyết Vòng 6: **EquiBAN v6** (`v2-clean` — *Cân Bằng Grand-Canonical Hai Trụ Cột Tối Giản*)

**Tài liệu đối chiếu:** Mã nguồn cơ sở `equiban_v2.py`, báo cáo thực nghiệm Vòng 2 ([04_experiments_and_analysis.md](../round_2/04_experiments_and_analysis.md)) và hậu kiểm Vòng 2 ([05_critic_empirical_review.md](../round_2/05_critic_empirical_review.md)).

**Ràng buộc bất biến:** chính xác **`1,045,626` tham số huấn luyện ($\approx 1.046\text{M} \le 1.08\text{M}$, `+0` tham số so với `EquiBAN v2`)**, **`0` BatchNorm**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`1x LR = 5e-5`**, **`2` nhóm `AdamW`**.

---

## 1. Tóm Tắt Bảng Trắng (3 Câu)

1. **Vấn đề:** `DrugBAN` cộng dồn không chuẩn hóa năng lượng song tuyến góc phần tư dương trên toàn bộ $N_b \times L_b$ cặp nguyên tử–axit amin vào một đầu tuyến tính không bị chặn kèm `10` lớp `BatchNorm` — làm rò rỉ thiên lệch quảng tính theo độ dài chuỗi, gây nổ `Test Loss`/`ECE`, và ghi nhớ đường tắt đơn phương thức phía protein (`Drug-Shuf = 0.773` trên `BindingDB`, sụp đổ về `0.560` trên `Unseen-Protein`).
2. **Trụ cột 1 (Cân bằng túi gắn Langmuir bất đối xứng + Đầu quả cầu mở $\mathbb{B}^{128}(1)$):** Mỗi nguyên tử thuốc truy vấn các khóa axit amin **không căn giữa theo chuỗi** trên mặt cầu đơn vị đối trọng với bồn dung môi quảng tính chính xác $Z_{\text{solv}} = L_b \exp(\beta_h \mu_h)$, trong khi chỉ tổng hợp các giá trị axit amin **đã căn giữa theo chuỗi** ($\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}$) qua phép chiếu bảo toàn điểm gốc vào quả cầu mở $\mathbb{B}^{128}(1)$ ($\mathbf{u}_b = \mathbf{z}_b / \sqrt{r_0^2 + \Vert\mathbf{z}_b\Vert_2^2}$, $r_0 = 0.50$) — vừa bảo toàn định vị nếp gấp toàn cục (`BioSNAP`), vừa triệt tiêu đường tắt khuếch tán nền protein (`BindingDB`) và chặn bất định OOD.
3. **Trụ cột 2 (Neo tâm không khớp bất đối xứng tách đạo hàm):** Tái sử dụng đặc trưng nội batch trên một hoán vị không điểm bất động $\pi$ đã lọc va chạm, ta ép về `0` toàn bộ `127` chiều đường tắt trực giao $\Vert\mathbf{u}_{\text{cf},\perp}\Vert_2^2$ và chỉ chặn phần điểm dương giả ($c_{\text{cf}} > -0.05$) cùng độ chiếm dụng dư thừa ($\bar{\gamma}_{\text{cf}} > 0.25$) với $\hat{\mathbf{w}}_{\text{det}}$ tách khỏi đồ thị đạo hàm — triệt tiêu phương sai đường tắt mà không bóp nghẹt túi gắn thật hay trừng phạt va chạm lập thể âm.

> **Kỷ luật tối giản (`v2-clean`, `0` phình kiến trúc, `+0` tham số):** `EquiBAN v6` chưng cất quay về đúng `2` trụ cột sắc gọn trên nền `equiban_v2.py` (`95%` mã nguồn giữ nguyên; `EquiDrugGNNv2` và `EquiProteinESM` giữ nguyên `100%`). Loại bỏ tuyệt đối mọi cơ chế phụ từng thử nghiệm ở các vòng trung gian: **không** trọng số độ thuần, **không** `ContrastPairedSampler`, **không** mạng MLP dự báo túi gắn (`site_fc`), **không** neo kép `ln_no_aff`, **không** chặn chuẩn từng lớp tuyến tính ở encoder/BAN, **không** nhóm `10x LR`, và **không** làm mượt nhãn (`LABEL_SMOOTH = 0.0`).

---

## 2. Đặc Tả Phẫu Thuật 3 Điểm Chính Xác Trên `equiban_v2.py`

### Điểm 1 — `GrandCanonicalBANv6` (`262,160` tham số, `+0` so với `v2`)

1. **Chiếu mặt cầu căn giữa kênh + Bất đối xứng `(K không căn giữa chuỗi, V căn giữa chuỗi)`:**
   - Căn giữa theo chiều kênh (`dim=-1`) và chuẩn hóa đơn vị cả bốn đầu chiếu $\mathbf{q}, \mathbf{k}, \mathbf{u}, \mathbf{v}$ lên $\mathbb{S}^{63} \cap \mathbf{1}^\perp$ (chiều hữu hiệu $d_{\text{eff}} = 63$).
   - **Không** căn giữa theo chiều dài chuỗi (`dim=2`) trên khóa $\hat{\mathbf{k}}$: giữ trọn thông tin định vị nếp gấp/siêu họ toàn cục trên `BioSNAP`.
   - **Chỉ** căn giữa có mặt nạ theo chiều dài chuỗi (`dim=2`) **2 lượt ở `fp32`** trên giá trị $\tilde{\mathbf{v}} \to \check{\mathbf{v}}$ để bảo đảm chính xác $\sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}$ (sai số số học $< 10^{-7}$): mọi phân bố chú ý đều/khuếch tán lên nền protein đều bị triệt tiêu chính xác về $\mathbf{0}$.
2. **Bồn dung môi quảng tính chính xác + Tốc độ học đồng nhất `1x LR = 5e-5` (xóa nhóm `SCALAR_LR_KEYS` `10x LR`):**
   - Thay hằng số cứng $L_0 = 400.0$ trong `v2` bằng độ dài thực $L_b$ của từng protein, cho triệt tiêu $L_b$ chính xác giữa tử số và mẫu số:

$$
\log Z_{\text{solv},b,h} = \log L_b + \beta_h \mu_h,
$$

$$
\beta_h = 1.0 + 19.0\,\sigma(4.0\,\text{raw}_{\beta,h}) \in (1, 20), \qquad \beta_h^{(0)} = \operatorname{linspace}(6.0, 12.0, 8),
$$

$$
\mu_h = 0.65\,\sigma(4.0\,\text{raw}_{\mu,h}) \in (0, 0.65), \qquad \mu_h^{(0)} = \operatorname{linspace}(0.08, 0.15, 8).
$$

   - **Độ chiếm dụng Bước 0 bất biến tuyệt đối theo độ dài chuỗi:** Với $\hat{\mathbf{q}}, \hat{\mathbf{k}} \in \mathbb{S}^{63} \cap \mathbf{1}^\perp$, $\operatorname{Var}(\langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle) = 1/63$ nên $\mathbb{E}[\exp(\beta_h \langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle)] \approx \exp(\beta_h^2 / 126)$, kéo theo $L_b$ triệt tiêu hoàn toàn:

$$
\gamma_h^{(0)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003,
$$

   bất biến **`100%`** trên toàn miền độ dài $L_b \in [32, 1022]$.
3. **Readout bậc nhất $\sqrt{64}$ giữ nguyên cấu trúc sạch của `v2`:**

$$
\mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N_b} M_{d,b,i}\,8.0\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(\sum_{j=1}^{L_b} P_{b,h}(j \mid i)\,\check{\mathbf{v}}_{b,h,j}\right)}{4.0 + \sum_{i=1}^{N_b} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \operatorname{Drop}_{0.15}\!\big(\operatorname{concat}_h(\mathbf{f}_{b,h})\big).
$$

### Điểm 2 — `UnitBallClassifier` (`163,970` tham số, `+0` so với `v2`)

- Giữ nguyên hoàn toàn MLP không bias chặn chuẩn Frobenius của `equiban_v2.py`: `fc1(512 -> 256, c1 = 33.94, SiLU, Drop 0.20)` + `fc2(256 -> 128, c2 = 16.97)`, đầu ra thuần túy không thêm tham số $w_\gamma$:

$$
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \Vert\mathbf{z}_b\Vert_2^2}} \in \mathbb{B}^{128}(1), \qquad \ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle,
$$

với $s \in (0, 8.0)$ ($s^{(0)} = 6.0$) và $b_0 = b_{\text{prior}} + 0.85\tanh(\text{raw}_{b_0})$.
- **Thay đổi duy nhất — nới bán kính quả cầu mở $r_0: 0.35 \to \mathbf{0.50}$:**
  - Tỉ số Bước 0 $\Vert\mathbf{z}^{(0)}\Vert_2 / r_0 \approx 0.40$ nằm gọn trong vùng tuyến tính êm quanh gốc.
  - Độ dốc tại gốc giảm từ `21.61` (`v2` sau huấn luyện) xuống **`12.0`** ở Bước 0, cắt giảm **`-51%`** phương sai logit OOD vùng $\Vert\mathbf{z}\Vert_2$ nhỏ (theo tỉ lệ $(0.35 / 0.50)^2 = 0.49$).
  - Chuẩn cầu của cặp khớp thật (*cognate*) vẫn đạt **`0.981`**, bảo toàn trọn vẹn biên phân tách trên tập `random`.

### Điểm 3 — Hàm Phạt $\mathcal{L}_{\text{null}}$ Bất Đối Xứng Tách Đạo Hàm (`lambda_null = 0.50`, ấm dần `3` epoch)

- Trên một hoán vị không điểm bất động $\pi$ trong batch, lấy tập chỉ số phản thực không va chạm:

$$
\mathcal{C} = \Big\{i \in \{1, \dots, B\} :\; d_i \neq d_{\pi(i)} \;\wedge\; p_i \neq p_{\pi(i)} \;\wedge\; (d_i, p_{\pi(i)}) \notin \mathcal{P}_{\text{train}}^+\Big\}.
$$

- Tách đạo hàm vectơ phương quyết định $\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}))$, phân rã biểu diễn phản thực $\mathbf{u}_{\text{cf},i}$ thành thành phần dọc trục $c_{\text{cf},i} = \langle\mathbf{u}_{\text{cf},i}, \hat{\mathbf{w}}_{\text{det}}\rangle$ và `127` chiều trực giao $\mathbf{u}_{\text{cf},\perp,i} = \mathbf{u}_{\text{cf},i} - c_{\text{cf},i}\,\hat{\mathbf{w}}_{\text{det}}$:

$$
\mathcal{L}_{\text{null}} = \frac{1}{\vert\mathcal{C}\vert}\sum_{i \in \mathcal{C}} \Big(\Vert\mathbf{u}_{\text{cf},\perp,i}\Vert_2^2 + \operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2 + \operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big),
$$

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}} + \lambda_{\text{null}}(t)\,\mathcal{L}_{\text{null}}, \qquad \lambda_{\text{null}}(t) = 0.50 \cdot \min\!\left(1,\; \frac{t}{3}\right).
$$

- **Ý nghĩa hình học–vật lý:** (a) $\Vert\mathbf{u}_{\text{cf},\perp,i}\Vert_2^2$ dập sạch `127` chiều phương sai đường tắt mà **không** quay ngược $\hat{\mathbf{w}}$ về nhiễu nhờ `stopgrad`; (b) $\operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2$ chỉ chặn điểm dương giả mà **không** kéo ngược các va chạm lập thể âm ($c_{\text{cf},i} \le -0.05$); (c) $\operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2$ chỉ chặn ngưỡng chiếm dụng dư thừa trên cặp ngẫu nhiên thay vì ép bóp $\bar{\gamma}$ xuống sát `0`.

---

## 3. Vì Sao `EquiBAN v6` Cải Thiện Nghiêm Ngặt Cả 4 Lỗi Toán Học Của `v2` Với `+0` Tham Số

| # | Lỗi toán học của `EquiBAN v2` | Hệ quả quan sát trên thực nghiệm Vòng 2 | Sửa phẫu thuật trong `EquiBAN v6` (`+0` tham số) | Hiệu ứng lý thuyết trực tiếp |
|---|---|---|---|---|
| **1** | Căn giữa chuỗi (`dim=2`) trên **cả `K` lẫn `V`** | Làm trắng phổ $\mathbf{K}$ trên $\mathbb{S}^{63}$, xóa tín hiệu nếp gấp toàn cục (`BioSNAP`), đẩy $L_{\text{eff}}/L$ lên `71–91%` | **Bất đối xứng `(K không căn giữa chuỗi, V căn giữa chuỗi 2 lượt fp32)`** trên $\mathbb{S}^{63}\cap\mathbf{1}^\perp$ | Giữ nguyên địa chỉ nếp gấp (`BioSNAP`) nhưng vẫn khóa chính xác $\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}$ (`< 1e-7`) triệt tiêu đường tắt nền (`BindingDB`) |
| **2** | Bồn hằng $L_0 = 400$ + nhóm `10x LR` (`SCALAR_LR_KEYS`) | Độ chiếm dụng lệch mạnh theo độ dài $L_b \in [32, 1022]$; `10x LR` đẩy $Z_{\text{solv}} \to 66{,}400$, bóp $\gamma_{\text{pos}} \approx \gamma_{\text{neg}} \approx 0.08$ | **Bồn quảng tính chính xác** $Z_{\text{solv}} = L_b e^{\beta_h \mu_h}$ + **đồng nhất `1x LR = 5e-5`** với slope-4 $(\beta_h, \mu_h)$ | Triệt tiêu tuyệt đối $L_b$; $\gamma_h^{(0)} \in [0.3414, 0.4516]$ ($\bar{\gamma}^{(0)} = 0.4003$) bất biến `100%` theo $L_b$, không sụp độ chiếm dụng |
| **3** | Bán kính quả cầu mở quá nhỏ ($r_0 = 0.35$) | Độ dốc gốc vọt lên `21.61`, khuếch đại nhiễu nhỏ vùng OOD thành `RMS_logit = 3.122`, làm xấu `Test Loss`/`ECE` | Nới duy nhất **$r_0 = 0.50$**, giữ đầu ra thuần $\ell_b = b_0 + s\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle$ | Độ dốc gốc `12.0`, giảm **`-51%`** phương sai logit OOD vùng $\Vert\mathbf{z}\Vert_2$ nhỏ trong khi chuẩn cầu cặp khớp thật vẫn đạt `0.981` |
| **4** | $\mathcal{L}_{\text{null}}$ đối xứng ép toàn phần $\mathbf{u}_{\text{cf}} \to \mathbf{0}$ và $\bar{\gamma}_{\text{cf}} \to 0.12$ | Phạt ngược cả va chạm lập thể âm ($c_{\text{cf}} < 0$), nghiền nát $\bar{\gamma}_{\text{pos}}$, và có nguy cơ kéo xoay $\hat{\mathbf{w}}$ | **$\mathcal{L}_{\text{null}}$ bất đối xứng tách đạo hàm** ($\hat{\mathbf{w}}_{\text{det}}$): $\Vert\mathbf{u}_{\text{cf},\perp}\Vert_2^2 + \operatorname{ReLU}(c_{\text{cf}} + 0.05)^2 + \operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2$ | Dập sạch `127` chiều đường tắt trực giao, không xoay $\hat{\mathbf{w}}$, bảo toàn biên âm lập thể và độ chiếm dụng túi gắn thật |

---

## 4. Bảng Tham Số & Giao Thức Huấn Luyện Chuẩn Hóa

### 4.1. Ngân Sách Tham Số (`1,045,626` tham số $\approx 1.046\text{M}$, `+0` so với `v2`)

| Mô-đun | Tham số | Thay đổi so với `equiban_v2.py` |
|---|---:|---|
| `EquiDrugGNNv2` | `309,800` | Giữ nguyên `100%` |
| `EquiProteinESM` | `309,696` | Giữ nguyên `100%` (bảng ESM-2 đóng băng không nhân bản) |
| `GrandCanonicalBANv6` | `262,160` | Bất đối xứng `(K, V)`, $Z_{\text{solv}} = L_b e^{\beta_h \mu_h}$, slope-4 $(\beta_h, \mu_h)$ |
| `UnitBallClassifier` | `163,970` | Duy nhất $r_0: 0.35 \to 0.50$ |
| **Tổng cộng** | **`1,045,626`** | **`+0` tham số ($\le 1.08\text{M}$), `0` BatchNorm, `0` buffer** |

### 4.2. Phân Nhóm `AdamW` & Giao Thức Thực Nghiệm

| Hạng mục | Đặc tả chốt cho `EquiBAN v6` |
|---|---|
| **Optimizer** | `AdamW`, **chính xác `2` nhóm** ở tốc độ học đồng nhất **`1x LR = 5e-5`** (xóa nhóm `10x LR`) |
| **Nhóm 1 (`DECAY`)** | `1,038,336` tham số (mọi ma trận `p.ndim >= 2` trừ `NO_DECAY`); `WD = 0.01` (`random`) / `0.05` (`cluster`) |
| **Nhóm 2 (`NO_DECAY`)** | `7,290` tham số (`"dist_bias"`, `"g_bond"`, `"bond_bias"` + toàn bộ `p.ndim < 2`, bao gồm `raw_beta`, `raw_mu`); `WD = 0.0` |
| **Hàm mất mát** | $\mathcal{L}_{\text{BCE}}$ (`LABEL_SMOOTH = 0.0`) + $\lambda_{\text{null}} = 0.50$ (warmup tuyến tính `3` epoch) |
| **Lịch & Hạt giống** | `SEED = 42`, `100` epoch, không `ContrastPairedSampler`, không trọng số độ thuần |
