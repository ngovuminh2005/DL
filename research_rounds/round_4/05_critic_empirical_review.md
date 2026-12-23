# Phản Biện Độc Lập #8 — Hậu Kiểm Thực Nghiệm & Phân Tích Mã Nguồn Vòng 4 (`EquiBAN v4`)

**Tài liệu đối chiếu:** [04_experiments_and_analysis.md](04_experiments_and_analysis.md), [01_theorist_proposal.md](01_theorist_proposal.md), [02_critic_theory_review.md](02_critic_theory_review.md), [03_claude_impl_notes.md](03_claude_impl_notes.md) và mã nguồn cài đặt `equiban_v4.py`.

## Kết Luận: **SỬA CHỮA NHỎ / VÒNG TINH CHỈNH CUỐI CÙNG — MINOR / SURGICAL FINAL ROUND (`EquiBAN v5` / Vòng 5)**

Vòng 4 (`EquiBAN v4`, `1,049,916` tham số, `0` BatchNorm, `0` buffer, tốc độ học đồng nhất `1x LR = 5e-5`, `seed = 42`, `100` epoch) đã **chứng minh thuyết phục luận điểm cốt lõi chuẩn Q1** trên thực nghiệm: khử đường tắt biên, xác lập hiệu chuẩn nhiệt động và giữ bất biến đa tạp ESM-2.

Ba điểm yếu còn lại không đến từ sai lầm lý thuyết mà từ **3 lỗi đại số do chính cài đặt gây ra, nằm gọn trong ~35 dòng mã của `equiban_v4.py`**. Do đó, có đủ cơ sở để khắc phục cả ba bằng **một vòng tinh chỉnh cuối cùng (`EquiBAN v5`, `1,050,211` tham số ≤ 1.08M)**.

---

## 1. Luận Điểm Cốt Lõi Đã Được Chứng Minh Trên Thực Nghiệm

| Hạng mục chứng minh | Kết quả định lượng của `EquiBAN v4` (`seed = 42`, `1x LR = 5e-5`) | Ý nghĩa chuẩn Q1 |
|---|---|---|
| **Kỷ lục `Intra-Prot AUROC` (`3/4` tập)** | `BindingDB rand`: **`0.8969`** (`+0.0365` vs `DrugBAN`, `+0.0116` vs `HT v2.0`); `BioSNAP clust`: **`0.7310`** (vượt `HT` `0.7276` & `DrugBAN` `0.5924`); `BindingDB clust`: **`0.5582`** (`+0.0198` vs `HT` `0.5384`, `+0.0358` vs `v3`) | Chứng minh năng lực xếp hạng tương tác thực trong cùng một túi gắn, không dựa vào thiên vị biên protein |
| **Kỷ lục `Test Loss`** & $`\text{ECE}_{15}`$ (**`3/4` tập**) | `BindingDB rand`: **`0.2649 / 0.0394`**; `BioSNAP clust`: **`0.5596 / 0.0749`** (**`-51.1%` Loss / `-65.3%` ECE** vs `HT v2.0`); `BindingDB clust`: **`0.6905 / 0.1154`** (< ln 2) | Lần đầu dẫn đầu về hiệu chuẩn xác suất trên cả miền `random` lẫn `cluster` |
| **Vượt trọn 2 baseline trên OOD & Semi-Cold** | `BioSNAP clust`: **`AUROC 0.7928`, `AUPRC 0.8143`**; `BindingDB Unseen-Protein / Seen-Drug`: **`0.6929` AUROC / `0.6475` Loss** (vs `HT` `0.6664 / 0.8040`, `DrugBAN` `0.5601 / 0.9194`) | Khẳng định khả năng khái quát hóa thực sự trên protein chưa gặp và phân tách cụm |
| **Khử shortcut sâu nhất 4 vòng** | `BindingDB rand`: cắt `Drug-Shuf` **`-0.1312`** (`0.7780 -> 0.6468`), đẩy `PureIntGain` tăng **`+69.5%`** lên **`+0.3136`** | Loại trừ thực sự bẫy biên protein và xác nhận cơ chế loại trừ dung môi ($`\bar{\gamma}_{\text{neg}} \in [0.155, 0.196]`$) |

Vì lõi phương pháp đã chiến thắng thuyết phục trên các thước đo không-shortcut, hiệu chuẩn và semi-cold, không cần đập bỏ kiến trúc; chỉ cần sửa dứt điểm **3 lỗi đại số cục bộ (~35 dòng mã)** để đồng thời mở khóa `Overall AUROC` trên miền `random` và chặn triệt để sụp đổ trên `BindingDB cluster`.

---

## 2. Định Lý Trung Tâm Cho Bài Báo Q1: Nghịch Lý `Intra-Prot = 0.8969` vs `Overall AUROC = 0.9605`

Tại sao `EquiBAN v4` đạt mức cao nhất qua các vòng `Intra-Prot AUROC = 0.8969` trên `BindingDB random` nhưng `Overall AUROC = 0.9605` lại đứng sau `HT v2.0` (`0.9631`) và `R2` (`0.9646`)? Lời giải gồm đúng **hai thành phần tách bạch**: một phần bất khả khử thuộc bản chất thống kê dữ liệu (đáng đưa thành **Định lý / Mệnh đề trung tâm của bài báo Q1**) và bốn lỗi co giãn có thể sửa triệt để trong mã nguồn.

### (a) Phân Rã ANOVA Hoeffding Chính Xác Của `Overall AUROC` (Thành Phần Bất Khả Khử)

Với mọi hàm dự báo điểm $`s(d, p)`$, `Overall AUROC` phân rã chính xác theo cặp so sánh thành hai miền rời nhau:

```math
\text{AUROC}_{\text{all}} = w_{\text{intra}}\,\text{AUROC}_{\text{intra}} + (1 - w_{\text{intra}})\,\text{AUROC}_{\text{inter}},
```

trong đó thành phần $`\text{AUROC}_{\text{inter}}`$ so sánh các cặp thuộc **hai protein khác nhau** $`p_1 \neq p_2`$, còn $`\text{AUROC}_{\text{intra}}`$ chỉ tính trên các cặp cùng protein. Trên `BindingDB`, **`64.8%` protein là thực thể thuần-`0` hoặc thuần-`1` (*pure-0/1*)**: chúng đóng góp **đúng `0` cặp** vào `Intra-Prot AUROC`, nhưng lại **chi phối áp đảo `Inter-Prot AUROC`** thông qua biên protein $`\alpha(p)`$. Khi `EquiBAN v4` triệt tiêu thiên vị biên $`\alpha(p)`$ (kéo `Drug-Shuf` từ `0.7780` xuống `0.6468`), phần thặng dư shortcut trong $`\text{AUROC}_{\text{inter}}`$ tất yếu biến mất — đây là **biên đánh đổi Pareto bất khả khử** giữa khử shortcut và `Overall AUROC` trên phép chia `random` có độ lệch nhãn mạnh theo thực thể.

### (b) Bốn Lỗi Co Giãn Có Thể Sửa Ngay Trong `equiban_v4.py`

1. **`soft_ball(x, c=64.0)` cắt đôi biên độ tích vô hướng xuống [-0.5, 0.5]**:
   - Đặt hằng số đệm `c = 64.0` nén chuẩn vector chiếu xuống còn `0.500`, khiến tích vô hướng $`\mathbf{q}\cdot\mathbf{k}`$ bị cắt mất một nửa dải động. Công thức giải tích của bể Langmuir dự đoán chính xác độ chiếm dụng ở trạng thái dừng:
     - $`\bar{\gamma}_{\text{neg}} = \mathbf{0.176}`$ (thực đo `0.175`),
     - $`\bar{\gamma}_{\text{pos}} = \mathbf{0.235}`$ (thực đo `0.214–0.253`),
     - kèm tới **`67.7%` nhiễu nền (*bulk noise*)**, $`L_{\text{eff}}/L = 0.781`$.
   - Hệ quả: độ chiếm dụng dương $`\bar{\gamma}_{\text{pos}}`$ bị ghìm thấp, hạn chế khả năng **hiệu chuẩn độ dễ gắn thuốc xuyên túi (*cross-pocket druggability calibration*)** — chính là tín hiệu vật lý hợp lệ (không shortcut) giúp phân biệt túi gắn thực giữa các protein khác nhau trong $`\text{AUROC}_{\text{inter}}`$.
2. **`site_fc1/2` bị đóng băng tại `pi_eff_frac = 0.986` (phân bố gần đều toàn chuỗi)**:
   - Do chỉ có **1 kênh chia sẻ duy nhất** cho toàn bộ 8 đầu chú ý, gradient từ các đầu chú ý khác nhau trên cùng một protein tự triệt tiêu lẫn nhau; đồng thời `site_fc1/2` bị đặt nhầm vào nhóm `G1` chịu weight decay, kéo trọng số về `0` và xóa sạch độ sắc nét định vị túi gắn.
3. **Phạt phản thực đối xứng** $`\ell_u = \lVert\mathbf{u}_{\text{cf}}\rVert_2^2`$ **trừng phạt nhầm xung đột âm** $`c_{\text{cf}} \lt 0`$:
   - Khai triển trực giao theo phương đầu phân loại cho thấy:

```math
\ell_u = \lVert\mathbf{u}_{\text{cf}}\rVert_2^2 = c_{\text{cf}}^2 + \lVert\mathbf{u}_{\text{cf},\perp}\rVert_2^2.
```

   - Trên các hoán vị không khớp (*derangements*, `98%` là cặp không gắn thực sự), những cặp có va chạm lập thể mạnh tạo điểm âm hợp lệ $`c_{\text{cf}} \lt 0`$ lại bị số hạng $`c_{\text{cf}}^2`$ **kéo ngược về `0` (tương ứng `p = 0.43`)**! Đây là nguyên nhân trực tiếp khiến `BioSNAP random` hụt **`-0.0058` AUROC** và tăng **`+0.0363` Test Loss** so với `v3`.
4. **Độ trễ `EMA = 0.999` và sàn trọng số độ thuần `0.25` quá thấp**:
   - Với `300` bước/epoch trên `BioSNAP random`, `EMA = 0.999` tạo độ trễ quán tính lên tới **`3.3` epoch**; đồng thời sàn trọng số độ thuần `0.25` làm giảm trọng số quá mạnh đối với **`64.8%` túi gắn thuần-`0/1`** trên `BindingDB`, làm suy yếu thêm hiệu chuẩn xuyên túi.

---

## 3. Phép Trừ Nhân Quả: Tại Sao `BindingDB cluster` Sụp Đổ (`0.630 -> 0.512`) Trong Khi `Unseen-Protein / Seen-Drug` Thắng Lớn (`0.6929`)?

So sánh trực tiếp hai kịch bản OOD trên cùng `EquiBAN v4` (`BindingDB Unseen-Protein / Seen-Drug` đạt **`0.6929 @ ep 25`** vs `BindingDB cluster` — cả thuốc lẫn protein đều mới — trượt từ **`0.630 @ ep 2 -> 0.512 @ ep 100`**) khoanh vùng chính xác ba nguồn ghi nhớ đặc trưng nguồn:

1. **Mất cân bằng năng lượng nhánh protein (`Conv1d` chiếm `63.2%` năng lượng** $`\mathbf{h}_p`$):
   - Việc xóa `ln_no_aff` kết hợp đặt $`\alpha^{(0)} = 0.70`$ khiến nhánh `Conv1d` (`29-aa` receptive field) chiếm tới **`63.2%` tổng năng lượng** của $`\mathbf{h}_p`$ — khớp khít với kiểm tra hình học $`1 - 0.611^2 = \mathbf{62.7\%}`$. Vì vậy, dù nhánh neo `w_anc` giữ `esm_drift_cos = 0.973`, phần `Conv1d` vẫn tự do ghi nhớ các $`k`$-mer đặc trưng họ protein nguồn ngay từ epoch 2.
2. **Sụp đổ thuốc chưa gặp do nhánh tắt `0.25 * h0` chỉ chiếm `1.23%` năng lượng** $`\mathbf{h}_d`$:
   - Trong `EquiDrugGNNv4`, nhánh pharmacophore bậc 0 có trọng số `0.25 * h0` bị lấn át hoàn toàn, chỉ đóng góp vỏn vẹn **`1.23%` năng lượng của** $`\mathbf{h}_d`$; **`98.8%` năng lượng còn lại** đến từ 3 tầng đồ thị trắc địa sâu không chặn chuẩn — đóng vai trò như một bộ băm dấu vân tay khung thuốc (*scaffold fingerprint*). Khi thuốc nằm trong tập huấn luyện (`Seen-Drug`), bộ băm này vẫn hỗ trợ kéo `AUROC` lên `0.6929`; nhưng sang `BindingDB cluster` (`Unseen-Drug`), nó sụp đổ toàn diện trên các khung phân tử mới.
3. **Bốn ma trận chiếu BAN không chặn chuẩn + lề `softplus` không có biên trên**:
   - Các ma trận $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$ (`+130.6K` tham số) không bị chặn chuẩn Frobenius, kết hợp với hàm đối sánh `softplus` luôn đẩy khoảng cách logit $`(\ell_+ - \ell_-)`$ tăng vô hạn, đã bơm `RMS logit` trên miền OOD lên tới **±2.7**, kéo `ep 100 Test Loss` phình lên `1.1395`.

---

## 4. Đặc Tả 3 Điểm Sửa Cho Vòng 5 Cuối Cùng (`EquiBAN v5`)

**Ràng buộc bất biến:** tổng tham số chính xác **`1,050,211` ≤ 1.08M**, **`0` BatchNorm**, **`0` buffer**, tốc độ học đồng nhất **`1x LR = 5e-5`**, `seed = 42`.

| # | Phạm vi sửa (`Tham số`) | Thay đổi kỹ thuật chốt cho `EquiBAN v5` | Lỗi gốc được triệt tiêu |
|---|---|---|---|
| **Fix 1** | **`EquiPocketBANv5`** (`+295` → `266,616`) | • Tách dự báo túi gắn theo từng đầu: `site_ln(32)` + `site_fc2(32, 8)` đặt trong `NO_DECAY` (`site_tau = 2.5`, khởi tạo $`\mathcal{N}(0, 0.25/\sqrt{32})`$).<br>• Chặn chuẩn Frobenius cho $`\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_u, \mathbf{W}_v`$ với $`C_{\text{ban}} = 28.284`$.<br>• Đổi `soft_ball(..., c=8.0)` nâng biên độ $`\lVert\mathbf{q}\rVert\lVert\mathbf{k}\rVert`$ từ **`0.500 -> 0.889`** + căn giữa theo chuỗi có mặt nạ trên **cả `K` và `V`** (2 lượt `fp32`).<br>• $`\beta_0 = \mathrm{linspace}(7, 13, 8)`$, $`\mu_0 = \mathrm{linspace}(0.08, 0.14, 8)`$, `GAMMA_REF = 0.30`. | Phá đóng băng `pi_eff_frac = 0.986`, mở dải $`\bar{\gamma}_{\text{pos}}`$ & xóa `67.7%` bulk noise, chặn phình chuẩn chiếu BAN |
| **Fix 2** | **Bộ Mã Hóa Neo Kép Cân Bằng + Chặn Frobenius** (`+0`) | • **`EquiProteinESMv5` (`309,696`)**: `conv_cap = 16.5`; tiền chuẩn hóa `ln_no_aff` cho cả $`\mathbf{h}_{\text{anc}}`$ lẫn $`\boldsymbol{\delta}`$; cổng bị chặn $`\alpha = 0.55\,\sigma(2\,\text{raw}_{\alpha})`$ (khởi tạo `0.25–0.35` → năng lượng CNN bị khóa cứng **≤ 23.2%**, `anchor_cos >= 0.88`).<br>• **`EquiDrugGNNv5` (`309,928`)**: chặn chuẩn Frobenius `1.25x` trên các lớp tuyến tính của `inp` và `EquiBlockV2`; tiền chuẩn hóa `ln_no_aff` trên cả $`\mathbf{h}_0`$ lẫn $`\mathbf{h} - \mathbf{h}_0`$ với cổng bị chặn $`\alpha_d = 0.75\,\sigma(2\,\text{raw}_{g_{\text{loc}}})`$ (khởi tạo `0.45` → bảo toàn **`64–83%`** tín hiệu hóa học 0-hop chuyển giao tốt!). | Xóa ghi nhớ $`k`$-mer (`63.2% -> <=23.2%`) & xóa sụp đổ khung thuốc (`1.23% -> 64–83%` năng lượng 0-hop) |
| **Fix 3** | **Phạt Phản Thực Bất Đối Xứng + Lề Hinge + `EMA`** (`+0`) | • Phạt phản thực bất đối xứng nhiệt động $`\mathcal{L}_{\text{null}}^{(5)}`$ (không bao giờ trừng phạt va chạm âm $`c_{\text{cf}} \lt -0.05`$).<br>• Đổi lề đối sánh `softplus` thành hinge bình phương bão hòa sạch tại `2.2`: $`\mathcal{L}_{\text{con}}^{(5)}`$.<br>• Nâng sàn độ thuần lên **`0.40`** ($`w = 0.40 + 0.60\sqrt{u_P u_D}`$) + đồng nhất **`EMA = 0.996`**. | Hết kéo mẫu âm về `p = 0.43`, chặn bơm OOD logit ±2.7, xóa trễ EMA `3.3` ep & cân bằng lại `64.8%` túi gắn |

Hai hàm mất mát sửa đổi trong **Fix 3**:

```math
\mathcal{L}_{\text{null}}^{(5)} = \lVert\mathbf{u}_{\text{cf},\perp}\rVert_2^2 + \mathrm{ReLU}(c_{\text{cf}} + 0.05)^2 + 2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.22)^2,
```

```math
\mathcal{L}_{\text{con}}^{(5)} = 0.5\,\mathrm{ReLU}\!\big(2.2 - (\ell_+ - \ell_-)\big)^2.
```

**Kiểm toán tham số chính xác của `EquiBAN v5`:**

```math
\underbrace{309{,}928}_{\text{EquiDrugGNNv5}} + \underbrace{309{,}696}_{\text{EquiProteinESMv5}} + \underbrace{266{,}616}_{\text{EquiPocketBANv5}} + \underbrace{163{,}971}_{\text{EquiCalibratedHeadv4}} = \mathbf{1{,}050{,}211} \le 1.08\text{M}.
```

---

## 5. Tiêu Chí Nghiệm Thu Vòng 5 (Final Acceptance Checklist)

Để chốt dứt điểm `EquiBAN v5` cho bản thảo Q1 (không cần mở Vòng 6), toàn bộ các tiêu chí kiểm định kiến trúc, vật lý và 4 benchmark dưới đây cần đạt đồng thời tại `seed = 42`, `1x LR = 5e-5`:

| Hạng mục kiểm định | Điều kiện nghiệm thu bắt buộc cho `EquiBAN v5` |
|---|---|
| **Ràng buộc kiến trúc & tối ưu** | Tổng tham số **`1,050,211` ≤ 1.08M**; **`0` BatchNorm**; **`0` buffer**; đồng nhất **`1x LR = 5e-5`**; `site_ln/site_fc2` nằm trong `NO_DECAY`; kiểm định cân bằng năng lượng Bước 0 (`anchor_cos >= 0.88`, năng lượng 0-hop thuốc ∈ [64%, 83%]) |
| **Vật lý túi gắn & nhiệt động** | `pi_eff_frac` thoát khỏi đóng băng `0.986` (giảm rõ xuống vùng định vị túi sắc nét, $`L_{\text{eff}}/L`$ giảm mạnh khỏi `68–78%`); $`\bar{\gamma}_{\text{pos}}`$ mở rộng rõ rệt phía trên $`\bar{\gamma}_{\text{neg}} \le 0.25`$ ($`\bar{\gamma}_{\text{pos}} - \bar{\gamma}_{\text{neg}}`$ tăng mạnh so với `+0.04–0.08` của `v4`); `esm_drift_cos >= 0.95` |
| **`BioSNAP random`** | Phục hồi & vượt mốc `v3`/`HT v2.0`: `AUROC >= 0.929`, `AUPRC >= 0.928`, `Test Loss <= 0.37` (xóa hoàn toàn hồi quy `-0.0058` / `+0.0363` của `v4`), `CollapseGap <= 0.005` |
| **`BindingDB random`** | Bảo toàn kỷ lục **`Intra-Prot >= 0.895`**, **`Loss <= 0.270`**, **`ECE <= 0.042`**, **`Drug-Shuf <= 0.66`**, **`PureIntGain >= +0.305`**, đồng thời kéo **`Overall AUROC >= 0.9635`** & **`AUPRC >= 0.954`** (vượt mốc `DrugBAN` & `HT v2.0` `0.9631`) |
| **`BioSNAP cluster`** | Giữ trọn ưu thế vượt `DrugBAN` & `HT v2.0`: **`AUROC >= 0.795`** (mục tiêu ≥ 0.805), **`AUPRC >= 0.815`**, **`Intra-Prot >= 0.730`**, **`Test Loss <= 0.58`**, **`ECE <= 0.085`**, `Ep-100 Loss < 0.70` |
| **`BindingDB cluster`** | Phá vỡ sụp đổ ep 2–100: **`AUROC >= 0.665`** (vượt `HT v2.0` `0.6652`), **`AUPRC >= 0.600`**, **`Intra-Prot >= 0.560`**, **`Test Loss <= 0.685`**, **`Ep-100 AUROC >= 0.620`** & **`Ep-100 Loss <= 0.80`** (chặn hoàn toàn việc bơm logit OOD ±2.7) |
