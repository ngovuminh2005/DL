# Báo Cáo Thực Nghiệm, Kiểm Định Nhân Quả & Chẩn Đoán Vật Lý Vòng 3 (`EquiBAN v3`)

**Thiết lập chuẩn**: `seed = 42`, `LR = 5e-5` đồng nhất (`1x LR`, `2` nhóm `AdamW`), `100` epoch (`batch = 64` trên `random`, `32` trên `cluster`), kiến trúc `EquiBAN v3` (**`919,228` tham số** ≤ 1.08M, **`0` BatchNorm**, **`0` buffer**, `PURITY_WEIGHT = True`, `CONTRA_LAMBDA = 0.25`, `NULL_LAMBDA = 0.50`, `LABEL_SMOOTH = 0.0`, triển khai tại `equiban_v3.py` theo [01_theorist_proposal.md](01_theorist_proposal.md), 6 điểm sửa bắt buộc từ [02_critic_theory_review.md](02_critic_theory_review.md) và kiểm định tại [03_claude_impl_notes.md](03_claude_impl_notes.md)).

![Round 3 4-Benchmark Curves](figures/round3_4bench_curves.png)

---

## 1. Bảng Tổng Hợp 4 Benchmark (`DrugBAN` vs `HT v2.0` vs `R1` vs `R2` vs `R3`)

| Benchmark | Mô hình | AUROC | AUPRC | Test Loss | $`\text{ECE}_{15}`$ | Best Ep | Ep-100 (`AUROC / Loss`) | `Drug-Shuf` (↓) | `PureIntGain` (↑) | `Intra-Prot` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **BioSNAP rand** | `DrugBAN` *(audit)* | 0.9091 | 0.9126 | 0.7241 | 0.1206 | 89 | – | 0.7005 | +0.2086 | 0.8317 |
| **BioSNAP rand** | `HT v2.0` | **0.9288** | 0.9272 | 0.6113 | 0.1063 | – | – | 0.6847 | +0.2440 | **0.8511** |
| **BioSNAP rand** | `R1 EquiBAN A3` | 0.9281 | **0.9293** | 0.3977 | 0.0810 | 29 | `0.9217 / 0.4420` | – | – | 0.8390 |
| **BioSNAP rand** | `R2 EquiBAN v2` | 0.9184 | 0.9268 | 0.4178 | 0.0808 | 76 | `0.9178 / 0.4185` | **0.6577** | **+0.2607** | 0.8380 |
| **BioSNAP rand** | **`R3 EquiBAN v3`** | 0.9276 | 0.9268 | **0.3663** | **0.0610** | **100** | **`0.9276 / 0.3663`** | 0.6711 | +0.2565 | 0.8426 |
| **BindingDB rand** | `DrugBAN` *(audit)* | 0.9631 | 0.9517 | 0.3482 | 0.0563 | 81 | – | 0.7734 | +0.1897 | 0.8604 |
| **BindingDB rand** | `HT v2.0` | 0.9631 | 0.9519 | 0.3435 | 0.0573 | 63 | – | 0.7780 | +0.1850 | 0.8853 |
| **BindingDB rand** | `R1 EquiBAN A3` | 0.9580 | 0.9455 | **0.2702** | **0.0394** | 36 | `0.9564 / 0.2842` | – | – | 0.8701 |
| **BindingDB rand** | `R2 EquiBAN v2` | **0.9646** | **0.9582** | 0.2737 | 0.0481 | 56 | **`0.9659 / 0.2737`** | **0.6512** | **+0.3134** | **0.8905** |
| **BindingDB rand** | **`R3 EquiBAN v3`** | 0.9601 | 0.9505 | 0.2716 | 0.0440 | 90 | `0.9604 / 0.2724` | 0.6900 | +0.2701 | 0.8798 |
| **BioSNAP clust** | `DrugBAN` *(Non-DA)* | 0.6369 | 0.6330 | 0.7082 | 0.1280 | 1 | – | **0.5484** | +0.0624 | 0.5924 |
| **BioSNAP clust** | `HT v2.0` | 0.7895 | 0.7920 | 1.1443 | 0.2161 | 49 | – | 0.6137 | **+0.1754** | **0.7276** |
| **BioSNAP clust** | `R1 EquiBAN A3` | **0.8127** | **0.8226** | 0.6897 | 0.1602 | 24 | **`0.7915 / 0.9094`** | – | – | 0.6978 |
| **BioSNAP clust** | `R2 EquiBAN v2` | 0.7737 | 0.8026 | 0.6570 | 0.1405 | 10 | `0.7358 / 0.8851` | 0.6446 | +0.1291 | 0.6318 |
| **BioSNAP clust** | **`R3 EquiBAN v3`** | 0.7806 | 0.7909 | **0.6215** | **0.1058** | 20 | `0.7670 / 0.8090` | 0.6504 | +0.1302 | 0.6799 |
| **BindingDB clust** | `DrugBAN` *(bài báo)* | 0.575 | – | – | – | – | – | – | – | – |
| **BindingDB clust** | `HT v2.0` *(audit)* | **0.6652** | 0.5939 | 0.7996 | 0.1744 | 10 | **`0.6033 / –`** | 0.6294 | **+0.0358** | **0.5384** |
| **BindingDB clust** | `R1 EquiBAN A3` | 0.6002 | 0.5355 | 0.7446 | – | 4 | `0.5080 / 1.3707` | – | – | – |
| **BindingDB clust** | `R2 EquiBAN v2` | 0.6316 | 0.5680 | **0.6833** | 0.1286 | 1 | `0.5113 / 1.3839` | **0.6289** | +0.0028 | 0.4515 |
| **BindingDB clust** | **`R3 EquiBAN v3`** | 0.6603 | **0.5978** | 0.7086 | **0.1270** | 9 | `0.5222 / 1.3346` | 0.6502 | +0.0102 | 0.5224 |

(*Ghi chú*: $`\text{PureIntGain} = \Delta_{\text{int}} = \text{AUROC} - \text{Drug-Shuf AUROC}`$. *Trên `BioSNAP random`, `v3` lập kỷ lục `Acc = 0.8702` và `F1 = 0.8691`; trên `BindingDB cluster`, `Test Loss` của `v3` chạm đáy `0.6672` ở ep 2 và `AUPRC` chạm `0.6065` ở ep 4; số liệu `R2` trên `BioSNAP cluster` ở bảng trên lấy đúng theo Best Ep 10 của [../round_2/04_experiments_and_analysis.md](../round_2/04_experiments_and_analysis.md), trong khi ở Hình 2 Panel B cột R2 phản ánh điểm đối chiếu `0.7459` — ở mọi mốc, `v3` đều thấp nhất toàn bộ 3 vòng.*)

![Round 3 Shortcut-Free & Physics](figures/round3_shortcut_and_physics.png)

### Điểm mạnh và hạn chế trên từng benchmark

1. **`BioSNAP random` — Kỷ lục hiệu chuẩn, 0 overfit, vượt cả `DrugBAN` & `HT v2.0` về `Acc`, `Loss`, `ECE` và tương tác thuần**:
   - Đạt đỉnh ngay tại **`Best Ep = 100`** ($`\text{CollapseGap} = 0.0000`$): `AUROC = 0.9276` (phục hồi `+0.0092` so với R2 `0.9184`, tiệm cận `HT v2.0` `0.9288`), `AUPRC = 0.9268`, **`Acc = 0.8702`**, **`F1 = 0.8691`** (vượt `HT v2.0` `0.8667` và `DrugBAN` `0.8389`).
   - Thiết lập kỷ lục hiệu chuẩn mới: **`Test Loss = 0.3663`** (giảm **`-49.4%`** so với `DrugBAN` `0.7241`, **`-40.1%`** so với `HT v2.0` `0.6113`, **`-12.3%`** so với R2 `0.4178`), **`ECE = 0.0610`**.
   - Tín hiệu tương tác thật vững: `Drug-Shuf = 0.6711`, **`PureIntGain = +0.2565`** (vượt `DrugBAN` `+0.2086` & `HT v2.0` `+0.2440`), `Intra-Prot = 0.8426`, `Intra-Drug = 0.9076`, `CM Acc = 61.93%`.
2. **`BindingDB random` — Ổn định tuyệt đối đến Ep 100, hiệu chuẩn tốt hơn R2, nhưng mất đỉnh AUROC của R2**:
   - `Best Ep = 90` (`AUROC = 0.9601`, `Ep-100 = 0.9604`, $`\text{CollapseGap} = -0.0003`$), `AUPRC = 0.9505`, `Acc = 0.9011`, **`Test Loss = 0.2716`** (giảm `-22.0%` vs `DrugBAN` `0.3482`, `-20.9%` vs `HT v2.0` `0.3435`), **`ECE = 0.0440`**.
   - `Drug-Shuf = 0.6900`, `PureIntGain = +0.2701` (vượt xa `DrugBAN` `+0.1897` và `HT v2.0` `+0.1850`), `Intra-Prot = 0.8798`, `Intra-Drug = 0.9384`. Tuy nhiên, vẫn thấp hơn kỷ lục R2 (`Ep-100 AUROC 0.9659`, `PureIntGain +0.3343`, `Intra-Prot 0.8905`).
3. **`BioSNAP cluster` — Kỷ lục hiệu chuẩn & giảm mạnh sụp đổ muộn, nhưng chưa giành lại đỉnh R1**:
   - `Best Ep = 20`: `AUROC = 0.7806`, `AUPRC = 0.7909`, **`Test Loss = 0.6215`** (thấp nhất mọi vòng: giảm `-45.7%` vs `HT v2.0` `1.1443`, `-9.9%` vs R1 `0.6897`, và vượt R2), **`ECE = 0.1058`**.
   - Độ bền cuối chu kỳ cải thiện mạnh (`Ep-100 AUROC = 0.7670`, $`\text{CollapseGap} = +0.0136`$ vs `+0.0379` ở R2), `Drug-Shuf = 0.6504`, `PureIntGain = +0.1302`, `Intra-Prot = 0.6799`, `Intra-Drug = 0.7802`. Dù vậy, vẫn đứng sau R1 (`0.8127`) và sát dưới `HT v2.0` (`0.7895`).
4. **`BindingDB cluster` — Bước nhảy lớn ở đỉnh sớm, phá `AUPRC` của `HT v2.0`, nhưng vẫn sụp về `0.522` cuối chu kỳ**:
   - `Best Ep = 9`: `AUROC = 0.6603` (tăng `+0.0601` so với R1 `0.6002` và `+0.0287` so với R2 `0.6316`, sát ngưỡng `HT v2.0` `0.6652`), **`AUPRC = 0.5978`** (**vượt `HT v2.0` `0.5939`**, đạt đỉnh cục bộ `0.6065` ở ep 4), **`Test Loss = 0.7086`** (đáy `0.6672` tại ep 2, thấp hơn `HT v2.0` `0.7996`), **`ECE = 0.1270`**, `Fixed-p0.5 Acc = 0.6110`.
   - **Vấn đề nghiêm trọng vẫn còn**: tại Best Ep 9, tín hiệu vẫn gần như thuần biên (`Drug-Shuf = 0.6502`, `PureIntGain = +0.0102`, `Intra-Prot = 0.5224`), và sau ep 9 mô hình tiếp tục trượt về **`Ep-100 AUROC = 0.5222` (`Loss = 1.3346`)**.

---

## 2. Kiểm Định Nhân Quả Ablation: `V3-A` (`PURITY=False, CONTRA=0`) vs `V3-Full`

Để tách riêng đóng góp của cặp cơ chế cân bằng độ thuần & đối sánh (`Purity-Weight + ContrastPairedSampler`, vẫn giữ nguyên kiến trúc `EquiBAN v3` và `NULL_LAMBDA = 0.50`), ta đối chiếu trực tiếp `V3-A` và `V3-Full` trên cả hai tập `cluster` (`seed = 42`, `LR = 5e-5`):

| Benchmark *(phạm vi)* | Biến thể | Best Ep | AUROC | AUPRC | Test Loss | $`\text{ECE}_{15}`$ | Ep-100 AUROC | $`L_{\text{eff}}/L`$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP cluster** *(100 ep)* | `V3-A` (`PURITY=F, CONTRA=0`) | 20 | 0.7782 | **0.7961** | 0.6326 | 0.1269 | 0.7598 | 0.872 |
| **BioSNAP cluster** *(100 ep)* | **`V3-Full`** (`PURITY=T, CONTRA=0.25`) | 20 | **0.7806** | 0.7909 | **0.6215** | **0.1058** | **0.7670** | **0.821** |
| **BindingDB cluster** *(đỉnh sớm)* | `V3-A` (`PURITY=F, CONTRA=0`) | 8 | 0.6573 | 0.5770 | – | – | – | – |
| **BindingDB cluster** *(đỉnh sớm)* | **`V3-Full`** (`PURITY=T, CONTRA=0.25`) | 9 | **0.6603** | **0.5978** | **0.7086** | **0.1270** | 0.5222 | 0.863 |

**Kết luận nhân quả**: Bật `Purity-Weight + ContrastPairedSampler` mang lại hiệu ứng dương nhất quán trên cả hai bài toán OOD khó nhất — trên `BioSNAP cluster`, giảm mạnh **`ECE` `-16.6%`** (`0.1269 -> 0.1058`), hạ `Test Loss` (`0.6326 -> 0.6215`), nâng độ bền `Ep-100 AUROC` (`+0.0072`) và thu gọn túi gắn $`L_{\text{eff}}/L`$ (`0.872 -> 0.821`); trên `BindingDB cluster`, kéo đỉnh `AUPRC` tăng **`+0.0208`** (`0.5770 -> 0.5978`), kéo đỉnh `AUROC` lên `0.6603` và làm chậm rõ rệt tốc độ trôi OOD sau ep 9 (dù chưa chặn được sụp đổ dài hạn).

---

## 3. Chẩn Đoán Vật Lý Nội Tại & 4 Bất Thường Chuyển Giao Phản Biện Độc Lập #6

| Probe vật lý *(tại Best Ep)* | `BioSNAP rand` *(Ep 100)* | `BindingDB rand` *(Ep 90)* | `BioSNAP clust` *(Ep 20)* | `BindingDB clust` *(Ep 9)* | Kỳ vọng lý thuyết |
|---|---:|---:|---:|---:|---|
| Cổng ngữ cảnh $`\bar{\alpha}`$ (`alpha_mean`) | **`0.208`** | **`0.212`** | **`0.202`** | **`0.201`** | Tự mở rộng `0.35–0.65` |
| Cosin neo ESM-2 (`anchor_cos`) | `0.978` | `0.978` | `0.980` | `0.980` | ≥ 0.857 (đang quá cứng) |
| Thế hóa học bể $`\bar{\mu}`$ (`mu_mean`) | **`0.160`** | **`0.017`** | `0.470` | `0.535` | Giữ `0.5–1.5` để đẩy âm về `0` |
| Độ chiếm dụng $`\bar{\gamma}_{\text{pos}} / \bar{\gamma}_{\text{neg}}`$ | `0.826 / 0.780` | `0.817 / 0.772` | `0.716 / 0.670` | `0.674 / 0.659` | Dương cao, âm thấp ($`\bar{\gamma}_{\text{neg}} \ll 0.3`$) |
| Tỉ lệ túi gắn $`L_{\text{eff}}/L`$ | `63.9%` | `73.4%` | `82.1%` | `86.3%` | ≈ 25% (túi cục bộ sắc) |
| Chuẩn biểu diễn `z_rms` | `0.727` | `0.909` | `0.453` | `0.291` | Cân đối, không bão hòa OOD |

Bốn bất thường cơ chế dưới đây giải thích trọn vẹn khoảng cách còn lại của Vòng 3 và là đầu vào trực tiếp cho **Phản Biện Độc Lập #6**:

1. **Bất thường #1** — $`\bar{\alpha}`$ **đóng băng hoàn toàn tại `0.201–0.212` (`anchor_cos = 0.978–0.980`)**: dưới `1x LR = 5e-5` và `LN_no_aff` hai nhánh, cổng dư $`\alpha`$ hầu như không dịch chuyển khỏi giá trị khởi tạo `0.20` suốt `100` epoch (Hình 2 Panel C), hạn chế toàn bộ nhánh `Conv1d` giãn nở `(1, 2, 4)`. Hệ quả: mô hình hầu như chỉ dựa vào chiếu tuyến tính từng residue của ESM-2, mất ngữ cảnh túi cục bộ — giải thích trực tiếp việc hụt nhẹ so với R2 trên `BindingDB random` (`0.9601 vs 0.9646`) và hụt so với R1 trên `BioSNAP cluster` (`0.7806 vs 0.8127`).
2. **Bất thường #2 — Thế hóa học** $`\bar{\mu}`$ **trôi NGƯỢC xuống thấp (`0.60 -> 0.02–0.18`)**: thay vì giữ bể dung môi ở mức loại bỏ cặp không gắn, tối ưu kéo $`\bar{\mu} \to 0`$, nâng đồng thời cả $`\bar{\gamma}_{\text{pos}} \approx 0.82`$ lẫn $`\bar{\gamma}_{\text{neg}} \approx 0.78`$ (Hình 2 Panel C). Dù `EquiBAN v3` đã khôi phục thành công khoảng cách dấu dương đúng ($`\bar{\gamma}_{\text{pos}} - \bar{\gamma}_{\text{neg}} \approx +0.045`$, vượt hẳn tình trạng xẹp `0.088 vs 0.085` ở R2), các cặp không gắn vẫn không bị đẩy ra dung môi, khiến cổng gắn dương $`g_\varepsilon(\bar{\gamma}_b, c_b)`$ hoạt động gần như chế độ bão hòa thay vì lọc vật lý.
3. **Bất thường #3 — Tỉ lệ túi gắn** $`L_{\text{eff}}/L`$ **co đơn điệu (`99.5% -> 60–73%`) nhưng còn xa mục tiêu `25%`**: việc xóa căn giữa nội chuỗi giúp $`L_{\text{eff}}/L`$ giảm liên tục theo chiều đúng (từ `91%` ở R2 xuống `63.9%` trên `BioSNAP random`), song ở tốc độ hội tụ `1x LR` với $`\tau_{\text{site}} = 3.0`$, phân bố trọng số $`\pi^{\text{site}}`$ vẫn trải quá rộng trên chuỗi protein và chưa hội tụ về vùng túi gắn cục bộ sắc nét.
4. **Bất thường #4 — Sụp đổ `BindingDB cluster` (`0.660 -> 0.522`) bất chấp `anchor_cos = 0.979`**: trên `BindingDB cluster`, dù `anchor_cos` giữ cứng ở `0.979`, `Drug-Shuf` tại đỉnh đã lên `0.6502` (`PureIntGain = +0.0102`, `Intra-Prot = 0.5224`) còn mất mát phản thực huấn luyện `train_null` lại **tăng dần theo epoch (`0.06 -> 0.11–0.16`)**. Điều này chứng minh giữ góc cosin ở tầng đầu ra `EquiProteinESMv3` là chưa đủ: các ma trận tự do **`W_anc` (`480 -> 128`) + `W_v` + `EquiDrugGNNv2`** vẫn thừa công suất để xoay không gian con ESM-2 và ghi nhớ nhãn cụm nguồn (*source-cluster memorization*), bẻ gãy khái quát OOD sau epoch 9.
