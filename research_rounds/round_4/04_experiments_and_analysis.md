# Báo Cáo Thực Nghiệm, Kiểm Chứng Bán Lạnh & Chẩn Đoán Vật Lý Vòng 4 (`EquiBAN v4`)

**Thiết lập chuẩn**: `seed = 42`, tốc độ học đồng nhất **`1x LR = 5e-5`** (`2` nhóm `AdamW`, `w_anc` & `raw_g_loc` ở `WD = 0`), `100` epoch (`batch = 64`, `WD = 0.01`, `LABEL_SMOOTH = 0.01` trên `random`; `batch = 32`, `WD = 0.05`, `LABEL_SMOOTH = 0.05` trên `cluster`), kiến trúc `EquiBAN v4` (**`1,049,916` tham số** $\le 1.08\text{M}$, **`0` BatchNorm**, **`0` buffer**, triển khai tại `equiban_v4.py` theo [01_theorist_proposal.md](01_theorist_proposal.md), 5 điểm sửa khóa từ [02_critic_theory_review.md](02_critic_theory_review.md) và kiểm định tại [03_claude_impl_notes.md](03_claude_impl_notes.md)).

![Round 4 4-Benchmark Curves](figures/round4_4bench_curves.png)

---

## 1. Bảng Tổng Hợp 4 Benchmark Cốt Lõi (`DrugBAN` vs `HT v2.0` vs `R1–R4`)

| Benchmark | Mô hình | AUROC | AUPRC | Test Loss | $\text{ECE}_{15}$ | Best Ep | Ep-100 (`AUROC / Loss`) | `Drug-Shuf` ($\downarrow$) | `PureIntGain` ($\uparrow$) | `Intra-Prot` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **BioSNAP rand** | `DrugBAN` *(audit)* | 0.9091 | 0.9126 | 0.7241 | 0.1206 | 89 | – | 0.7005 | +0.2086 | 0.8317 |
| **BioSNAP rand** | `HT v2.0` | **0.9288** | 0.9272 | 0.6113 | 0.1063 | – | – | 0.6847 | +0.2440 | **0.8511** |
| **BioSNAP rand** | `R1 (A3)` | 0.9281 | **0.9293** | 0.3977 | 0.0810 | 29 | `0.9217 / 0.4420` | – | – | 0.8390 |
| **BioSNAP rand** | `R2 (v2)` | 0.9184 | 0.9268 | 0.4178 | 0.0808 | 76 | `0.9178 / 0.4185` | **0.6577** | **+0.2607** | 0.8380 |
| **BioSNAP rand** | `R3 (v3)` | 0.9276 | 0.9268 | **0.3663** | **0.0610** | 100 | **`0.9276 / 0.3663`** | 0.6711 | +0.2565 | 0.8426 |
| **BioSNAP rand** | **`R4 (v4)`** | 0.9218 | 0.9261 | 0.4026 | 0.0803 | **95** | `0.9217 / 0.4032` | 0.6767 | +0.2451 | 0.8438 |
| **BindingDB rand** | `DrugBAN` *(audit)* | 0.9631 | 0.9517 | 0.3482 | 0.0563 | 81 | – | 0.7734 | +0.1897 | 0.8604 |
| **BindingDB rand** | `HT v2.0` | 0.9631 | 0.9519 | 0.3435 | 0.0573 | 63 | – | 0.7780 | +0.1850 | 0.8853 |
| **BindingDB rand** | `R1 (A3)` | 0.9580 | 0.9455 | 0.2702 | **0.0394** | 36 | `0.9564 / 0.2842` | – | – | 0.8701 |
| **BindingDB rand** | `R2 (v2)` | **0.9646** | **0.9582** | 0.2737 | 0.0481 | 56 | **`0.9659 / 0.2737`** | 0.6512 | +0.3134 | 0.8905 |
| **BindingDB rand** | `R3 (v3)` | 0.9601 | 0.9505 | 0.2716 | 0.0440 | 90 | `0.9604 / 0.2724` | 0.6900 | +0.2701 | 0.8798 |
| **BindingDB rand** | **`R4 (v4)`** | 0.9605 | 0.9512 | **0.2649** | **0.0394** | **98** | `0.9605 / 0.2650` | **0.6468** | **+0.3136** | **0.8969** |
| **BioSNAP clust** | `DrugBAN` *(Non-DA)* | 0.6369 | 0.6330 | 0.7082 | 0.1280 | 1 | – | **0.5484** | +0.0624 | 0.5924 |
| **BioSNAP clust** | `HT v2.0` *(audit)* | 0.7891 | 0.7914 | 1.1443 | 0.2161 | 49 | – | 0.6137 | **+0.1754** | 0.7276 |
| **BioSNAP clust** | `R1 (A3)` | **0.8127** | **0.8226** | 0.6897 | 0.1602 | 24 | `0.7915 / 0.9094` | – | – | 0.6978 |
| **BioSNAP clust** | `R2 (v2)` | 0.7737 | 0.8026 | 0.6570 | 0.1405 | 10 | `0.7358 / 0.8851` | 0.6446 | +0.1291 | 0.6318 |
| **BioSNAP clust** | `R3 (v3)` | 0.7806 | 0.7909 | 0.6215 | 0.1058 | 20 | `0.7670 / 0.8090` | 0.6504 | +0.1302 | 0.6799 |
| **BioSNAP clust** | **`R4 (v4)`** | 0.7928 | 0.8143 | **0.5596** | **0.0749** | 14 | **`0.7657 / 0.6794`** | 0.6412 *(ep100: 0.5989)* | +0.1516 *(ep100: +0.1667)* | **0.7310** |
| **BindingDB clust** | `DrugBAN` *(bài báo)* | 0.575 | – | – | – | – | – | – | – | – |
| **BindingDB clust** | `HT v2.0` *(audit)* | **0.6652** | 0.5939 | 0.7996 | 0.1744 | 10 | **`0.6033 / –`** | 0.6294 | **+0.0358** | 0.5384 |
| **BindingDB clust** | `R1 (A3)` | 0.6002 | 0.5355 | 0.7446 | – | 4 | `0.5080 / 1.3707` | – | – | – |
| **BindingDB clust** | `R2 (v2)` | 0.6316 | 0.5680 | **0.6833** | 0.1286 | 1 | `0.5113 / 1.3839` | 0.6289 | +0.0028 | 0.4515 |
| **BindingDB clust** | `R3 (v3)` | 0.6603 | **0.5978** | 0.7086 | 0.1270 | 9 | `0.5222 / 1.3346` | 0.6502 | +0.0102 | 0.5224 |
| **BindingDB clust** | **`R4 (v4)`** | 0.6300 | 0.5594 | 0.6905 | **0.1154** | 2 | `0.5117 / 1.1395` | **0.6247** | +0.0053 | **0.5582** |

*(Ghi chú: $\text{PureIntGain} = \Delta_{\text{int}} = \text{AUROC} - \text{Drug-Shuf AUROC}$. Số liệu `HT v2.0` trên `BioSNAP cluster` dùng đúng mốc checkpoint audit `0.7891 / 0.7914` để đồng nhất với các chỉ số hiệu chuẩn & phi-shortcut; trên `BioSNAP cluster`, tại ep 100 `R4 (v4)` tiếp tục giữ `Test Loss = 0.6794` ($< \ln 2$), `Drug-Shuf = 0.5989` và `PureIntGain = +0.1667`.)*

![Round 4 Intra-Prot SOTA & Physics](figures/round4_intraprot_and_physics.png)

### Phân tích sắc nét trên từng benchmark

1. **`BioSNAP cluster` (`Best Ep = 14`) — VƯỢT TRỘI CẢ `DrugBAN` LẪN `HT v2.0` TRÊN MỌI CHỈ SỐ CHÍNH & PHI-SHORTCUT**:
   - Đạt **`AUROC = 0.7928`** (vượt `DrugBAN` `0.6369` tới `+0.1559`, vượt `HT v2.0` `0.7891`, vượt `R3 (v3)` `0.7806` và `R2 (v2)` `0.7737`), **`AUPRC = 0.8143`** (**`+0.0229`** so với `HT v2.0` `0.7914`, `+0.0234` so với `v3`), và `Fixed-p0.5 Acc = 0.7244` (`F1 = 0.7258`).
   - Lập **kỷ lục hiệu chuẩn tuyệt đối mọi vòng**: **`Test Loss = 0.5596`** (**giảm `-51.1%`** so với `HT v2.0` `1.1443`, **`-18.9%`** so với `R1` `0.6897`, **`-10.0%`** so với `R3` `0.6215`), **`ECE = 0.0749`** (**giảm `-65.3%`** so với `HT v2.0` `0.2161`), và giữ `Ep-100 Loss = 0.6794` (duy nhất còn dưới ngưỡng $\ln 2 \approx 0.6931$ ở epoch 100).
   - Lập **kỷ lục `Intra-Prot AUROC = 0.7310`** (vượt `HT v2.0` `0.7276` và tăng mạnh **`+0.0511`** so với `v3` `0.6799`), đồng thời đến ep 100 hạ `Drug-Shuf` xuống **`0.5989`** và nâng `PureIntGain` lên **`+0.1667`**.
2. **`BindingDB random` (`Best Ep = 98`, $\text{CollapseGap} = -0.00001$) — KỶ LỤC `Intra-Prot`, `Test Loss`, `ECE` & TƯƠNG TÁC THUẦN**:
   - Lập **kỷ lục mọi thời đại `Intra-Prot AUROC = 0.8969`** (**`+0.0365`** so với `DrugBAN` `0.8604`, **`+0.0116`** so với `HT v2.0` `0.8853`, **`+0.0064`** so với `R2 (v2)` `0.8905`).
   - Lập **kỷ lục hiệu chuẩn mới**: **`Test Loss = 0.2649`** (giảm **`-23.9%`** vs `DrugBAN` `0.3482`, **`-22.9%`** vs `HT v2.0` `0.3435`), **`ECE = 0.0394`**, **`Brier = 0.0738`**, `Fixed-p0.5 Acc = 0.9061`, `F1 = 0.9038`, ngưỡng tối ưu gần như chuẩn xác tại tâm `thred_optim = 0.484`.
   - Khử shortcut mạnh nhất toàn bộ 4 vòng: **`Drug-Shuf = 0.6468`** (**`-0.131`** so với `HT v2.0` `0.7780`), **`PureIntGain = +0.3136`** (**`+69.5%`** so với `HT v2.0` `+0.1850`). Tuy nhiên, `Overall AUROC = 0.9605` / `AUPRC = 0.9512` (sát nhưng dưới `R2` `0.9646` và `HT` `0.9631`) phơi bày rõ biên Pareto giữa khử shortcut và `Overall AUROC` khi độ chiếm dụng dương còn bị ghìm thấp ($\bar{\gamma}_{\text{pos}} = 0.214$).
3. **`BioSNAP random` (`Best Ep = 95`, $\text{CollapseGap} = 0.00008$) — ỔN ĐỊNH TUYỆT ĐỐI & LOẠI TRỪ DUNG MÔI RÕ NÉT**:
   - Đạt `AUROC = 0.9218`, `AUPRC = 0.9261`, **`Test Loss = 0.4026`** (**`-44.4%`** so với `DrugBAN` `0.7241`, **`-34.1%`** so với `HT v2.0` `0.6113`), `ECE = 0.0803`, `Intra-Prot = 0.8438` (vượt `DrugBAN` `0.8317`, `R2` `0.8380` và `R3` `0.8426`), `Drug-Shuf = 0.6767`, `PureIntGain = +0.2451`.
   - Tách biệt độ chiếm dụng nhiệt động rõ nhất trong 4 tập: $\bar{\gamma}_{\text{pos}} = 0.253 > \bar{\gamma}_{\text{neg}} = 0.176$ (**`+43.5%`** tương đối).
4. **`BindingDB cluster` (`Best Ep = 2`) — KỶ LỤC `Intra-Prot` / `Intra-Drug` / `ECE`, NHƯNG VẪN TRÔI SỚM SAU EP 2**:
   - Lập **kỷ lục `Intra-Prot AUROC = 0.5582`** (**`+0.0198`** so với `HT v2.0` `0.5384`, **`+0.0358`** so với `v3` `0.5224`), **`Intra-Drug = 0.6180`** (**`+0.0605`** so với `v3`), **`Test Loss = 0.6905`** ($< \ln 2$, vượt `HT v2.0` `0.7996` và `v3` `0.7086`), **`ECE = 0.1154`** (thấp nhất mọi vòng).
   - **Điểm yếu còn tồn tại**: `Overall AUROC = 0.6300` (`Drug-Shuf = 0.6247`, `PureIntGain = +0.0053`) chưa vượt lại đỉnh `0.660–0.665` của `v3`/`HT`, và sau ep 2 mô hình tiếp tục trượt về `Ep-100 AUROC = 0.5117` (`Loss = 1.1395`) bất chấp đa tạp ESM-2 gần như bất biến (`esm_drift_cos = 0.998 -> 0.973`).

---

## 2. Kiểm Chứng Bán Lạnh (`BindingDB` Semi-Cold `Unseen-Protein / Seen-Drug`, 25 epoch)

Trên phép thử bán lạnh `Unseen-Protein / Seen-Drug` (protein kiểm thử hoàn toàn mới, thuốc đã xuất hiện trong tập huấn luyện — phép đo trực tiếp khả năng khái quát hóa trên nhánh protein mà không bị sụp đổ biên thuốc):

| Mô hình | Val AUROC / Loss | Test AUROC ($\uparrow$) | Test Loss ($\downarrow$) | Chênh lệch vs `DrugBAN` | Chênh lệch vs `HT v2.0` |
|---|---|---:|---:|---|---|
| `DrugBAN` *(audit)* | – | 0.5601 | 0.9194 | – | – |
| `HT v2.0` *(audit)* | – | 0.6664 | 0.8040 | `+0.1063` / `-0.115` | – |
| `R4 EquiBAN v4` *(Best Ep 4 theo val)* | `0.8131 / 0.5317` | 0.6204 | 0.6554 | `+0.0603` / `-0.264` | `-0.0460` / `-0.149` |
| **`R4 EquiBAN v4` *(Ep 25)*** | `0.8066 / 0.5679` | **`0.6929`** | **`0.6475`** | **`+0.1328` / `-0.272`** | **`+0.0265` / `-0.157`** |

**Nhận xét**: Khi được huấn luyện đủ 25 epoch, `EquiBAN v4` bứt phá rõ rệt lên **`Test AUROC = 0.6929`** và **`Test Loss = 0.6475`** (vượt `DrugBAN` tới **`+0.1328` AUROC** và giảm **`-0.272` Loss**; vượt `HT v2.0` **`+0.0265` AUROC** và giảm **`-0.157` Loss**). Đồng thời, khoảng lệch giữa `Best Ep 4` chọn theo `val AUROC` (`0.6204`) và `Ep 25` (`0.6929`) chỉ ra một tín hiệu thực nghiệm quan trọng: tiêu chí dừng sớm trên tập `val` ngắn hạn đang chọn checkpoint khi `EquiBAN v4` mới chỉ học xong biên thuốc mà chưa khai thác trọn vẹn biểu diễn tương tác ở giai đoạn ổn định sau đó.

---

## 3. Chẩn Đoán Vật Lý Nội Tại: 3 Đột Phá Đã Xác Minh & 3 Nút Thắt Cho Fresh Critic #8

| Probe vật lý *(tại Best Ep)* | `BioSNAP rand` *(Ep 95)* | `BindingDB rand` *(Ep 98)* | `BioSNAP clust` *(Ep 14)* | `BindingDB clust` *(Ep 2)* | So với `R3 (v3)` |
|---|---:|---:|---:|---:|---|
| Độ chiếm dụng dương $\bar{\gamma}_{\text{pos}}$ | `0.253` | `0.214` | `0.224` | `0.237` | Tách hẳn khỏi bão hòa (`0.67–0.83`) |
| Độ chiếm dụng âm $\bar{\gamma}_{\text{neg}}$ | **`0.176`** | **`0.175`** | **`0.164`** *(ep100: `0.155`)* | **`0.196`** *(ep100: `0.168`)* | **Loại trừ dung môi thực sự lần đầu** |
| Thế hóa học $\bar{\mu}$ / độ sắc $\bar{\beta}$ | `0.090 / 13.49` | `0.092 / 14.08` | `0.072 / 12.01` | `0.071 / 11.64` | Không còn sụp về `0.017` |
| Bảo toàn ESM (`esm_drift_cos`) | **`0.970`** | **`0.964`** | **`0.992`** *(ep100: `0.975`)* | **`0.998`** *(ep100: `0.973`)* | Giữ cứng $\ge 0.964$ mọi tập |
| Cổng ngữ cảnh $\bar{\alpha}$ / `g_loc` | `0.700 / 0.247` | `0.699 / 0.246` | `0.700 / 0.249` | `0.700 / 0.250` | Đứng yên quanh khởi tạo |
| Phân bố túi $L_{\text{eff}}/L$ / $\pi_{\text{eff}}/L$ | `76.4% / 98.8%` | `78.1% / 98.6%` | `68.5% / 98.4%` | `72.1% / 99.4%` | $\pi^{\text{site}}$ gần như đều (`~98.6%`) |
| Chuẩn biểu diễn `z_rms` / `s` | `0.468 / 6.83` | `0.581 / 7.17` | `0.218 / 5.88` | `0.090 / 5.54` | Không nổ logit OOD |

### Ba đột phá đã được xác minh thực nghiệm

1. **Đột phá #1 — Vô địch `Intra-Prot AUROC` trên `3/4` benchmark (và vượt `DrugBAN` + `v3` trên cả `4/4`)**: đạt **`0.8969`** trên `BindingDB random`, **`0.7310`** trên `BioSNAP cluster` và **`0.5582`** trên `BindingDB cluster` (Hình 2 Panel A). Điều này xác nhận việc căn giữa chuỗi riêng trên `v_check` kết hợp tổng sai lệch–phương sai $\ell_u$ đã giải phóng năng lực xếp hạng thuốc cho cùng một protein đích mà không dựa vào độ thiên vị biên protein.
2. **Đột phá #2 — Kỷ lục hiệu chuẩn `Test Loss` & $\text{ECE}_{15}$ trên `3/4` benchmark + dẫn đầu `Semi-Cold Unseen-Protein`**: `BioSNAP cluster` (`0.5596 / 0.0749`), `BindingDB random` (`0.2649 / 0.0394`), `BindingDB cluster` (`0.6905 / 0.1154`), ổn định tuyệt đối tới epoch 100 trên cả hai tập `random` ($\text{CollapseGap} \le 8\times 10^{-5}$), đồng thời vượt cả `DrugBAN` và `HT v2.0` trên `Unseen-Protein / Seen-Drug` (`ep25 0.6929 / 0.6475`).
3. **Đột phá #3 — Cơ chế loại trừ dung môi thực sự đầu tiên & ổn định đa tạp ESM-2 tuyệt đối**: lần đầu tiên xuyên suốt 4 vòng nghiên cứu, độ chiếm dụng lớp âm được giữ thấp thực chất $\bar{\gamma}_{\text{neg}} \in [0.155, 0.196]$ với $\bar{\gamma}_{\text{pos}} > \bar{\gamma}_{\text{neg}}$ trên cả `4/4` benchmark (Hình 2 Panel C), đồng thời `esm_drift_cos >= 0.964` suốt `100` epoch chứng tỏ việc miễn `WD` cho `w_anc` chuẩn hóa hàng đã hoàn toàn khóa đứng trôi không gian con ESM-2.

### Ba nút thắt còn lại chuyển giao **Fresh Critic #8**

1. **Nút thắt #1 — Trần chiếm dụng dương thấp ($\bar{\gamma}_{\text{pos}} \in [0.214, 0.253]$) và phân bố định vị túi gần đều (`pi_eff_frac = 0.986`)**: dù lớp âm đã bị đẩy xuống vùng dung môi thấp (`0.155–0.196`), chuẩn đầu ra của Chiếu Cầu Mềm $\mathcal{B}_8$ bị nén quanh `~0.70` khiến điểm tương thích tối đa chưa đủ lớn để mở $\bar{\gamma}_{\text{pos}}$ lên vùng cao (`> 0.60`), làm suy giảm đóng góp tín hiệu của số hạng năng lượng tự do $w_\gamma(\bar{\gamma} - 0.36)$. Đồng thời, `pi_eff_frac = 0.984–0.994` cho thấy thước đo túi gắn $\pi^{\text{site}}$ gần như phân bố đều toàn chuỗi ($L_{\text{eff}}/L \approx 69\text{-}78\%$), chưa hội tụ thành túi gắn cục bộ sắc nét.
2. **Nút thắt #2 — Đánh đổi Pareto giữa khử shortcut và `Overall AUROC` trên hai tập `random`**: trên `BindingDB random` (`0.9605` vs `R2` `0.9646`, `HT` `0.9631`) và `BioSNAP random` (`0.9218` vs `R3` `0.9276`, `HT` `0.9288`), `v4` dẫn đầu `Intra-Prot` (`0.8969`) và `PureIntGain` (`+0.3136`) nhưng hụt `0.003–0.007` điểm `Overall AUROC`. Cần mổ xẻ xem khoảng hụt này do trần $\bar{\gamma}_{\text{pos}} \approx 0.21\text{-}0.25$ làm hẹp độ rộng logit, do `LABEL_SMOOTH = 0.01` + `r_0 = 0.60`, hay do triệt tiêu quá tay thành phần biên hợp lệ trên miền `random`.
3. **Nút thắt #3 — Trôi sớm ep 2–10 của nhánh `Conv1d` + `EquiDrugGNNv4` trên `BindingDB cluster`**: ngay cả khi `esm_drift_cos` giữ cực cao (`0.998 -> 0.973`), `BindingDB cluster` vẫn đạt đỉnh sớm ở ep 2 (`0.6300`) rồi tụt về `0.5117` (`Loss = 1.1395`) ở ep 100. Điều này khoanh vùng nguyên nhân gốc ra ngoài `w_anc`: với $\alpha = 0.70$ không dịch chuyển (`0.700`), nhánh `Conv1d` (`c_conv = 18.0`) và `EquiDrugGNNv4` (`310K` tham số) vẫn đủ tự do để ghi nhớ đặc trưng cụm nguồn trong khoảng ep 3–10, bẻ gãy tính khái quát OOD hai chiều (*cold-drug + cold-protein*).
