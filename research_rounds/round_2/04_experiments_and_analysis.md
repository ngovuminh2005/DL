# Báo Cáo Thực Nghiệm, Hóa Giải Nghịch Lý & Ablation Vòng 2 (`EquiBAN v2`)

**Thiết lập chuẩn**: `seed = 42`, `LR = 5e-5`, `100` epoch (`batch = 64` cho `random`, `32` cho `cluster`), kiến trúc `EquiBAN v2` (**`1,045,626` tham số** ≤ 1.08M, **`0` BatchNorm**, **`0` buffer**, $`\lambda_{\text{null}} = 0.50`$, `LABEL_SMOOTH = 0.0`, triển khai tại `equiban_v2.py` theo [01_theorist_proposal.md](01_theorist_proposal.md) và 6 hiệu chỉnh từ [02_critic_theory_review.md](02_critic_theory_review.md)). Toàn bộ số liệu baseline `DrugBAN` và `HaTinh v2.0` lấy từ kiểm định trực tiếp checkpoint gốc (`audit.json`); số liệu `EquiBAN v1` lấy từ [../round_1/05_experiments_and_analysis.md](../round_1/05_experiments_and_analysis.md).

![Tổng kết Thực nghiệm, Phá Nghịch lý BindingDB Random & Ablation Vòng 2 (EquiBAN v2)](figures/round2_full_diagnostics.png)

---

## 1. Bảng 1 — Tổng Kết 4 Benchmark (`seed = 42`, `LR = 5e-5`, `1.046M` tham số)

| Benchmark | Mô hình | AUROC | AUPRC | Acc *(opt / `p = 0.5`)* | F1 | Sens / Spec | Test Loss | $`\text{ECE}_{15}`$ | Best Ep | Ep-100 (`AUROC / Loss`) | `Drug-Shuf` (↓) | $`\Delta_{\text{int}}`$ (↑) | $`\text{AUROC}_{\text{intra-P}}`$ |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| **BindingDB rand** | `DrugBAN` *(audit)* | 0.9631 | 0.9517 | `0.9065 / –` | – | – | 0.3482 | 0.0563 | 81 | – | 0.7734 | +0.1897 | 0.8604 |
| **BindingDB rand** | `HaTinh v2.0` | 0.9631 | 0.9519 | `0.9093 / –` | – | – | 0.3435 | 0.0573 | 63 | – | 0.7780 | +0.1850 | 0.8853 |
| **BindingDB rand** | `EquiBAN v1` (R1) | 0.9580 | 0.9455 | `0.9009 / –` | 0.9009 | `0.9008 / 0.9011` | **0.2702** | **0.0394** | 36 | `0.9564 / 0.2842` | – | – | 0.8701 |
| **BindingDB rand** | **`EquiBAN v2` (R2)** | **0.9646** | **0.9582** | **`0.9098 / 0.9098`** | **0.9081** | **`0.9148 / 0.9026`** | 0.2737 | 0.0481 | 56 | **`0.9659 / 0.2737`** | **0.6512** | **+0.3134** | **0.8905** |
| **BioSNAP rand** | `DrugBAN` *(audit)* | 0.9091 | 0.9126 | `0.8389 / –` | – | – | 0.7241 | 0.1206 | 89 | – | 0.7005 | +0.2086 | 0.8317 |
| **BioSNAP rand** | `HaTinh v2.0` | **0.9288** | 0.9272 | `0.8667 / –` | – | – | 0.6113 | 0.1063 | – | – | 0.6847 | +0.2440 | **0.8511** |
| **BioSNAP rand** | `EquiBAN v1` (R1) | 0.9281 | **0.9293** | **`0.8671 / –`** | **0.8663** | `0.8729 / 0.8614` | **0.3977** | 0.0810 | 29 | `0.9217 / 0.4420` | – | – | 0.8390 |
| **BioSNAP rand** | **`EquiBAN v2` (R2)** | 0.9184 | 0.9268 | `0.8618 / 0.8584` | 0.8633 | `0.8506 / 0.8730` | 0.4178 | **0.0808** | 76 | **`0.9178 / 0.4185`** | **0.6577** | **+0.2607** | 0.8380 |
| **BioSNAP clust** | `DrugBAN` *(Non-DA)* | 0.6369 | 0.6330 | `0.5766 / –` | – | – | 0.7082 | **0.1280** | 1 | – | **0.5484** | +0.0624 | 0.5924 |
| **BioSNAP clust** | `HaTinh v2.0` | 0.7895 | 0.7920 | `0.7089 / –` | – | – | 1.1443 | 0.2161 | 49 | – | 0.6137 | **+0.1754** | **0.7276** |
| **BioSNAP clust** | `EquiBAN v1` (R1) | **0.8127** | **0.8226** | **`0.7552 / –`** | **0.7533** | `0.7633 / 0.7473` | 0.6897 | 0.1602 | 24 | **`0.7915 / 0.9094`** | – | – | 0.6978 |
| **BioSNAP clust** | **`EquiBAN v2` (R2)** | 0.7737 | 0.8026 | `0.6582 / 0.7155` | 0.7103 | `0.4757 / 0.8396` | **0.6570** | 0.1405 | 10 | `0.7358 / 0.8851` | 0.6446 | +0.1291 | 0.6318 |
| **BindingDB clust** | `DrugBAN` *(bài báo)* | 0.575 | – | – | – | – | – | – | – | – | – | – | – |
| **BindingDB clust** | `HaTinh v2.0` *(short.)* | **0.6652** | **0.5939** | `0.5835 / –` | – | – | 0.7996 | 0.1744 | 10 | `0.6033 / –` | 0.6294 | **+0.0358** | **0.5384** |
| **BindingDB clust** | `EquiBAN v1` (R1) | 0.6002 | 0.5355 | – | – | – | 0.7446 | – | 4 | `0.5080 / 1.3707` | – | – | – |
| **BindingDB clust** | **`EquiBAN v2` (R2)** | 0.6316 | 0.5680 | `0.5660 / 0.5408` | 0.6985 | `0.2361 / 0.9467` | **0.6833** | **0.1286** | 1 | `0.5113 / 1.3839` | 0.6289 | +0.0028 | 0.4515 |

(*Ghi chú*: $`\Delta_{\text{int}} = \text{AUROC} - \text{Drug-Shuf AUROC}`$ *là thặng dư tương tác thuần không-shortcut; trên `BindingDB cluster`, chỉ số `audit.json` của `HaTinh v2.0` là `0.6652 / 0.5939`, gần khớp `0.6664 / 0.5947` của báo cáo gốc.*)

### Kết quả nổi bật trên `BindingDB random` & hạn chế trên 3 benchmark còn lại

1. **Hóa giải trọn vẹn Nghịch lý `BindingDB random` (Hình Panel A & B)**:
   - Tại **Best Ep 56**, `EquiBAN v2` **vượt toàn diện cả `DrugBAN` lẫn `HaTinh v2.0` ở mọi chỉ số**: `AUROC = 0.9646` (phá trần `0.9631`), `AUPRC = 0.9582` (`+0.0063`), `Acc = 0.9098` (và `p=0.5 Acc = 0.9098`), `F1 = 0.9081`, `Sens = 0.9148`, `Spec = 0.9026`, `Test Loss = 0.2737` (**giảm `-20.3%`** so với `0.3435` của `HT v2.0`), $`\text{ECE}_{15} = 0.0481`$.
   - **Không hề overfit đến tận Epoch 100**: `Ep-100 AUROC = 0.9659`, `AUPRC = 0.9601`, `Test Loss = 0.2737`, `p=0.5 Acc = 0.9122`, độ sụp đổ $`\text{CollapseGap} = \text{AUROC}_{\text{best}} - \text{AUROC}_{\text{ep100}} = \mathbf{-0.0013}`$ (tiếp tục tăng nhẹ ở đuôi!).
   - **Cải thiện đến từ tương tác thật, không phải shortcut**: `Drug-Shuffled AUROC` rơi mạnh xuống **`0.6512`** (**giảm `-0.127`** so với `0.7780` của `HT v2.0`; đến Ep-100 còn `0.6316`), đẩy thặng dư tương tác thuần $`\Delta_{\text{int}} = \mathbf{+0.3134}`$ (**tăng `+69%`** so với `+0.1850` của `HT v2.0`, và đạt `+0.3343` ở Ep-100), đồng thời **`Intra-Prot AUROC = 0.8905`** vượt cả `DrugBAN` (`0.8604`) lẫn `HT v2.0` (`0.8853`).
2. **`BioSNAP random` — tương tác thuần cao nhất, 0 overfit, nhưng tụt nhẹ AUROC tổng**:
   - Đạt `AUROC = 0.9184` (`Ep-100 = 0.9178`, `CollapseGap = +0.0006` — 0 overfit), `AUPRC = 0.9268`, `Acc = 0.8618`, `Loss = 0.4178`, $`\text{ECE}_{15} = 0.0808`$.
   - Đáng chú ý, $`\Delta_{\text{int}} = \mathbf{+0.2607}`$ **cao nhất cả 3 phương pháp** (so với `+0.2440` của `HT v2.0` và `+0.2086` của `DrugBAN`) cùng `CM_Acc = 63.2%`, `CM_AUC = 0.6561`. Tuy vậy, AUROC tổng tụt **`-0.010`** so với `EquiBAN v1` (`0.9281`).
3. **`BioSNAP cluster` — hiệu chuẩn tốt hơn nhưng đánh mất đỉnh AUROC của Vòng 1**:
   - Đạt `Best Ep 10`: `AUROC = 0.7737`, `AUPRC = 0.8026`, `Test Loss = 0.6570` (thấp hơn `0.6897` của R1), `p=0.5 Acc = 0.7155`, sau đó trôi về `Ep-100 AUROC = 0.7358 / Loss = 0.8851`. Tụt **`-0.039`** AUROC so với kỷ lục R1 (`0.8127`).
4. **`BindingDB cluster` — sụp đổ ngay sau Epoch 1**:
   - `Best Ep 1` dừng ở `AUROC = 0.6316 / AUPRC = 0.5680 / Loss = 0.6833`, toàn bộ là tín hiệu biên thuần túy (`Drug-Shuf = 0.6289`, `Pure Int. Gain = +0.0028`, `Intra-Prot AUROC = 0.4515`), rồi sụp về `Ep-100 AUROC = 0.5113 / Loss = 1.3839` (`CollapseGap = +0.1204`).

---

## 2. Bảng 2 — Bằng Chứng Nhân Quả Từ 4 Ablation Vòng 2 (`B1` & `B2`)

Hai thí nghiệm cắt lớp chuẩn đối chứng được chạy trọn `100` epoch cùng `seed = 42`:
- **`B1: No Null`** ($`\lambda_{\text{null}} = 0.0`$, `1,045,626` tham số): giữ nguyên kiến trúc `EquiBAN v2`, chỉ tắt hàm mất mát *Non-Cognate Null Grounding*.
- **`B2: Core DrugGCNLN`** ($`\lambda_{\text{null}} = 0.50`$, `845,138` tham số): thay `EquiDrugGNNv2` bằng bộ mã hóa đồ thị đơn giản `DrugGCNLN` (LayerNorm) để kiểm định xem sụp đổ cold-start có đến từ `EquiDrugGNNv2` hay không.

| Benchmark | Biến thể | Tham số | $`\lambda_{\text{null}}`$ | Best AUROC *(Ep)* | AUPRC | Acc | Test Loss | $`\text{ECE}_{15}`$ | Ep-100 (`AUROC / Loss`) | $`\Delta_{\text{int}}`$ | `CF` $`\lVert\tilde{\mathbf{z}}\rVert`$ | `CM_Acc` / `CM_AUC` |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| **BioSNAP rand** | `B1: No Null` | `1.046M` | `0.00` | `0.9196` *(87)* | 0.9205 | 0.8553 | 0.6939 | 0.1352 | `0.9192 / 0.6960` | +0.2442 | 0.859 | `59.3% / 0.612` |
| **BioSNAP rand** | `B2: Core DrugGCNLN` | `0.845M` | `0.50` | `0.9155` *(69)* | 0.9222 | 0.8545 | **0.4104** | **0.0683** | `0.9153 / 0.4120` | +0.2487 | 0.383 | `60.5% / 0.636` |
| **BioSNAP rand** | **`EquiBAN v2` (Full)** | `1.046M` | `0.50` | `0.9184` *(76)* | **0.9268** | **0.8618** | 0.4178 | 0.0808 | `0.9178 / 0.4185` | **+0.2607** | 0.397 | **`63.2% / 0.656`** |
| **BindingDB clust** | `B1: No Null` | `1.046M` | `0.00` | `0.6241` *(1)* | 0.5486 | 0.5441 | 0.7043 | 0.1573 | `0.5029 / 2.3173` | +0.0006 | 0.359 *(ep100: 0.767)* | – |
| **BindingDB clust** | `B2: Core DrugGCNLN` | `0.845M` | `0.50` | `0.6064` *(1)* | 0.5503 | 0.5531 | **0.6727** | **0.0794** | `0.5150 / 1.2940` | +0.0028 | 0.237 *(ep100: 0.291)* | – |
| **BindingDB clust** | **`EquiBAN v2` (Full)** | `1.046M` | `0.50` | **0.6316** *(1)* | **0.5680** | **0.5660** | 0.6833 | 0.1286 | `0.5113 / 1.3839` | +0.0028 | 0.257 *(ep100: 0.303)* | – |

### Ba kết luận nhân quả từ Bảng 2 (Hình Panel C)

1. **`Non-Cognate Null Grounding` tạo cải thiện nhân quả toàn diện trên `BioSNAP random`**: chỉ riêng việc bật $`\lambda_{\text{null}} = 0.0 \to 0.50`$ (`B1` → `Full`) đã:
   - Cắt giảm **`-40%` Test Loss** (`0.6939 -> 0.4178`) và **`-40%`** $`\text{ECE}_{15}`$ (`0.1352 -> 0.0808`), đồng thời kéo chuẩn phản thực `CF` $`\lVert\tilde{\mathbf{z}}\rVert`$ từ `0.859` về `0.397`.
   - Tăng đồng thời **AUPRC** (`0.9205 -> 0.9268`), **Acc** (`0.8553 -> 0.8618`), $`\Delta_{\text{int}}`$ (`+0.2442 -> +0.2607`), **`CM_Acc`** (`59.3% -> 63.2%`), và **`CM_AUC`** (`0.612 -> 0.656`).
2. **`EquiDrugGNNv2` đóng góp dương thật sự**: giữ nguyên $`\lambda_{\text{null}} = 0.50`$, `EquiBAN v2` vượt `B2 (DrugGCNLN)` về `AUROC` (`0.9184 vs 0.9155`), `AUPRC` (`0.9268 vs 0.9222`), `Acc` (`0.8618 vs 0.8545`), $`\Delta_{\text{int}}`$ (`+0.2607 vs +0.2487`), `CM_Acc` (`63.2% vs 60.5%`), và `CM_AUC` (`0.656 vs 0.636`).
3. **Loại trừ hoàn toàn giả thuyết sụp đổ `BindingDB cluster` do `EquiDrugGNNv2`**: trên `BindingDB cluster`, bật $`\lambda_{\text{null}} = 0.50`$ cắt gần một nửa `Ep-100 Loss` (`2.3173 -> 1.3839`, tức `-40.3%`), nhưng **cả `B2 (DrugGCNLN)`, `B1 (No Null)` lẫn `Full` đều sụp về vùng ngẫu nhiên `0.503–0.515`** (`0.5029`, `0.5113`, `0.5150`). Nguyên nhân gốc nằm ở tầng tương tác `GrandCanonicalBAN` / biểu diễn protein, không nằm ở bộ mã hóa đồ thị thuốc!

---

## 3. Phân Tích Cơ Chế Hai Mặt — Chìa Khóa Cho Vòng 3

### 3.1. Thành công lớn cần giữ nguyên vẹn sang Vòng 3
Bộ ba **`UnitBallClassifier` (không bias, bảo toàn điểm** $`\mathbf{0}`$, **`LABEL_SMOOTH = 0.0`) + `Non-Cognate Null Grounding`** ($`\lambda_{\text{null}} = 0.50`$, **phạt phương sai ANOVA) + `EquiDrugGNNv2` (chú ý bất đối xứng + dropout**) đã đạt đúng hai mục tiêu khó nhất mà Vòng 1 thất bại:
- Hóa giải **Nghịch lý `BindingDB random`** (AUROC `0.9646 / Ep100 0.9659`, AUPRC `0.9582 / 0.9601`, `Intra-Prot AUROC = 0.8905`, `Drug-Shuf -0.127`, $`\Delta_{\text{int}}`$ tăng `+69%`).
- **Triệt tiêu overfit muộn** trên miền `random`: $`\text{CollapseGap} = -0.0013`$ (`BindingDB rand`) và +0.0006 (`BioSNAP rand`), không cần dừng sớm.

### 3.2. Hai điểm yếu cốt lõi giải thích các hạn chế của Vòng 2

| Chỉ số cơ chế (tại Best Ep) | `BindingDB rand` (R2 vs R1) | `BioSNAP rand` (R2 vs R1) | `BioSNAP clust` (R2 vs R1) | `BindingDB clust` (R2) |
|---|---|---|---|---|
| Tỷ lệ túi gắn $`L_{\text{eff}} / L`$ | **`70.6%`** *(R1: 42.9%)* | **`84.0%`** *(R1: 49.4%)* | **`90.2%`** *(R1: 42.3%)* | **`91.3%`** *(ep100: 74.6%)* |
| Độ chiếm dụng $`\gamma_{\text{pos}} \text{ vs } \gamma_{\text{neg}}`$ | **`0.088 vs 0.085`** *(R1: 0.439 vs 0.415)* | **`0.135 vs 0.129`** *(R1: 0.418 vs 0.358)* | `0.169 vs 0.155` *(R1: 0.404 vs 0.330)* | `0.308 vs 0.305` *(ep100: 0.071 vs 0.070)* |
| Tương quan kích thước $`\rho(\lVert f \rVert, N\cdot L)`$ | `+0.019` *(R1: -0.022)* | **`+0.385`** *(R1: +0.055)* | **`+0.463`** *(R1: +0.030)* | `+0.231` |

1. **Điểm yếu 1 — `Sequence-Centering` xóa tín hiệu cấu trúc protein và làm phẳng hoàn toàn attention**:
   - Việc trừ trung bình toàn chuỗi $`\check{\mathbf{v}}_j = \mathbf{v}_j - \bar{\mathbf{v}}`$ trong `GrandCanonicalBANv2` đẩy $`L_{\text{eff}}/L`$ vọt lên **`71–91%`** (**gấp đôi Vòng 1 `41–49%`**!), khiến attention trải gần như đều trên toàn chuỗi protein thay vì hội tụ vào túi gắn cục bộ.
   - Đồng thời, trên `BioSNAP` (nơi phân loại giữa các họ thụ thể/kinase đòi hỏi thông tin bối cảnh toàn chuỗi ESM-2 chứ không chỉ độ lệch cục bộ từng residue), `Sequence-Centering` xóa mất thành phần siêu họ protein có ích, kéo tụt AUROC `-0.010` trên `BioSNAP random` và `-0.039` trên `BioSNAP cluster` (và kéo $`\rho(\lVert f \rVert, N\cdot L)`$ từ `+0.030..+0.055` lên `+0.385..+0.463` vì không còn `LayerNorm` đầu ra trong khi $`L_0 = 400`$ cố định).
   - Khi bị ép vừa căn giữa vừa thu tâm $`\tilde{\mathbf{z}}_{\text{cf}} \to \mathbf{0}`$, bể dung môi tự đẩy $`\mu_h`$ lên cao để hạ toàn bộ độ chiếm dụng về sát nhau: $`\gamma_{\text{pos}} \approx \gamma_{\text{neg}}`$ (`0.088 vs 0.085` trên `BindingDB rand`, `0.135 vs 0.129` trên `BioSNAP rand`), triệt tiêu tín hiệu phân tách năng lượng gắn vốn hoạt động tốt ở Vòng 1 (`0.404 vs 0.330`).
2. **Điểm yếu 2 — Nguyên nhân gốc khiến mọi biến thể `EquiBAN` sụp trên `BindingDB cluster`**:
   - Chẩn đoán hình học không gian ESM-2 trên `BindingDB cluster` cho thấy một nghịch lý phân bố cực đoan: bộ phân loại láng giềng gần nhất **`1-NN ESM` chỉ đạt `AUROC = 0.444`** (tệ hơn ngẫu nhiên do cụm protein train bị phân cực `66.9%` thuần `0/1`), trong khi **`50-NN ESM` đạt `AUROC = 0.629`** — chứng tỏ tín hiệu khái quát trên protein hoàn toàn mới chỉ tồn tại ở cấu trúc mượt bậc thấp toàn cục, còn mọi ranh giới quyết định sắc nét theo từng protein đơn lẻ đều phản tác dụng.
   - Vì cả `EquiBAN v1`, `EquiBAN v2 Full`, `B1 (No Null)` và `B2 (DrugGCNLN)` đều sụp về `0.503–0.515` trong khi `HaTinh v2.0` (`BANMasked`) giữ được `0.665` (ep 10) / `0.603` (ep 100), **Vòng 3 phải phân tích trực tiếp sự khác biệt cơ học giữa `GrandCanonicalBAN` và `BANMasked`** (tương tác song tuyến không căn giữa, chuẩn hóa kênh, phân phối gradient trên `source_train` cực lệch) để **hợp nhất đỉnh `BioSNAP` của R1 + đỉnh `BindingDB random` của R2 + phá vỡ nút thắt `BindingDB cluster` trong một kiến trúc tối giản duy nhất**.
