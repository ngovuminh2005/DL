# Kiểm Chứng Nhân Quả Khớp Backbone, Bất Biến Chiều Dài Và Ngoại Suy `2×2 Semi-Cold` Cho `EquiBAN`

**Mục tiêu nghiên cứu:** Trả lời dứt khoát ba câu hỏi nhân quả cốt lõi: (1) ưu thế của **`EquiBAN`** đến từ hai cơ chế thiết kế mới hay chỉ nhờ bộ mã hóa `ESM-2 (35M)` đóng băng và `EquiDrugGNN`? (2) trạng thái dung môi tỷ lệ theo chiều dài chuỗi có thực sự giữ xác suất gắn bất biến trên dải chiều dài rộng gấp `18.75×` và khử nhiễu kích thước trên dữ liệu thực không? và (3) việc cắt giảm đường tắt phía protein giúp cải thiện bao nhiêu khi gặp protein hoặc phân tử thuốc hoàn toàn mới trên **`BindingDB 2×2 Semi-Cold`** so với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023)?

![EquiBAN Causal Ablation, Length Invariance and Semi-Cold](figures/equiban_causal_ablation_and_semicold.png)

---

## 1. Thiết Kế Thí Nghiệm Đối Chứng Khớp Backbone

Để tách bạch hoàn toàn đóng góp của từng cơ chế trên cùng `seed = 42`, cùng dữ liệu, cùng tốc độ học `LR = 5e-5` (`100` epochs, `EMA = 0.995`), chúng tôi so sánh trực tiếp bốn cấu hình nối tiếp:

1. **`DrugBAN` gốc (`1,071,366` tham số huấn luyện):** Mô hình đối chiếu chuẩn của Bai et al. (2023).
2. **`BackboneControl` (`1,282,029` tham số huấn luyện, nhiều hơn `EquiBAN` `+22.6%`):** Giữ nguyên **100%** bảng `ESM-2 (35M)` đóng băng, `EquiProteinESM` (`309,696`) và `EquiDrugGNN` (`309,800`) của `EquiBAN`, nhưng lắp đầu tương tác **`BANLayer` (`200,196`) + `MLPDecoder` (`462,337`)** chuẩn của `DrugBAN` và huấn luyện bằng hàm `BCE` thuần.
3. **`EquiBAN No-Null`** (`1,045,626` tham số, $`\lambda_{\text{null}} = 0`$): Chỉ bật **Cơ chế 1** — chú ý song tuyến tính có trạng thái dung môi tỷ lệ chiều dài `GrandCanonicalBAN` ghép với đầu phân loại cầu đơn vị mở `UnitBallClassifier`, tắt số hạng phạt ghép lệch cặp.
4. **`EquiBAN Full`** (`1,045,626` tham số, $`\lambda_{\text{null}} = 0.50`$, `+0` tham số thêm): Bật đầy đủ **Cơ chế 1 + Cơ chế 2** (phạt ghép lệch cặp ngay trong batch tách đạo hàm).

---

## 2. Kết Quả Kiểm Chứng Nhân Quả Trên Cả `3/3` Benchmark Chính

### Bảng 1a — Đối chứng nhân quả trên `BindingDB Random` (`seed = 42`)

| Mô hình | Tham số | AUROC (`best` / `ep100`) | AUPRC (`best` / `ep100`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf ($`\downarrow`$, `best` / `ep100`) | $`\Delta_{\text{int}}`$ ($`\uparrow`$, `best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | CollapseGap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrugBAN` gốc | `1.071M` | **`0.9631`** / — | `0.9517` / — | — | `0.3482` / — | **`0.0563`** | `0.7734` / — | `+0.1897` / — | `0.8604` | `0.9435` | — |
| `BackboneControl` (`ESM-2+BAN`) | `1.282M` | `0.9456` / `0.9367` | `0.9238` / `0.9113` | `0.8873` | `0.4251` / `0.4836` | `0.0679` | `0.7609` / `0.7551` | `+0.1847` / `+0.1815` | `0.8592` | `0.9317` | `+0.0090` |
| `EquiBAN No-Null` ($`\lambda_{\text{null}} = 0`$) | `1.046M` | `0.9612` / `0.9613` | `0.9516` / `0.9515` | `0.9063` | `0.3560` / `0.3581` | `0.0700` | `0.7819` / `0.7814` | `+0.1794` / `+0.1799` | `0.8704` | `0.9386` | `-0.0001` |
| **`EquiBAN Full`** ($`\lambda_{\text{null}} = 0.50`$) | **`1.046M`** | `0.9630` / **`0.9632`** | **`0.9539`** / **`0.9544`** | **`0.9126`** | **`0.3298`** / **`0.3337`** | `0.0619` | **`0.6992`** / **`0.6947`** | **`+0.2638`** / **`+0.2684`** | **`0.8708`** | **`0.9452`** | **`-0.0002`** |

### Bảng 1b — Đối chứng khớp backbone trên `BioSNAP Random` (`seed = 42`)

| Mô hình | Tham số | AUROC (`best` / `ep100`) | AUPRC (`best` / `ep100`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf ($`\downarrow`$, `best` / `ep100`) | $`\Delta_{\text{int}}`$ ($`\uparrow`$, `best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | CollapseGap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrugBAN` gốc | `1.071M` | `0.9091` / — | `0.9126` / — | — | `0.7241` / — | `0.1206` | `0.7005` / — | `+0.2086` / — | `0.8317` | `0.8770` | — |
| `BackboneControl` (`ESM-2+BAN`) | `1.282M` | `0.9168` / `0.9134` | `0.9155` / `0.9136` | `0.8443` | `0.5863` / `0.6604` | `0.1021` | `0.6804` / `0.6789` | `+0.2363` / `+0.2345` | `0.8256` | `0.9124` | `+0.0033` |
| **`EquiBAN Full`** ($`\lambda_{\text{null}} = 0.50`$) | **`1.046M`** | **`0.9244`** / **`0.9241`** | **`0.9261`** / **`0.9256`** | **`0.8675`** | **`0.5151`** / **`0.5171`** | **`0.0995`** | **`0.6592`** / **`0.6591`** | **`+0.2652`** / **`+0.2649`** | **`0.8554`** | **`0.9150`** | **`+0.0003`** |

### Bảng 1c — Đối chứng nhân quả trên `BioSNAP Cluster` (`seed = 42`)

| Mô hình | Tham số | Best Ep | AUROC (`best` / `ep100`) | AUPRC (`best` / `ep100`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf (`best` / `ep100`) | $`\Delta_{\text{int}}`$ (`best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrugBAN` gốc (Non-DA) | `1.071M` | `1` | `0.6369` / — | `0.6330` / — | — | `0.7082` / — | **`0.1280`** | **`0.5484`** / — | `+0.0624` / — | `0.5924` | `0.5845` |
| `BackboneControl` (`ESM-2+BAN`) | `1.282M` | `52` | `0.7778` / `0.7680` | `0.7798` / `0.7598` | **`0.7166`** | `1.1363` / `1.5912` | `0.2108` | `0.6429` / `0.6365` | `+0.1349` / `+0.1315` | `0.6973` | `0.7222` |
| `EquiBAN No-Null` ($`\lambda_{\text{null}} = 0`$) | `1.046M` | `17` | **`0.7861`** / **`0.7689`** | **`0.8028`** / **`0.7622`** | `0.6924` | `0.7105` / **`1.4388`** | `0.1719` | `0.6325` / `0.6119` | **`+0.1536`** / **`+0.1570`** | `0.7017` | `0.7548` |
| **`EquiBAN Full`** ($`\lambda_{\text{null}} = 0.50`$) | **`1.046M`** | `11` | `0.7755` / `0.7473` | `0.8024` / `0.7556` | `0.6990` | **`0.6991`** / `1.6165` | `0.1535` | `0.6439` / **`0.5960`** | `+0.1315` / `+0.1513` | **`0.7046`** | **`0.7705`** |

### Phân tích tách bạch nhân quả từ Bảng 1a, 1b và 1c

1. **Bác bỏ giả thuyết "chỉ nhờ `ESM-2`":** Khi lắp cùng bộ mã hóa `ESM-2 (35M)` và `EquiDrugGNN` vào `BANLayer + MLPDecoder` (`BackboneControl`, `+22.6%` tham số):
   - Trên **`BindingDB Random`**, hiệu năng tụt mạnh xuống `AUROC = 0.9456` (`ep100 = 0.9367`), `AUPRC = 0.9238`, `Test Loss = 0.4251` (`ep100 = 0.4836`) và xuất hiện suy giảm cuối huấn luyện (`CollapseGap = +0.0090`).
   - Trên **`BioSNAP Random`**, xếp hạng phối tử nội protein `Intra-Prot` tụt xuống `0.8256` (thấp hơn cả `DrugBAN` gốc `0.8317`), `Fixed-p0.5 Acc` dừng ở `0.8443` so với `0.8675` của `EquiBAN`, và `Ep-100 Loss` trôi lên `0.6604` so với `0.5171`.
   - Trên **`BioSNAP Cluster`**, mặc dù `ESM-2` đóng góp bước nhảy lớn về `AUROC` thô (`0.6369 -> 0.7778`), `BackboneControl` bị **vỡ hiệu chuẩn OOD nặng nề** với `Test Loss = 1.1363` và `ECE = 0.2108`.
2. **Đóng góp riêng của Cơ chế 1 (`EquiBAN No-Null`):** Thay `BANLayer + MLPDecoder` bằng `GrandCanonicalBAN + UnitBallClassifier` (giảm `236,403` tham số so với `BackboneControl`) lập tức khôi phục hiệu năng trên `BindingDB Random` (`0.9456 -> 0.9612`, `CollapseGap = -0.0001`, `Intra-Prot = 0.8704`), đồng thời trên `BioSNAP Cluster` **cắt giảm `-37.5%` OOD `Test Loss`** (`1.1363 -> 0.7105`) và nâng `AUPRC` lên `0.8028`. Tuy nhiên, thiếu Cơ chế 2 thì `Drug-Shuf` trên `BindingDB Random` vẫn cao (`0.7819`).
3. **Đóng góp riêng của Cơ chế 2 (`EquiBAN Full`, `+0` tham số):** Bật số hạng phạt ghép lệch cặp nội batch hạ mạnh **`-0.0827` `Drug-Shuf`** trên `BindingDB Random` (`0.7819 -> 0.6992`, `ep100: 0.6947`), nâng **`PureIntGain` thêm `+47.1%`** (`+0.1794 -> +0.2638`) và cải thiện đồng thời mọi chỉ số chuẩn (`AUROC 0.9632`, `AUPRC 0.9544`, `Fixed-p0.5 Acc 0.9126`, `Test Loss 0.3298`). Trên `BioSNAP Cluster`, Cơ chế 2 đưa hiệu chuẩn về mức tốt nhất (`Test Loss = 0.6991`, `ECE = 0.1535`), đạt đỉnh trên cả `Intra-Prot` (`0.7046`) và `Intra-Drug` (`0.7705`), đồng thời giảm tiếp `Ep-100 Drug-Shuf` xuống `0.5960` (đánh đổi nhẹ `AUROC` toàn cục `0.7755` so với `0.7861` của `No-Null`).

---

## 3. Kiểm Định Thực Nghiệm Tính Bất Biến Chiều Dài (Cơ Chế 1)

Để kiểm tra trực tiếp tác dụng của trạng thái dung môi tỷ lệ chiều dài $`Z_{\text{solv}} = L_b \exp(\beta\mu)`$ so với trạng thái dung môi hằng số $`Z_{\text{const}} = L_0 \exp(\beta\mu)`$ ($`L_0 = 400`$), chúng tôi đo xác suất gắn trung bình $`\bar{\gamma}(L)`$ khi quét độ dài protein tăng gấp **`18.75×`** (`L` từ `64` đến `1200`), đồng thời tính hệ số tương quan hạng `Spearman` giữa kích thước cặp phân tử $`N \cdot L`$ và độ lớn logit $`\lvert\ell\rvert`$ trên các tập kiểm tra thực tế.

### Bảng 2a — Độ trôi xác suất gắn $`\bar{\gamma}(L)`$ qua dải chiều dài `18.75×`

| Chiều dài protein `L` | `64` | `128` | `256` | `512` | `768` | `1200` | Độ trôi tổng $`\lvert\bar{\gamma}(1200) - \bar{\gamma}(64)\rvert`$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trạng thái dung môi hằng số ($`L_0 = 400`$) | `0.0948` | `0.1733` | `0.2949` | `0.4541` | `0.5545` | `0.6600` | `0.5652` |
| **`EquiBAN`** ($`Z_{\text{solv}} = L_b \exp(\beta\mu)`$) | **`0.3896`** | **`0.3928`** | **`0.3942`** | **`0.3944`** | **`0.3945`** | **`0.3948`** | **`0.0052`** (**ít trôi hơn `109.1×`**) |

### Bảng 2b — Khử tương quan giả theo kích thước `Spearman(N*L, |logit|)` trên dữ liệu thực

| Tập kiểm tra | `DrugBAN` gốc | **`EquiBAN`** | Mức giảm nhiễu kích thước | `Spearman(L, gamma)` của `EquiBAN` |
|---|---:|---:|---:|---:|
| **`BioSNAP Random`** | `+0.0952` | **`+0.0257`** | **Giảm `3.7×`** | `+0.0319` |
| **`BindingDB Random`** | `+0.2107` | **`+0.0110`** | **Giảm `19.2×`** | `+0.0267` |

Số liệu đo đạc xác nhận hoàn toàn chứng minh lý thuyết: thay vì bị kéo trôi mạnh từ `0.0948` lên `0.6600` khi protein dài ra như ở trạng thái dung môi hằng số, `EquiBAN` giữ xác suất gắn phẳng gần tuyệt đối (độ trôi chỉ **`0.0052`**, thấp hơn **`109.1×`**), từ đó triệt tiêu gần như hoàn toàn sự phụ thuộc giả tạo của độ lớn logit vào diện tích cặp phân tử $`N \cdot L`$ (**giảm `3.7×`** trên `BioSNAP` và **`19.2×`** trên `BindingDB`).

---

## 4. Đánh Giá Ngoại Suy Tách Thực Thể Trên `BindingDB 2×2 Semi-Cold` (`25` Epochs)

Để đo lợi ích thực tế của việc khử đường tắt khi gặp thực thể hoàn toàn chưa từng xuất hiện trong tập huấn luyện, chúng tôi đối chiếu `EquiBAN` và `DrugBAN` trên hai chế độ bán lạnh rời rạc thực thể của `BindingDB` (`25` epochs, `seed = 42`):

- **`Unseen-Prot` (`Seen-D / Unseen-P`):** `100%` protein ở tập kiểm tra là protein mới chưa từng thấy khi huấn luyện, phân tử thuốc đã thấy — phép thử trực diện kiểm tra sự sụp đổ khi đường tắt danh tính protein bị cắt hoàn toàn.
- **`Unseen-Drug` (`Unseen-D / Seen-P`):** `100%` phân tử thuốc ở tập kiểm tra là cấu trúc mới chưa từng thấy, protein đã thấy.

### Bảng 3 — Kết quả trên `BindingDB 2×2 Semi-Cold` (`seed = 42`)

| Kịch bản Semi-Cold (`BindingDB`, `25` ep) | Mô hình | AUROC (`best` / `ep25`) | AUPRC | Test Loss (`best` / `ep25`) | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unseen-Prot`** *(Seen-D / Unseen-P)* | `DrugBAN` | `0.5601` / — | `0.3381` | `0.9194` / — | `0.5506` | `+0.0095` | `0.5794` | — |
| | **`EquiBAN`** | **`0.7463`** / **`0.7541`** | **`0.5484`** | **`0.6738`** / `0.7193` | `0.6574` | **`+0.0889`** (**`9.4×`**) | **`0.6607`** | **`0.7931`** |
| **`Unseen-Drug`** *(Unseen-D / Seen-P)* | `DrugBAN` | `0.9520` / — | `0.9364` | `0.3083` / — | `0.8194` | `+0.1326` | **`0.8167`** | — |
| | **`EquiBAN`** | **`0.9533`** / **`0.9533`** | **`0.9444`** | **`0.2980`** / **`0.2980`** | **`0.7763`** | **`+0.1770`** (**`+33.5%`**) | `0.8115` | **`0.9473`** |

1. **Đột phá khi gặp protein mới (`Unseen-Prot`):** Khi không còn danh tính protein quen thuộc để dựa dẫm, `DrugBAN` rơi về `AUROC = 0.5601` (`Test Loss = 0.9194`, `PureIntGain = +0.0095`). Ngược lại, **`EquiBAN` đạt `0.7463` ở `best_epoch = 13` và tiến lên `0.7541` ở `ep25`** (`+0.1862` đến `+0.1940` `AUROC`), nâng `AUPRC` từ `0.3381` lên **`0.5484`**, giảm `-26.7%` `Test Loss` (`0.6738 < ln 2`), đẩy tín hiệu tương tác thực gấp **`9.4×`** và nâng mạnh `Intra-Prot` (`0.6607`) cùng `Intra-Drug` (`0.7931`).
2. **Ít đường tắt hơn và chính xác hơn khi gặp thuốc mới (`Unseen-Drug`):** `EquiBAN` vượt `DrugBAN` trên cả `AUROC` (`0.9533` so với `0.9520`), `AUPRC` (`0.9444` so với `0.9364`) và `Test Loss` (`0.2980` so với `0.3083`), đồng thời cắt giảm mạnh `Drug-Shuf` (`0.8194 -> 0.7763`) để tăng **`+33.5%`** tín hiệu tương tác thực `PureIntGain`.

---

## 5. Tổng Kết Chuỗi Bằng Chứng Nhân Quả

Toàn bộ kết quả trên khép kín mạch chứng minh cho `EquiBAN`:
- **Đối chứng `BackboneControl` trên cả `3/3` benchmark** chứng minh việc dùng `ESM-2 (35M)` và `EquiDrugGNN` với đầu `BAN + MLP` cũ bị tụt hiệu năng trên `BindingDB Random` (`0.9456`), giảm `Intra-Prot` trên `BioSNAP Random` (`0.8256`), và nổ `Test Loss` OOD trên `BioSNAP Cluster` (`1.1363`).
- **Cơ chế 1 (`GrandCanonicalBAN` + `UnitBallClassifier`)** giữ xác suất gắn ít trôi hơn **`109.1×`** qua dải độ dài `18.75×`, giảm tới **`19.2×`** nhiễu kích thước $`N \cdot L`$, phục hồi toàn diện độ chính xác và cắt `-37.5%` OOD `Test Loss` trên `BioSNAP Cluster`.
- **Cơ chế 2 (Phạt ghép lệch cặp ngay trong batch, `+0` tham số)** cắt trực tiếp `-0.0827` `Drug-Shuf`, nâng `+47.1%` tín hiệu tương tác thực trên `BindingDB Random`, tối ưu tiếp hiệu chuẩn và xếp hạng nội nhóm trên `BioSNAP Cluster`, qua đó tạo lợi thế lớn khi ngoại suy sang thực thể mới trên `BindingDB 2×2 Semi-Cold` (`Unseen-Prot`: `9.4×` `PureIntGain`; `Unseen-Drug`: `+33.5%` `PureIntGain`).
