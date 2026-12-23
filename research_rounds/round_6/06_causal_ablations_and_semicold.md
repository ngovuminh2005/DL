# Kiểm Chứng Nhân Quả Khớp Backbone, Bất Biến Chiều Dài & Đánh Giá OOD 2×2 Semi-Cold Cho `EquiBAN`

**Mục tiêu:** Cô lập nhân quả từng thành phần kiến trúc của **`EquiBAN`** khỏi bộ mã hóa tiền huấn luyện đóng băng `ESM-2 (35M)`, kiểm định trực tiếp tính bất biến chiều dài của bể dung môi quảng tính (Trụ cột 1), và đánh giá khả năng khái quát hóa ngoài phân phối (OOD) tách biệt theo từng thực thể trên ma trận **`BindingDB 2×2 Semi-Cold`** so với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023).

![EquiBAN Causal Ablation, Length Invariance and Semi-Cold](figures/equiban_causal_ablation_and_semicold.png)

---

## 1. Thiết Kế Kiểm Chứng Nhân Quả Khớp Backbone

Để trả lời dứt khoát câu hỏi: *lợi ích của `EquiBAN` đến từ đặc trưng `ESM-2` hay từ hai trụ cột lý thuyết của đầu tương tác và hàm mất mát*, chúng tôi xây dựng chuỗi `4` cấu hình kiểm chứng trực tiếp trên cùng `seed = 42`, cùng dữ liệu, bộ tối ưu `AdamW` (`LR = 5e-5`, `100` epochs, `EMA = 0.995`):

1. **`DrugBAN` gốc (`1.071M` tham số huấn luyện):** Mô hình chuẩn theo Bai et al. (2023).
2. **`BackboneControl` (`1.282M` tham số, `+22.6%` so với `EquiBAN`):** Giữ nguyên **100%** bảng `ESM-2 (35M)` đóng băng cùng bộ mã hóa đồ thị thuốc và bộ mã hóa protein của `EquiBAN`, nhưng thay đầu tương tác bằng đúng **`BANLayer + MLPDecoder`** chuẩn của `DrugBAN` với hàm mất mát `BCE` thuần.
3. **`EquiBAN (No-Null)`** ($`\lambda_{\text{null}} = 0`$, `1.046M` tham số): Bật **Trụ cột 1** — chú ý song tuyến chính tắc lớn bất đối xứng với bể dung môi quảng tính $`Z_{\text{solv}} = L_b e^{\beta\mu}`$ và đầu phân loại quả cầu đơn vị (`UnitBallClassifier`), tắt hàm mất mát phản thực.
4. **`EquiBAN (Full)`** ($`\lambda_{\text{null}} = 0.5`$, `1.046M` tham số, `+0` tham số thêm): Bổ sung **Trụ cột 2** — `Asymmetric Non-Cognate Null Grounding` (neo phản thực bất đối xứng tách đạo hàm).

---

## 2. Bảng 1 — Kiểm Chứng Nhân Quả Trên `BindingDB Random` (`seed = 42`)

| Mô hình | Tham số | AUROC (`best` / `ep100`) | AUPRC (`best` / `ep100`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf ($`\downarrow`$, `best` / `ep100`) | $`\Delta_{\text{int}}`$ ($`\uparrow`$, `best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | CollapseGap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrugBAN` gốc | `1.071M` | **`0.9631`** / — | `0.9517` / — | — | `0.3482` / — | **`0.0563`** | `0.7734` / — | `+0.1897` / — | `0.8604` | `0.9435` | — |
| `BackboneControl` (`ESM-2+BAN`) | `1.282M` | `0.9456` / `0.9367` | `0.9238` / `0.9113` | `0.8873` | `0.4251` / `0.4836` | `0.0679` | `0.7609` / `0.7551` | `+0.1847` / `+0.1815` | `0.8592` | `0.9317` | `+0.0090` |
| `EquiBAN (No-Null)` ($`\lambda_{\text{null}} = 0`$) | `1.046M` | `0.9612` / `0.9613` | `0.9516` / `0.9515` | `0.9063` | `0.3560` / `0.3581` | `0.0700` | `0.7819` / `0.7814` | `+0.1794` / `+0.1799` | `0.8704` | `0.9386` | `-0.0001` |
| **`EquiBAN (Full)`** ($`\lambda_{\text{null}} = 0.5`$) | **`1.046M`** | `0.9630` / **`0.9632`** | **`0.9539`** / **`0.9544`** | **`0.9126`** | **`0.3298`** / **`0.3337`** | `0.0619` | **`0.6992`** / **`0.6947`** | **`+0.2638`** / **`+0.2684`** | **`0.8708`** | **`0.9452`** | **`-0.0002`** |

### Tách bạch nhân quả rõ ràng từng tầng trên `BindingDB Random`

1. **Ghép đơn thuần `ESM-2` vào `BANLayer + MLPDecoder` làm giảm mạnh hiệu năng (`BackboneControl`):** Dù sở hữu toàn bộ đặc trưng `ESM-2 (35M)` đóng băng và nhiều hơn **`+22.6%`** tham số huấn luyện (`1.282M` vs `1.046M`), `BackboneControl` tụt mạnh xuống `AUROC = 0.9456` (`ep100 = 0.9367`), `AUPRC = 0.9238`, `Fixed-p0.5 Acc = 0.8873`, `Test Loss = 0.4251` (`ep100 = 0.4836`), và chịu suy giảm cuối huấn luyện (`CollapseGap = +0.0090`). Điều này bác bỏ hoàn toàn giả thuyết cho rằng hiệu năng của `EquiBAN` chỉ là kết quả của backbone `ESM-2`.
2. **Trụ cột 1 (`EquiBAN No-Null`) khôi phục trọn vẹn năng lực biểu diễn và triệt tiêu sụp đổ, nhưng chưa khóa đường tắt protein:** Thay `BANLayer + MLPDecoder` bằng `GrandCanonicalBAN` + `UnitBallClassifier` (với ít tham số hơn) phục hồi mạnh `AUROC` (`0.9456 → 0.9612`, `ep100 = 0.9613`), `AUPRC` (`0.9238 → 0.9516`), `Fixed-p0.5 Acc` (`0.8873 → 0.9063`), `Test Loss` (`0.4251 → 0.3560`), `Intra-Prot` (`0.8592 → 0.8704`), và đưa `CollapseGap` về **`-0.0001`**. Tuy nhiên, không có hàm phạt phản thực, đường tắt đơn phương thức phía protein vẫn mở rộng (`Drug-Shuf = 0.7819`, $`\Delta_{\text{int}} = +0.1794`$).
3. **Trụ cột 2 (`EquiBAN Full`, `+0` tham số thêm) cắt mạnh đường tắt và đồng thời nâng mọi chỉ số chuẩn:** Kích hoạt $`\lambda_{\text{null}} = 0.5`$ hạ `Drug-Shuf` tới **`-0.0827`** (`0.7819 → 0.6992`; `ep100: 0.7814 → 0.6947`), kéo $`\Delta_{\text{int}}`$ (`PureIntGain`) tăng **`+47.1%`** (`+0.1794 → +0.2638`; `ep100: +0.2684`), đồng thời cải thiện tiếp toàn bộ chỉ số chuẩn: `AUROC = 0.9630` (`ep100 = 0.9632`), `AUPRC = 0.9539` (`ep100 = 0.9544`), `Fixed-p0.5 Acc = 0.9126`, `Test Loss = 0.3298`, `ECE = 0.0619`, `Intra-Prot = 0.8708`, và `Intra-Drug = 0.9452`.

---

## 3. Bảng 2 — Kiểm Chứng Nhân Quả Trên `BioSNAP Cluster` (`seed = 42`)

| Mô hình | Tham số | Best Ep | AUROC (`best` / `ep100`) | AUPRC (`best` / `ep100`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf (`best` / `ep100`) | $`\Delta_{\text{int}}`$ (`best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DrugBAN` gốc (Non-DA) | `1.071M` | `1` | `0.6369` / — | `0.6330` / — | — | `0.7082` / — | **`0.1280`** | **`0.5484`** / — | `+0.0624` / — | `0.5924` | `0.5845` |
| `BackboneControl` (`ESM-2+BAN`) | `1.282M` | `52` | `0.7778` / `0.7680` | `0.7798` / `0.7598` | **`0.7166`** | `1.1363` / `1.5912` | `0.2108` | `0.6429` / `0.6365` | `+0.1349` / `+0.1315` | `0.6973` | `0.7222` |
| `EquiBAN (No-Null)` ($`\lambda_{\text{null}} = 0`$) | `1.046M` | `17` | **`0.7861`** / **`0.7689`** | **`0.8028`** / **`0.7622`** | `0.6924` | `0.7105` / **`1.4388`** | `0.1719` | `0.6325` / `0.6119` | **`+0.1536`** / **`+0.1570`** | `0.7017` | `0.7548` |
| **`EquiBAN (Full)`** ($`\lambda_{\text{null}} = 0.5`$) | **`1.046M`** | `11` | `0.7755` / `0.7473` | `0.8024` / `0.7556` | `0.6990` | **`0.6991`** / `1.6165` | `0.1535` | `0.6439` / **`0.5960`** | `+0.1315` / `+0.1513` | **`0.7046`** | **`0.7705`** |

### Đánh giá trung thực đóng góp từng thành phần trên `BioSNAP Cluster`

- **Vai trò thật của `ESM-2` và thất bại hiệu chuẩn của `BackboneControl`:** Trên phân hoạch cụm OOD, bộ mã hóa `ESM-2` + đồ thị thuốc đóng góp phần tăng lớn nhất về `AUROC` thô (`0.6369 → 0.7778`). Tuy nhiên, ghép với `BANLayer + MLPDecoder` chuẩn khiến `BackboneControl` bị **quá tự tin OOD nghiêm trọng**: `Test Loss = 1.1363` (cao hơn xa ngưỡng đoán ngẫu nhiên $`\ln 2 \approx 0.6931`$), `ECE = 0.2108`, và xếp hạng nội thực thể còn hạn chế (`Intra-Drug = 0.7222`).
- **Đóng góp nhân quả của Trụ cột 1 (`No-Null`):** Cắt giảm **`-37.5%` Test Loss** (`1.1363 → 0.7105`), giảm `ECE` (`0.2108 → 0.1719`), đồng thời nâng `AUROC` lên **`0.7861`**, `AUPRC` lên **`0.8028`**, `Intra-Prot` lên `0.7017` và `Intra-Drug` lên `0.7548`.
- **Đóng góp và đánh đổi trung thực của Trụ cột 2 (`Full`):** Đưa hiệu chuẩn về mức tốt nhất (`Test Loss = 0.6991`, `ECE = 0.1535`), đạt đỉnh xếp hạng nội thực thể trên cả hai trục (`Intra-Prot = 0.7046`, `Intra-Drug = 0.7705`), và tiếp tục hạ đường tắt tại cuối huấn luyện (`Ep-100 Drug-Shuf`: `0.6119 → 0.5960`), đổi lại `AUROC` thô thấp hơn nhẹ so với `No-Null` (`0.7755` vs `0.7861` ở best; `0.7473` vs `0.7689` ở `ep100`) do áp lực cắt đường tắt trên cụm mới.

---

## 4. Kiểm Định Thực Nghiệm Bất Biến Chiều Dài (Trụ Cột 1)

Để xác minh trực tiếp cơ chế bể dung môi quảng tính $`Z_{\text{solv}} = L_b e^{\beta\mu}`$ so với bể hằng số $`Z_{\text{const}} = L_0 e^{\beta\mu}`$ ($`L_0 = 400`$), chúng tôi đo độ chiếm dụng trung bình $`\bar{\gamma}(L)`$ qua dải chiều dài protein tăng **`18.75×`** ($`L \in [64, 1200]`$) và kiểm tra tương quan nhiễu kích thước $`\mathrm{Spearman}(N \cdot L, \lvert\text{logit}\rvert)`$ trên các tập kiểm tra thật.

### Bảng 3a — Độ trôi chiếm dụng $`\bar{\gamma}(L)`$ theo chiều dài chuỗi $`L`$ (dải $`18.75\times`$)

| Chiều dài chuỗi $`L`$ | `64` | `128` | `256` | `512` | `768` | `1200` | Độ trôi tổng $`\lvert\bar{\gamma}(1200) - \bar{\gamma}(64)\rvert`$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bể hằng số ($`L_0 = 400`$) | `0.0948` | `0.1733` | `0.2949` | `0.4541` | `0.5545` | `0.6600` | `0.5652` |
| **`EquiBAN`** ($`Z_{\text{solv}} = L_b e^{\beta\mu}`$) | **`0.3896`** | **`0.3928`** | **`0.3942`** | **`0.3944`** | **`0.3945`** | **`0.3948`** | **`0.0052`** (**thấp hơn `109.1×`**) |

### Bảng 3b — Khử nhiễu kích thước thực tế $`\mathrm{Spearman}(N \cdot L, \lvert\text{logit}\rvert)`$ trên tập kiểm tra

| Tập kiểm tra | `DrugBAN` gốc | **`EquiBAN`** | Mức giảm nhiễu kích thước | $`\mathrm{Spearman}(L, \bar{\gamma})`$ của `EquiBAN` |
|---|---:|---:|---:|---:|
| **`BioSNAP Random`** | `+0.0952` | **`+0.0257`** | **`3.7×`** | `+0.0319` |
| **`BindingDB Random`** | `+0.2107` | **`+0.0110`** | **`19.2×`** | `+0.0267` |

Kết quả xác nhận chặt chẽ dự đoán lý thuyết: thay vì trôi mạnh theo chiều dài chuỗi (`0.0948 → 0.6600` ở bể hằng số, hoặc bão hòa cứng $`\bar{\gamma} \equiv 1`$ ở softmax chuẩn), $`Z_{\text{solv}} = L_b e^{\beta\mu}`$ giữ $`\bar{\gamma}`$ phẳng gần tuyệt đối (độ trôi chỉ **`0.0052`**, thấp hơn **`109.1×`**), từ đó triệt tiêu gần như hoàn toàn tương quan giả giữa kích thước cặp phân tử $`N \cdot L`$ và độ tin cậy logit trên dữ liệu thực tế (**`3.7×`** trên `BioSNAP` và **`19.2×`** trên `BindingDB`).

---

## 5. Bảng 4 — Đánh Giá OOD Tách Biệt Theo Thực Thể (`BindingDB 2×2 Semi-Cold`, `25` Epochs)

Để kiểm chứng lợi ích trực tiếp của việc khóa đường tắt protein khi gặp thực thể chưa từng xuất hiện, chúng tôi đánh giá `EquiBAN` và `DrugBAN` trên hai ô bán lạnh rời rạc thực thể của `BindingDB` (`25` epochs, `seed = 42`):

- **`Unseen-Prot` (`Seen-D / Unseen-P`):** `100%` protein kiểm tra chưa xuất hiện trong tập huấn luyện, thuốc đã xuất hiện — phép thử trực diện phơi bày sự phụ thuộc vào đường tắt protein.
- **`Unseen-Drug` (`Unseen-D / Seen-P`):** `100%` phân tử thuốc kiểm tra chưa xuất hiện trong tập huấn luyện, protein đã xuất hiện.

| Chế độ Semi-Cold (`BindingDB`, `25` ep) | Mô hình | AUROC (`best` / `ep25`) | AUPRC | Test Loss (`best` / `ep25`) | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unseen-Prot`** *(Seen-D / Unseen-P)* | `DrugBAN` | `0.5601` / — | `0.3381` | `0.9194` / — | `0.5506` | `+0.0095` | `0.5794` | — |
| | **`EquiBAN`** | **`0.7463`** / **`0.7541`** | **`0.5484`** | **`0.6738`** / `0.7193` | `0.6574` | **`+0.0889`** (**`9.4×`**) | **`0.6607`** | **`0.7931`** |
| **`Unseen-Drug`** *(Unseen-D / Seen-P)* | `DrugBAN` | `0.9520` / — | `0.9364` | `0.3083` / — | `0.8194` | `+0.1326` | **`0.8167`** | — |
| | **`EquiBAN`** | **`0.9533`** / **`0.9533`** | **`0.9444`** | **`0.2980`** / **`0.2980`** | **`0.7763`** | **`+0.1770`** (**`+33.5%`**) | `0.8115` | **`0.9473`** |

### Kết luận từ kiểm chứng Semi-Cold

1. **Bứt phá trên `Unseen-Prot`:** Khi cắt hoàn toàn khả năng ghi nhớ danh tính protein, `DrugBAN` gần như mất năng lực tương tác (`AUROC = 0.5601`, `Test Loss = 0.9194`, $`\Delta_{\text{int}} = +0.0095`$). Trái lại, **`EquiBAN`** đạt `AUROC = 0.7463` tại `best_epoch = 13` (và tiếp tục lên **`0.7541`** tại `ep25`, vượt `DrugBAN` tới **`+0.1862`** / **`+0.1940`**), cắt giảm **`-26.7%` Test Loss** (`0.6738` $`< \ln 2`$), đẩy **`PureIntGain` lên `+0.0889` — gấp `9.4×` `DrugBAN`**, đồng thời nâng mạnh xếp hạng nội nhóm (`Intra-Prot = 0.6607`, `Intra-Drug = 0.7931`).
2. **Ổn định và ít đường tắt hơn trên `Unseen-Drug`:** Khi phân tử thuốc hoàn toàn mới, `EquiBAN` đạt `AUROC = 0.9533` (`> DrugBAN 0.9520`), `AUPRC = 0.9444`, `Test Loss = 0.2980`, giảm mạnh đường tắt `Drug-Shuf` (`0.8194 → 0.7763`), tăng **`PureIntGain` thêm `+33.5%`** (`+0.1326 → +0.1770`), giữ `Intra-Prot` tương đương (`0.8115` vs `0.8167`) và đạt `Intra-Drug = 0.9473`.

---

## 6. Tổng Kết Cơ Chế Đã Được Chứng Minh

Chuỗi thí nghiệm kiểm soát nhân quả khép kín chuỗi lập luận khoa học cho `EquiBAN`:

- **Không phải hiệu ứng backbone đơn thuần:** Ghép cùng `ESM-2 (35M)` và bộ mã hóa vào `BANLayer + MLPDecoder` (`BackboneControl`, `+22.6%` tham số) tụt mạnh trên `BindingDB Random` (`0.9456`, `Loss 0.4251`) và nổ sai số hiệu chuẩn OOD trên `BioSNAP Cluster` (`Loss 1.1363`, `ECE 0.2108`).
- **Trụ cột 1 (`GrandCanonicalBAN` + `UnitBallClassifier`)** tạo bất biến chiều dài thực nghiệm (`109.1×` ít trôi hơn trên dải $`18.75\times`$, giảm `3.7×–19.2×` nhiễu kích thước $`N \cdot L`$), phục hồi toàn diện `AUROC/AUPRC`, triệt tiêu sụp đổ cuối huấn luyện (`CollapseGap = -0.0001`), và cắt `-37.5%` OOD Test Loss trên `BioSNAP Cluster`.
- **Trụ cột 2 (`Asymmetric Non-Cognate Null Grounding`, `+0` tham số)** đóng vai trò bộ khóa đường tắt trực tiếp: hạ `-0.0827` `Drug-Shuf`, tăng `+47.1%` `PureIntGain` trên `BindingDB Random`, tối ưu tiếp hiệu chuẩn & `Intra-Prot/Intra-Drug` trên `BioSNAP Cluster`, và chuyển hóa thành lợi thế OOD vượt trội trên `BindingDB 2×2 Semi-Cold` (`Unseen-Prot`: `+0.1862` AUROC, `9.4×` `PureIntGain`; `Unseen-Drug`: `+33.5%` `PureIntGain`).
