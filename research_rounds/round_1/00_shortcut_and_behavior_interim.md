# Báo Cáo Kiểm Định Shortcut & Hành Vi Model Trên Server (Tạm Thời — Vòng 1)

**Thời điểm**: 2026-12-22 12:47 UTC  
**Phạm vi**: Xác thực thực nghiệm giả thuyết shortcut từ `feedback.png` trên dữ liệu gốc, kiểm định trực tiếp **7 checkpoint gốc (`DrugBAN` & `HaTinh v2.0`)** từ Drive, và tổng hợp hành vi các model đang/đã chạy trên server H100 (`EquiBAN A3` & `feedback_probe.py`).

![Kiểm định Shortcut & Hiệu chuẩn trên 7 Checkpoint Gốc](figures/drugban_ht_shortcut_audit.png)

![Phân tích Shortcut Dữ liệu & Đường cong Huấn luyện EquiBAN](figures/interim_biosnap_behavior.png)

---

## 1. Tóm tắt vấn đề cốt lõi (`feedback.png`): Shortcut biên đơn phương thức rất nặng

Kiểm định thuần thống kê (**0 ML**, chỉ tính tỷ lệ dương đã làm mượt trên `train.csv` và chấm trên `test.csv`) xác nhận hoàn toàn `feedback.png`:

| Bộ dữ liệu & Split | Protein-Only AUROC *(bỏ qua Drug!)* | Protein-Only AUPRC | Drug-Only AUROC | Additive D+P AUROC *(0 tương tác)* | Protein thuần `0/1` trong Train | Drug thuần `0/1` trong Train |
|---|---:|---:|---:|---:|---:|---:|
| **BindingDB random** | **0.9031** | **0.8705** | 0.3675 | 0.8515 | **64.8%** | 36.0% |
| **BioSNAP random** | **0.8099** | **0.8377** | 0.6525 | **0.8234** | 17.5% | 27.9% |
| **Human random** | **0.9078** | **0.8795** | **0.9307** | **0.9878** | **88.1%** | **99.5%** |
| **BindingDB cluster** (`src → tgt`) | 0.5000 | 0.4643 | 0.5000 | 0.5000 | **66.9%** *(824/1231)* | **65.3%** *(4885/7476)* |
| **BioSNAP cluster** (`src → tgt`) | 0.5000 | 0.5017 | 0.5000 | 0.5000 | 30.6% *(392/1279)* | 35.3% *(897/2541)* |

**Hệ quả nhân quả trực tiếp**:
- **Vì sao `random` nhìn như đã giải xong (`0.96` BindingDB / `0.99` Human)**: Trên BindingDB random, **64.8%** protein train thuần 100% nhãn `0` hoặc `1` — chỉ cần nhận diện protein (bỏ hoàn toàn phân tử thuốc) đã đạt **AUROC 0.9031**. Trên Human, cộng gộp đơn biên không tương tác đã đạt **0.9878**.
- **Vì sao `BindingDB cluster` sụp đổ sớm (ep 1 ở DrugBAN, ep 10 ở HT v2.0)**: `source_train` của BindingDB cluster có tới **66.9%** protein và **65.3%** drug thuần `0/1` (lệch gấp đôi BioSNAP cluster). Dưới chuẩn BCE i.i.d., SGD lao vào shortcut cộng tính $f(d,p) \approx g_P(p) + g_D(d)$ thay vì học vật lý tương tác $h_{\text{int}}(d,p)$; ESM-2 (`HT v2.0`) giúp ghi nhớ họ protein dễ hơn nữa nên đạt đỉnh sớm tại ep 10 (`0.6664`) rồi tụt dốc.

---

## 2. Bằng chứng trực tiếp trên 7 checkpoint gốc (`DrugBAN` & `HaTinh v2.0`) so với `EquiBAN A3`

Dùng phép kiểm định hoán vị thuốc (**Drug-Shuffled**: ghép protein thật với thuốc ngẫu nhiên — giữ nguyên shortcut protein, phá hủy hoàn toàn tương tác cặp) và hoán vị protein (**Prot-Shuffled**):

| Model & Benchmark | Overall AUROC | Drug-Shuffled AUROC | Prot-Shuffled AUROC | Pure Int. Gain *(Δ)* | Intra-Prot AUROC | Counter-Marg Acc | Test NLL | ECE₁₅ | RMS Logit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DrugBAN** `BioSNAP random` | 0.9091 | **0.7005** | 0.5543 | +0.2086 | 0.8317 | **52.86%** *(n=927)* | **0.7241** | 0.1206 | **8.16** |
| **HT v2.0** `BioSNAP random` | **0.9287** | 0.6847 | 0.5360 | +0.2440 | 0.8511 | 63.86% *(n=927)* | 0.6113 | 0.1063 | 8.14 |
| **EquiBAN A3** `BioSNAP random` *(ep 29)* | 0.9281 | – | – | – | 0.8390 | 60.73% *(n=927)* | **0.3977** | *0.0820 (val)* | **3.42** |
| **DrugBAN** `BindingDB random` | **0.9631** | **0.7734** | 0.5220 | +0.1897 | 0.8604 | 66.82% *(n=1067)* | 0.3482 | 0.0563 | **9.07** |
| **HT v2.0** `BindingDB random` | **0.9631** | **0.7780** | 0.5093 | +0.1850 | 0.8853 | 66.73% *(n=1067)* | 0.3435 | 0.0573 | 8.22 |
| **DrugBAN** `BioSNAP cluster` | 0.6369 | 0.5484 | 0.5745 | +0.0624 | 0.5924 | – *(n=0)* | 0.7082 | 0.1280 | 1.02 |
| **HT v2.0** `BioSNAP cluster` | **0.7891** | 0.6137 | 0.5281 | **+0.1754** | **0.7276** | – *(n=0)* | **1.1443** | **0.2161** | 6.10 |
| **HT v2.0** `BindingDB cluster` | 0.6652 | **0.6294** | 0.5219 | **+0.0358** | **0.5384** | – *(n=0)* | 0.7996 | 0.1744 | 2.09 |

### 3 phát hiện chấn động từ 7 checkpoint gốc
1. **`DrugBAN` `BioSNAP random` gần như tung đồng xu khi thuốc đi ngược nhãn protein**: Ngay cả khi **bị tráo thuốc ngẫu nhiên**, DrugBAN vẫn đạt `0.7005` AUROC (`Spearman(logit, prot) = 0.7028`); trên **927 cặp ngược nhãn biên protein** (*Counter-Marginal*), độ chính xác sụp xuống chỉ còn **52.86%**! Kèm theo bùng nổ logit (`RMS_logit = 8.16`, `NLL = 0.7241`).
2. **`DrugBAN` `BindingDB random` lệ thuộc cực mạnh vào nhãn protein**: Khi tráo thuốc, AUROC vẫn đạt **0.7734** (`Prot-Shuffled = 0.5220`, `Spearman(logit, prot) = 0.7807`, `RMS_logit = 9.07`). Tương tự ở `HT v2.0`: `Drug-Shuffled = 0.7780`, `Intra-Prot` tụt gần 0.08–0.10 so với `Overall`.
3. **`HT v2.0` `BindingDB cluster` — ESM-2 chủ yếu tổng quát hóa shortcut họ protein**: Đạt `Overall = 0.6652`, nhưng khi **phá hoàn toàn thuốc (`Drug-Shuffled`)** vẫn giữ nguyên **`0.6294`**! Phần đóng góp tương tác thuốc–protein thực sự (`Pure Int. Gain`) chỉ là **`+0.0358`**, và **`Intra-Prot AUROC = 0.5384`** (gần như đoán mò trong cùng một protein chưa từng thấy). Đồng thời, trên `BioSNAP cluster`, `HT v2.0` bị quá tự tin nặng (`NLL = 1.1443`, `ECE₁₅ = 0.2161`).

---

## 3. Hành vi các model đã & đang train trên server tới thời điểm hiện tại

### 3.1 `EquiBAN A3` trên `BioSNAP random` (Hoàn tất 100 epoch, `1,047,978` params, `0` BatchNorm)
- **Kết quả chính**: `AUROC 0.9281` | **`AUPRC 0.9293`** | **`Acc 0.8671`** | `F1 0.8663` | **`Test Loss 0.3977`** (Best ep `29`; ep 100: AUROC `0.9217`, Loss `0.4420`).
- **Điểm mạnh đã kiểm chứng**:
  - **Hiệu chuẩn & chặn bùng nổ logit vượt trội**: `Test Loss` giảm **−36.5% so với HT v2.0** (`0.6264 → 0.3977`) và **−46.3% so với DrugBAN** (`0.7399 → 0.3977`); `RMS_logit` ổn định ở mức `3.42–3.55`.
  - **Bất biến kích thước chính xác**: `Spearman(||f||, N·L) = 0.0546`, `Spearman(|logit|, N·L) = 0.0692` (chuẩn tương tác gần như phẳng từ protein ngắn tới dài).
  - **Tự tách tỷ lệ gắn (`bound occupancy`)**: $\gamma_{\text{pos}} = 0.4180 > \gamma_{\text{neg}} = 0.3583$ mà không cần nhãn túi gắn.
- **3 nút thắt lộ rõ**:
  1. **Shortcut protein còn sót dưới BCE i.i.d.**: `Intra-Prot AUROC = 0.8390` (`−0.089` so với Overall `0.9281`), `Counter-Marg Acc = 60.73%`, `Spearman(logit, prot) = 0.6592`.
  2. **$\mu_{\text{solv}}, \tau$ gần như đóng băng ở `LR=5e-5`**: Sau 100 epoch, $\bar{\mu}_{\text{solv}}$ chỉ nhích `0.500 → 0.502` và $\bar{\tau}$ chỉ nhích `8.00 → 8.64`. Hệ quả là attention trải rộng tới **`L_eff ≈ 49.4%` chiều dài protein** (`223.7 / 480` residue), chưa co gọn thành túi gắn đặc hiệu.
  3. **Overfit sớm ở đỉnh epoch 29**: `train_loss` rơi xuống `0.1281` (sát đáy nhãn mượt $0.1169$) trong khi `val_auroc` đạt đỉnh tại ep 29 (`0.9295`) rồi trượt nhẹ xuống `0.9235` — nguyên nhân trực tiếp là `EquiDrugGNN` (`507K` params) và readout `f` hiện có **0 dropout**.

### 3.2 `EquiBAN A3` trên `BindingDB random` (Đang chạy ~epoch 42/100)
- Đỉnh tạm thời tại **ep 36**: **`val_loss = 0.2597`** (hiệu chuẩn vượt xa `0.3435` của HT v2.0), `val_auroc = 0.9597`, `val_auprc = 0.9440`; ep 37–42 đang chững/lùi nhẹ (`val_auroc 0.9585`, `val_loss 0.2620`).
- **Tín hiệu cảnh báo sớm**: Lặp lại đúng kịch bản đỉnh sớm của `BioSNAP random` — hiệu chuẩn xuất sắc nhưng bị trần sớm quanh `~0.960` do chưa tháo khóa dropout GNN + độ thưa túi gắn + khử shortcut biên. Sau khi xong `BindingDB random`, `task-166` sẽ chạy tiếp `BioSNAP cluster` và `BindingDB cluster`.

### 3.3 Thí nghiệm `feedback_probe.py` (Đang chạy song song)
- Đang hoàn tất kiểm định neural **Probe A** (Protein-Only vs Drug-Only trên `DrugBAN` `BindingDB random`) và **Probe B** (ma trận **2×2 Semi-Cold** nguyên bản của `feedback.png`: *Unseen-Protein / Seen-Drug* vs *Unseen-Drug / Seen-Protein* cho cả `DrugBAN` và `HaTinh v2.0`).

---

## 4. Định hướng trực tiếp cho Vòng 2

- **Triệt tiêu shortcut biên đơn phương thức ($g_P(p) + g_D(d)$)**: Chuyển khỏi BCE i.i.d. thuần túy bằng cơ chế học tương phản trong-protein / cân bằng biên (hoặc hiệu chỉnh biên tường minh), trực tiếp đẩy mạnh `Intra-Prot AUROC`, `Counter-Marg Acc`, và chặn sụp đổ trên `BindingDB cluster`.
- **Mở khóa tốc độ học nhiệt động $\mu_{\text{solv}}, \tau$**: Tách nhóm tham số/LR riêng (hoặc tham số hóa dốc hơn) cho $\mu_{\text{solv}}$ và $\tau$ để attention thực sự co gọn về vùng túi gắn ($L_{\text{eff}} \ll 20\%$), cắt đứt đường tắt nhận diện danh tính protein toàn cục.
- **Chống overfit sớm của `EquiDrugGNN`**: Bổ sung dropout/regularization có kiểm soát trên tầng message-passing & residual của `EquiDrugGNN` (và readout $f$) để kéo dài đà tăng sau epoch 30 và phá vỡ trần `0.9631` trên `BindingDB random`.
