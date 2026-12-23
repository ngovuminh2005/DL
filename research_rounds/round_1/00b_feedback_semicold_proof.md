# Chứng Minh Thực Nghiệm Giả Thuyết `feedback.png`: Ngưỡng Trần Shortcut & Ma Trận 2×2 Semi-Cold (Vòng 1)

**Phạm vi**: Hoàn tất chuỗi kiểm định nhân quả từ `feedback_probe.py` trên bộ dữ liệu `BindingDB` (`seed=42`), kiểm chứng trực tiếp hai câu hỏi cốt lõi của `feedback.png`: (1) mô hình **mù hoàn toàn thuốc** đạt AUROC cao tới đâu (`Probe A`), và (2) mô hình sụp đổ ra sao khi cắt rời từng phương thức trong **ma trận 2×2 Semi-Cold** (`Probe B`).

![Kiểm chứng Ma trận 2×2 Semi-Cold & Shortcut Đơn phương thức trên BindingDB](figures/feedback_shortcut_audit.png)

---

## 1. Bảng 1 — Ngưỡng trần Shortcut Đơn phương thức (`Probe A`, `BindingDB random`)

Thử nghiệm trên `datasets/bindingdb/random` (`34,439` train / `4,920` val / `9,840` test; `pos_rate = 41.40%`). Hai mạng đơn phương thức (`ProtOnlyNet` dùng đúng `ProteinCNN` và `DrugOnlyNet` dùng đúng `MolecularGCN` của `DrugBAN`) loại bỏ 100% đầu vào phương thức còn lại (25 epoch; `DrugBAN Full` chạy 30 epoch; phép hoán vị trung bình trên 5 seed độc lập).

| Mô hình / Phép thử (`BindingDB random`) | AUROC | AUPRC | Test Loss (BCE) | Drug-Shuffled AUROC | Prot-Shuffled AUROC | Pure Int. Gain ($`\Delta_{\text{int}}`$) | $`\text{AUROC}_{\text{intra-P}}`$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Empirical Prot-Only** *(tỷ lệ biên train, 0 ML)* | **0.9031** | 0.8705 | – | – | – | – | – |
| **DrugBAN Prot-Only** *(mù thuốc 100%, 433K params)* | **0.8991** | **0.8635** | **0.3972** | – | – | – | **0.5004** |
| **DrugBAN Drug-Only** *(mù protein 100%, 243K params)* | **0.5905** | 0.4918 | 0.6693 | – | – | – | 0.6050 |
| **DrugBAN Full** *(30 ep, 1.07M params)* | **0.9553** | **0.9398** | **0.3002** | **0.7964** | **0.5155** | **+0.1588** | **0.8428** |

**Nhận xét nhanh (`Probe A`)**:
- **Chỉ cần nhìn protein đã chạm trần `0.90`**: Mạng `DrugBAN Prot-Only` mù thuốc hoàn toàn đạt **`0.8991` AUROC** (`AUPRC 0.8635`, `Loss 0.3972`), gần như khớp khít ngưỡng thống kê thuần `0.9031`, trong khi `Intra-Prot AUROC = 0.5004` (đoán ngẫu nhiên tuyệt đối khi cố định protein).
- **Lệch pha cực đại giữa hai phương thức**: Ở chiều ngược lại, `DrugBAN Drug-Only` (mù protein) chỉ đạt **`0.5905`**. Ngay cả ở `DrugBAN Full` (`0.9553`), khi tráo ngẫu nhiên toàn bộ phân tử thuốc (`Drug-Shuffled`), AUROC vẫn giữ nguyên **`0.7964`** (còn tráo protein sụp ngay về **`0.5155`**), cho thấy phần lớn điểm số đến từ ghi nhớ phân phối biên của protein.

---

## 2. Bảng 2 — Ma trận 2×2 Semi-Cold của `feedback.png` trên `BindingDB` (`Probe B`)

Từ `datasets/bindingdb/full.csv`, thực thể khóa (`Protein` hoặc `SMILES`) được chia rời rạc hoàn toàn `80/10/10` (`overlap = 0`), sau đó lọc tập `val`/`test` giữ đúng các cặp mà thực thể còn lại đã xuất hiện trong `train` (`25 epoch`, `seed=42`):
- **`Unseen-D / Seen-P`** (`(P, D1) -> (P, D2)`): `11,714 / 1,464 / 1,465` thuốc rời rạc; tập test lọc `n = 4,895` (`98.6%` mẫu test có protein đã thấy).
- **`Seen-D / Unseen-P`** (`(P1, D) -> (P2, D)` — đúng sơ đồ kiểm chứng của `feedback.png`): `2,098 / 262 / 263` protein rời rạc; tập test lọc `n = 5,012` (`89.2%` mẫu test có thuốc đã thấy).

| Ô Ma trận Semi-Cold (`BindingDB`) | Mô hình | Test AUROC | AUPRC | Test Loss | Drug-Shuffled | Pure Int. Gain ($`\Delta_{\text{int}}`$) | $`\text{AUROC}_{\text{intra-P}}`$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Seen-D / Seen-P`** *(random)* | `DrugBAN` *(30 ep / ref 100 ep)* | 0.9553 *(0.9631)* | 0.9398 | 0.3002 | 0.7964 | +0.1588 | 0.8428 |
| **`Seen-D / Seen-P`** *(random)* | `HaTinh v2.0 (ESM-2)` *(ref 100 ep)* | **0.9631** | 0.9519 | 0.3435 | 0.7780 | +0.1850 | 0.8853 |
| **`Unseen-D / Seen-P`** *(`(P, D1) -> (P, D2)`)* | `DrugBAN` *(25 ep)* | **0.9520** | 0.9364 | **0.3083** | **0.8194** | **+0.1326** | 0.8167 |
| **`Unseen-D / Seen-P`** *(`(P, D1) -> (P, D2)`)* | `HaTinh v2.0 (ESM-2)` *(25 ep)* | **0.9569** | 0.9435 | **0.2724** | **0.8079** | **+0.1490** | 0.8089 |
| **`Seen-D / Unseen-P`** *(`(P1, D) -> (P2, D)`, `feedback.png`)* | `DrugBAN` *(25 ep)* | **0.5601** | 0.3381 | **0.9194** | **0.5506** | **+0.0095** | 0.5794 |
| **`Seen-D / Unseen-P`** *(`(P1, D) -> (P2, D)`, `feedback.png`)* | `HaTinh v2.0 (ESM-2)` *(25 ep)* | **0.6664** | 0.4905 | **0.8040** | **0.6271** | **+0.0393** | 0.6112 |
| **`Unseen-D / Unseen-P`** *(cluster, tham chiếu)* | `DrugBAN` *(Non-DA bài báo)* | 0.575 | – | – | – | – | – |
| **`Unseen-D / Unseen-P`** *(cluster, tham chiếu)* | `HaTinh v2.0 (ESM-2)` *(checkpoint gốc)* | **0.6652** | 0.5947 | 0.7996 | **0.6294** | **+0.0358** | **0.5384** |

**Điểm mấu chốt từ đường cong Validation (Panel C)**:
- Ở **`Unseen-D / Seen-P`**, cả hai mô hình hội tụ mượt (`Val Loss` giảm đều về `0.27–0.31`, `Val AUROC ~ 0.95`).
- Ở **`Seen-D / Unseen-P`**, `Val Loss` tăng phân kỳ ngay sau các epoch đầu (vọt lên `0.90–1.04` ở `DrugBAN` và `0.65–0.67` ở `HaTinh v2.0`), chứng tỏ mô hình overfit mạnh vào đặc trưng nhận diện protein train và mất kiểm soát xác suất khi gặp protein mới.

---

## 3. Kết luận Cơ chế & Bộ 4 Metric Đánh giá Không-Shortcut cho Vòng 2

### 3.1 Bất đối xứng tuyệt đối của cơ chế tổng quát hóa hiện tại
1. **Ẩn toàn bộ thuốc gần như vô hại**: Chuyển từ `Seen-D / Seen-P` sang `Unseen-D / Seen-P` chỉ làm AUROC của `DrugBAN` giảm `0.0033` (`0.9553 -> 0.9520`) và `HaTinh v2.0` giảm `0.0062` (`0.9631 -> 0.9569`). Nguyên nhân trực tiếp là đường tắt biên protein vẫn còn nguyên vẹn (`Drug-Shuffled = 0.8194` và `0.8079`).
2. **Ẩn riêng protein làm sụp đổ hoàn toàn**: Chuyển sang `Seen-D / Unseen-P` (`(P1, D) -> (P2, D)`) làm `DrugBAN` giảm mạnh từ `0.9553` xuống **`0.5601`** (tương đương mức full cold-start `cluster = 0.575`), với **`Pure Int. Gain = +0.0095`** (tương tác cặp gần như bằng không).
3. **Bản chất thực sự của mức tăng từ ESM-2**: Trên `Seen-D / Unseen-P`, `HaTinh v2.0` nâng AUROC lên **`0.6664`** (và `0.6652` ở `cluster`), nhưng tới `0.6271` đã có sẵn khi **tráo ngẫu nhiên thuốc** (`Drug-Shuffled`); đóng góp tương tác thực (`Pure Int. Gain`) chỉ là **`+0.0393`** (`+0.0358` trên `cluster`). Tức ESM-2 chủ yếu giúp **chuyển giao shortcut theo họ protein tương đồng**, chưa thực sự giải được bài toán nhận diện tương tác thuốc–protein đặc hiệu.

### 3.2 Bộ 4 Metric Đánh giá Không-Shortcut bắt buộc cho Vòng 2

Để đảm bảo mọi cải tiến kiến trúc và hàm mất mát ở Vòng 2 thực sự học **vật lý tương tác cặp** thay vì tối ưu đường tắt biên, toàn bộ thực nghiệm Vòng 2 sẽ báo cáo **song song** bộ metric SOTA chuẩn (`AUROC`, `AUPRC`, `Acc`, `F1`, `Loss`) cùng **4 metric không-shortcut** sau:

**1. Intra-Protein AUROC** ($`\text{AUROC}_{\text{intra-P}}`$) — miễn nhiễm 100% với mọi hàm chỉ phụ thuộc protein $`g_P(p)`$:

```math
\text{AUROC}_{\text{intra-P}} = \frac{1}{\lvert\mathcal{P}_{\text{mixed}}\rvert} \sum_{p \in \mathcal{P}_{\text{mixed}}} \text{AUROC}\big(\{(y_i, \hat{s}_i) : p_i = p\}\big)
```

trong đó $`\mathcal{P}_{\text{mixed}}`$ là tập các protein trong tập test có cả mẫu dương lẫn mẫu âm.

**2. Pure Interaction Gain** ($`\Delta_{\text{int}}`$) — đo thặng dư dự báo thực sự do ghép đúng cặp $`(d, p)`$ so với biên đơn phương thức mạnh nhất (trung bình trên $`K=5`$ hoán vị ngẫu nhiên $`\pi`$):

```math
\Delta_{\text{int}} = \text{AUROC}(d, p) - \max\Big(\mathbb{E}_{\pi}[\text{AUROC}(d_{\pi}, p)],\; \mathbb{E}_{\pi}[\text{AUROC}(d, p_{\pi})]\Big)
```

**3. Counter-Marginal Accuracy** ($`\text{Acc}_{\text{CM}}`$) — độ chính xác trên tập con các mẫu test có nhãn thật đi ngược lại nhãn biên chiếm ưu thế của protein đó trong tập train ($`\bar{y}_{\text{train}}(p) \ge 0.8`$ nhưng $`y=0`$, hoặc $`\bar{y}_{\text{train}}(p) \le 0.2`$ nhưng $`y=1`$):

```math
\text{Acc}_{\text{CM}} = \frac{1}{\lvert\mathcal{D}_{\text{CM}}\rvert} \sum_{(d, p, y) \in \mathcal{D}_{\text{CM}}} \mathbb{I}\big(\hat{y}(d, p) = y\big)
```

**4. Ma trận Semi-Cold `Unseen-P / Seen-D`** (`(P1, D) -> (P2, D)`) — kiểm tra bắt buộc song song với `random` và `cluster`: một mô hình vượt qua shortcut phải đồng thời nâng cao **Test AUROC**, $`\Delta_{\text{int}}`$, và $`\text{AUROC}_{\text{intra-P}}`$ trên chính ô `Seen-D / Unseen-P` mà không để `Test Loss` phân kỳ.
