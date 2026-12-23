# Báo Cáo Kết Quả Thực Nghiệm & Phân Tích Cơ Chế Vòng 1 (`EquiBAN A3`)

**Thiết lập chuẩn**: `seed = 42`, `LR = 5e-5`, `100` epoch (`batch = 64` cho `random`, `32` cho `cluster`), kiến trúc `EquiBAN A3` (`1,047,978` tham số huấn luyện được, **`0` tầng BatchNorm**, `1` hàm mất mát BCE làm mượt nhãn $`\varepsilon = 0.05`$, triển khai tại `equiban.py` theo đặc tả [03_theorist_distilled_spec.md](03_theorist_distilled_spec.md)). Số liệu tham chiếu `DrugBAN` và `HaTinh v2.0` lấy từ báo cáo gốc và kiểm định trực tiếp 7 checkpoint (`NLL`, `ECE`, các metric không-shortcut trong [00_shortcut_and_behavior_interim.md](00_shortcut_and_behavior_interim.md) và [00b_feedback_semicold_proof.md](00b_feedback_semicold_proof.md)).

![Tổng kết Thực nghiệm & Đường cong Huấn luyện Vòng 1 (EquiBAN A3)](figures/round1_full_diagnostics.png)

---

## 1. Bảng 1 — Tổng Kết Thực Nghiệm Trên Cả 4 Benchmark (`seed = 42`)

| Benchmark | Mô hình | AUROC | AUPRC | Acc | F1 | Sens | Spec | Test Loss | $`\text{ECE}_{15}`$ | Best Ep | Ep-100 (`AUROC / Loss`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BioSNAP random** | `DrugBAN` *(tái lập)* | 0.9091 | 0.9126 | 0.8389 | – | – | – | 0.7241 | 0.1206 | 89 | – |
| **BioSNAP random** | `HaTinh v2.0` | **0.9288** | 0.9272 | 0.8667 | – | – | – | 0.6113 | 0.1063 | – | – |
| **BioSNAP random** | **`EquiBAN A3` (Vòng 1)** | 0.9281 | **0.9293** | **0.8671** | **0.8663** | **0.8729** | **0.8614** | **0.3977** | **0.0810** | 29 | `0.9217 / 0.4420` *(ECE 0.0964)* |
| **BindingDB random** | `DrugBAN` *(tái lập)* | **0.9631** | 0.9517 | 0.9065 | – | – | – | 0.3482 | 0.0563 | 81 | – |
| **BindingDB random** | `HaTinh v2.0` | **0.9631** | **0.9519** | **0.9093** | – | – | – | 0.3435 | 0.0573 | 63 | – |
| **BindingDB random** | **`EquiBAN A3` (Vòng 1)** | 0.9580 | 0.9455 | 0.9009 | 0.9009 | 0.9008 | 0.9011 | **0.2702** | **0.0394** | 36 | `0.9564 / 0.2842` *(`p = 0.5` Acc 0.9091)* |
| **BioSNAP cluster** | `DrugBAN` *(Non-DA)* | 0.6369 | 0.6330 | 0.5766 | – | – | – | 0.7082 | **0.1280** | 1 | – |
| **BioSNAP cluster** | `HaTinh v2.0` | 0.7895 | 0.7920 | 0.7089 | – | – | – | 1.1443 | 0.2161 | 49 | – |
| **BioSNAP cluster** | **`EquiBAN A3` (Vòng 1)** | **0.8127** | **0.8226** | **0.7552** | **0.7533** | **0.7633** | **0.7473** | **0.6897** | 0.1602 | 24 | **`0.7915 / 0.9094`** *(AUPRC 0.7956)* |
| **BindingDB cluster** | `DrugBAN` *(Non-DA bài báo)* | 0.575 | – | – | – | – | – | – | – | – | – |
| **BindingDB cluster** | `HaTinh v2.0` *(shortcut!)* | **0.6664** | **0.5947** | **0.5835** | – | – | – | 0.7996 | 0.1744 | 10 | `0.6033 / –` *(`Drug-Shuf=0.6294`)* |
| **BindingDB cluster** | **`EquiBAN A3` (Vòng 1)** | 0.6002 | 0.5355 | – | – | – | – | **0.7446** | – | 4 | `0.5080 / 1.3707` *(dừng sớm ep 46)* |

### Nhận xét trọng tâm từ Bảng 1 (đối chiếu Hình Panel A–D)

1. **Cải thiện toàn diện trên `BioSNAP cluster` (Panel A & D)**:
   - `EquiBAN A3` phá kỷ lục ở mọi chỉ số xếp hạng và phân loại: **AUROC `0.8127`** (**`+0.0232`** so với `HaTinh v2.0`, **`+0.1758`** so với `DrugBAN`), **AUPRC `0.8226`** (**`+0.0306`**), **Acc `0.7552`** (**`+4.63%`**), đồng thời cắt **Test Loss** từ `1.1443` xuống **`0.6897`** (**`-39.7%`**) và hạ $`\text{ECE}_{15}`$ từ `0.2161` xuống `0.1602`.
   - Đặc biệt, ngay cả tại **epoch 100** (`AUROC 0.7915 / AUPRC 0.7956 / Loss 0.9094`), `EquiBAN A3` vẫn **vượt đỉnh tốt nhất (best epoch)** của `HaTinh v2.0` (`0.7895 / 0.7920 / 1.1443`), khẳng định kiến trúc không BatchNorm + chuẩn hóa siêu cầu triệt tiêu hiệu quả sự phân kỳ trên miền protein–thuốc mới khi mức thiên lệch nhãn biên vừa phải (`30.6%` protein thuần `0/1`).
2. **Hiệu chuẩn vượt trội & ổn định dài hạn ở miền `random` (Panel C)**:
   - Trên `BioSNAP random`, `EquiBAN A3` vượt cả hai baseline ở **AUPRC (`0.9293`)**, **Acc (`0.8671`)**, **Test Loss (`0.3977`, giảm `-34.9%` so với `HT v2.0` và `-45.1%` so với `DrugBAN`)**, và $`\text{ECE}_{15}`$ (**`0.0810`**); AUROC (`0.9281`) tiệm cận sát `HT v2.0` (`0.9288`).
   - Trên `BindingDB random`, hiệu chuẩn đạt mức rất thấp (**Test Loss `0.2702`, `-21.3%`** so với `HT v2.0`; $`\text{ECE}_{15} = 0.0394`$; độ tụt AUROC ep 36 → 100 chỉ `0.0016`, `p = 0.5` Acc tại ep 100 đạt `0.9091`), nhưng **đỉnh AUROC chững sớm ở `0.9580`** (`-0.0051` so với `0.9631` của `DrugBAN`/`HT v2.0`).
3. **Sụp đổ nhanh trên `BindingDB cluster` (Panel B)**:
   - `EquiBAN A3` chỉ chạm đỉnh `0.6002` (`AUPRC 0.5355`, `Loss 0.7446`) tại **epoch 4**, rồi giảm hẳn về vùng ngẫu nhiên **`0.5080`** (`Val Loss = 1.3707`) tại **epoch 46** (dừng sớm để dành ngân sách cho Vòng 2).
   - Quan trọng: điểm `0.6664` của `HaTinh v2.0` trên `BindingDB cluster` cũng **không phải tương tác thật** — kiểm định checkpoint chứng minh `Drug-Shuffled = 0.6294`, **`Intra-Prot AUROC = 0.5384`**, và thặng dư tương tác thuần $`\Delta_{\text{int}}`$ chỉ là **`+0.0358`**. Cả hai mô hình đều thất bại trước cấu trúc shortcut khắc nghiệt của tập này (**`66.9%`** protein và **`65.3%`** thuốc thuần `0/1` trong `source_train`).

---

## 2. Bảng 2 — Phân Tích Cơ Chế Vật Lý & Bộ Metric Không-Shortcut (Vòng 1)

| Benchmark | Mô hình | $`\rho(\lVert f \rVert, N\cdot L)`$ | $`\rho(\lvert\text{logit}\rvert, N\cdot L)`$ | $`\gamma_{\text{pos}} \text{ vs } \gamma_{\text{neg}}`$ | Trung vị $`L_{\text{eff}}`$ (*tỷ lệ* $`L`$) | $`\bar{\mu}_{\text{solv}}`$ *(ep1 → 100)* | $`\bar{\tau}`$ *(ep1 → 100)* | RMS Logit | $`\text{AUROC}_{\text{intra-P}}`$ | $`\text{Acc}_{\text{CM}}`$ *(`p = 0.5`)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP rand** | `DrugBAN` | – | +0.095 | – | – | – | – | 8.16 | 0.8317 | 52.9% *(n=927)* |
| **BioSNAP rand** | `HaTinh v2.0` | – | +0.123 | – | – | – | – | 8.14 | **0.8511** | **63.9%** *(n=927)* |
| **BioSNAP rand** | **`EquiBAN A3`** | **+0.055** | **+0.069** | **0.418 vs 0.358** | 223.7 *(49.4%)* | `0.500 -> 0.502` | `8.00 -> 8.64` | **3.43** | 0.8390 | 60.7% *(n=927)* |
| **BindingDB rand** | `DrugBAN` | – | +0.211 | – | – | – | – | 9.07 | 0.8604 | **66.8%** *(n=1067)* |
| **BindingDB rand** | `HaTinh v2.0` | – | +0.092 | – | – | – | – | 8.22 | **0.8853** | 66.7% *(n=1067)* |
| **BindingDB rand** | **`EquiBAN A3`** | **-0.022** | **-0.014** | **0.439 vs 0.415** | 237.7 *(42.9%)* | `0.500 -> 0.504` | `8.00 -> 8.84` | **3.43** | 0.8701 | 61.1% *(n=1067)* |
| **BioSNAP clust** | `DrugBAN` | – | +0.027 | – | – | – | – | 1.02 | 0.5924 | – *(n=0)* |
| **BioSNAP clust** | `HaTinh v2.0` | – | +0.069 | – | – | – | – | 6.10 | **0.7276** | – *(n=0)* |
| **BioSNAP clust** | **`EquiBAN A3`** | **+0.030** | **+0.023** | **0.404 vs 0.330** | 199.9 *(42.3%)* | `0.500 -> 0.501` | `8.00 -> 8.59` | **2.97** | 0.6978 | – *(n=0)* |
| **BindingDB clust** | `HaTinh v2.0` | – | -0.065 | – | – | – | – | 2.09 | 0.5384 | – *(n=0)* |

(*Ghi chú*: $`\rho(\cdot, \cdot)`$ *là hệ số tương quan hạng Spearman trên tập test*; $`L_{\text{eff}}`$ *là độ dài túi gắn hiệu dụng theo entropy attention*; $`\text{Acc}_{\text{CM}}`$ *đánh giá trên đúng tập mẫu ngược nhãn biên protein của `audit.json` với ngưỡng `p = 0.5`.*)

### Những cơ chế Vòng 1 đã kiểm chứng thành công
- **Bất biến kích thước (Size Invariance) gần như tuyệt đối**: $`\text{Spearman}(\lVert f \rVert, N\cdot L)`$ nằm sát `0` trên cả ba tập (`+0.055`, `-0.022`, `+0.030`), và $`\text{Spearman}(\lvert\text{logit}\rvert, N\cdot L)`$ giảm từ `+0.211` (`DrugBAN` BindingDB) xuống **`-0.014`**. Bể dung môi phụ thuộc chiều dài $`L_0 e^{\beta\mu}`$ và lớp readout bậc nhất có hệ số chuẩn hóa đã triệt tiêu hoàn toàn trôi chuẩn theo kích thước phân tử/protein.
- **Tự phân tách tỷ lệ gắn (Bound Occupancy) không cần giám sát túi gắn**: $`\gamma_{\text{pos}} \gt \gamma_{\text{neg}}`$ nhất quán ở cả 3 tập (`0.418 vs 0.358` trên BioSNAP random, `0.439 vs 0.415` trên BindingDB random, và lớn nhất `0.404 vs 0.330`, $`\Delta\gamma = +0.074`$, trên tập cold-start `BioSNAP cluster`).
- **Chặn đứng bùng nổ logit**: Chuẩn hóa siêu cầu ($`s \in [5.0, 5.45]`$) giữ `RMS Logit` ổn định trong dải **`2.97–3.43`** (so với **`8.14–9.07`** ở `DrugBAN`/`HaTinh v2.0`), trực tiếp cắt giảm `21–45%` Test Loss và `24–33%` ECE.

---

## 3. Ba Nút Thắt Gốc Cần Chuyển Sang Phản Biện Độc Lập #2 & Vòng 2

Dù thắng lớn trên `BioSNAP cluster` và hiệu chuẩn, dữ liệu cơ chế ở Bảng 2 phơi bày **3 nút thắt gốc** giải thích trọn vẹn lý do `EquiBAN A3` chưa phá trần `BindingDB random` và sụp đổ trên `BindingDB cluster`:

### Nút thắt 1 — Đường tắt biên protein chưa bị chặn dưới BCE i.i.d.
- Dù đổi hoàn toàn kiến trúc sang `EquiBAN`, hàm mất mát vẫn là **BCE i.i.d. đơn lẻ**, nên gradient vẫn ưu tiên khai thác hàm cộng tính biên $`f(d,p) \approx g_P(p) + g_D(d)`$.
- Hệ quả đo được trực tiếp: `Spearman(logit, prot_rate)` vẫn đạt **`+0.657`** (BioSNAP rand) và **`+0.773`** (BindingDB rand); $`\text{AUROC}_{\text{intra-P}}`$ còn thấp hơn `HaTinh v2.0` (`0.839` vs `0.851` trên BioSNAP rand; `0.870` vs `0.885` trên BindingDB rand; `0.698` vs `0.728` trên BioSNAP clust); và $`\text{Acc}_{\text{CM}}`$ chỉ dừng ở **`60.7–61.1%`**.
- Trên `BindingDB cluster` — nơi **`66.9%` protein train thuần `0/1`** — tín hiệu shortcut này áp đảo ngay từ **epoch 5**, khiến mô hình ghi nhớ danh tính protein train và giảm hẳn về `0.5080` trên protein mới.

### Nút thắt 2 — Tham số nhiệt động $`\mu_{\text{solv}}, \tau`$ gần như đóng băng ở `LR = 5e-5`
- Do dùng chung `LR = 5e-5` cho cả mạng lớn lẫn hai tham số vô hướng/tuyến tính nhiệt động, qua trọn **100 epoch**:
  - Thế hóa dung môi $`\bar{\mu}_{\text{solv}}`$ chỉ dịch chuyển vỏn vẹn **`0.500 -> 0.501..0.504`** ($`\Delta \lt 0.004`$).
  - Nhiệt độ nghịch đảo $`\bar{\tau}`$ chỉ nhích chậm **`8.00 -> 8.59..8.84`**.
- Hệ quả trực tiếp: trọng số attention chưa đủ sắc để co cụm vào túi gắn đặc hiệu, mà **trải rộng trên `42–49%` toàn bộ chiều dài protein** (trung vị $`L_{\text{eff}} \approx 200\text{--}238`$ residue). Khi attention lấy trung bình gần nửa chuỗi protein, vector $`f`$ vô tình hoạt động như **global average pooling của ESM-2**, tiếp tay cho shortcut nhận diện họ protein thay vì trích xuất tương tác cục bộ thuốc–túi gắn.

### Nút thắt 3 — Overfit sớm ở `EquiDrugGNN` kết hợp làm mượt nhãn đồng đều $`\varepsilon = 0.05`$
- `EquiDrugGNN` chiếm **`507,872` tham số** (~`48.5%` toàn mô hình) nhưng hiện có **`0` dropout** trên các tầng attention liên kết và nhánh residual; `train_loss` giảm sâu xuống `0.12–0.15` (sát sàn lý thuyết 0.117 của nhãn mượt $`\varepsilon = 0.05`$), đẩy đỉnh validation tới sớm (**ep 24–36**).
- Đồng thời, trên `BindingDB random`, làm mượt nhãn đồng đều $`\varepsilon = 0.05`$ kéo phẳng các logit đúng có biên độ cao gần ngưỡng quyết định, làm chững AUROC ở **`0.9580`** (`-0.0051` so với `0.9631`), dù hiệu chuẩn (`Test Loss = 0.2702`, `ECE = 0.0394`) và `p=0.5` Acc (`0.9091` tại ep 100) đều đạt mức tốt nhất.

---

## 4. Câu Hỏi Trọng Tâm Đặt Ra Cho Phản Biện Độc Lập #2 & Thiết Kế Vòng 2

1. **Khử đường tắt protein ngay trong hàm mục tiêu và kiến trúc**: Cơ chế học tương phản/xếp hạng trong-protein (*intra-protein*), hiệu chỉnh biên phản thực (*counterfactual marginal debiasing*), hay tách thành phần biên $`g_P(p)`$ khỏi tương tác cặp $`h_{\text{int}}(d, p)`$ sẽ tối ưu nhất để đồng thời bứt phá `BindingDB cluster` (`> 0.68+`), nâng mạnh $`\text{AUROC}_{\text{intra-P}}`$ và $`\text{Acc}_{\text{CM}}`$, mà không làm suy giảm hiệu chuẩn?
2. **Tháo băng động học nhiệt động** $`\mu_{\text{solv}}, \tau`$ **và tạo túi gắn thưa**: Làm sao tham số hóa lại (hoặc tách tốc độ học/chính quy hóa entropy) để $`L_{\text{eff}}`$ hội tụ thực sự về vùng túi gắn sinh học (`5–15%` chiều dài protein) mà vẫn giữ nguyên `0` BatchNorm và tính bất biến kích thước?
3. **Cân bằng lại dung lượng `EquiDrugGNN` & làm mượt nhãn**: Giảm/regularize `EquiDrugGNN` (dropout có kiểm soát, chiều ẩn gọn hơn) và kiểm soát $`\varepsilon`$ (hoặc thay bằng giới hạn biên động) để phá trần `0.9631` trên `BindingDB random` trong khi giữ vững lợi thế `Test Loss / ECE` và kỷ lục `BioSNAP cluster`.
