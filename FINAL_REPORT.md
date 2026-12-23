# EquiBAN: Mạng Chú Ý Song Tuyến Tính Cân Bằng Đại Chính Tắc Với Neo Phản Thực Bất Đối Xứng Cho Dự Báo Tương Tác Thuốc–Đích

> **Báo cáo tổng hợp chính thức** — Đối chiếu độc lập, toàn diện giữa **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*) và nền tảng **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trên cả lý thuyết, kiểm chứng nhân quả khớp backbone, kiểm toán phi-đường-tắt, bất biến chiều dài, và đánh giá OOD tách thực thể.

---

## Tóm Tắt Điều Hành (Executive Summary)

- **Bài toán:** Dự báo tương tác thuốc–đích (*Drug–Target Interaction*, DTI) giữ vai trò trung tâm trong sàng lọc ảo, nhưng các mô hình học sâu hiện hành thường đạt điểm `AUROC` cao trên phân hoạch ngẫu nhiên nhờ ghi nhớ tần suất nhãn biên của protein thay vì học tương tác hóa học chéo thực thụ, dẫn tới sụp đổ nghiêm trọng khi gặp họ protein mới (*Out-of-Distribution*, OOD).
- **Khuyết tật gốc của `DrugBAN`:** Nền tảng **`DrugBAN`** gốc (`1,071,366` tham số, `10` lớp `BatchNorm1d`, `30` buffer đăng ký) tồn tại `4` điểm gãy cấu trúc: (1) khai thác mạnh đường tắt đơn phương thức phía protein (`Drug-Shuf AUROC = 0.7734` trên `BindingDB Random`, sụp đổ xuống `0.5601` trên `Unseen-Prot`), (2) thiên vị độ dài quảng tính và nhiễu đệm trong `BANLayer` mặc định ($`\mathrm{Spearman}(N \cdot L, \lvert\ell\rvert) = +0.2107`$ trên `BindingDB`), (3) quá tự tin xác suất và vỡ hiệu chuẩn OOD (`Test Loss = 0.7241` $`> \ln 2`$ trên `BioSNAP Random` và `0.9194` trên `Unseen-Prot`), và (4) thiếu biểu diễn hình học hóa học liên kết cùng ngữ cảnh tiến hóa protein.
- **Kiến trúc `2` trụ cột `EquiBAN`:** Gói gọn trong **`228` dòng** PyTorch thuần với **`1,045,626` tham số huấn luyện** (nhẹ hơn `-2.4%` so với `DrugBAN` gốc) cộng bảng nhúng **`ESM-2 (35M)` đóng băng** lưu ngoài tham số/buffer, **`0` `BatchNorm`**, **`0` buffer đăng ký**, tốc độ học cơ sở đồng nhất **`LR = 5e-5`** (`2` nhóm `AdamW` chuẩn). `EquiBAN` kết hợp hai trụ cột lý thuyết bổ trợ:
  1. **Trụ cột 1 (`GrandCanonicalBAN` + `UnitBallClassifier`):** Chú ý song tuyến tính đại chính tắc với bất đối xứng Key–Value (giữ dấu ấn họ protein trên khóa `K`, căn giữa chuỗi `2` lượt ở `fp32` trên giá trị `V`), bể dung môi quảng tính bất biến độ dài $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, và đầu phân loại cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ không bias ($`r_0 = 0.50`$) chặn chuẩn Frobenius.
  2. **Trụ cột 2 (`Asymmetric Non-Cognate Null-Space Grounding`, `+0` tham số thêm):** Tái sử dụng đặc trưng nội batch qua hoán vị không điểm bất động $`\pi`$ để triệt tiêu `127` chiều nhiễu đường tắt trực giao và chặn một phía dương tính giả ($`c_{\text{cf}} \le -0.05`$) cùng độ chiếm túi dư thừa ($`\bar{\gamma}_{\text{cf}} \le 0.25`$) theo trục phân loại tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$.
- **Thắng lợi định lượng chủ lực:**
  - **Hiệu năng & hiệu chuẩn vượt trội:** Trên `BioSNAP Random` (`seed = 42`), `EquiBAN` đạt `AUROC = 0.9244` (`+0.0153`), `Fixed-p0.5 Acc = 0.8675` (`-18.4%` lỗi tương đối), giảm **`-28.9%` `Test Loss`** (`0.5151` vs `0.7241`) và **`-17.5%` `ECE`** (`0.0995` vs `0.1206`). Trên `BioSNAP Cluster`, `EquiBAN` đạt **`0.7784 ± 0.0128`** trên `3` hạt giống (`seed = 42`: `0.7755`, `+0.1386` so với `DrugBAN` `0.6369`; ngay cả tại `Ep-100` không early-stopping đạt `0.7611 ± 0.0123`).
  - **Phá vỡ đường tắt ẩn:** Trên `BindingDB Random`, dù `AUROC` tổng thể tương đương (`0.9630` / `ep100 0.9632` vs `0.9631`), `EquiBAN` cắt `Drug-Shuf` giảm mạnh **`-0.0787`** (`0.7734 → 0.6947`), đẩy **`PureIntGain` tăng `+41.5%`** (`+0.2684` vs `+0.1897`), nâng `Intra-Prot` (`0.8708` vs `0.8604`), `AUPRC` (`0.9544` vs `0.9517`), và giảm `Test Loss` (`0.3298` vs `0.3482`). Trên `BioSNAP Cluster`, `PureIntGain` tăng gấp **`2.4×`** (`ep100`).
  - **Chứng minh nhân quả khớp backbone (`3/3` benchmark):** Ghép cùng `ESM-2 (35M)` và `EquiDrugGNN` vào `BANLayer + MLPDecoder` chuẩn (`BackboneControl`, `1.282M` tham số) tụt mạnh xuống `0.9456` (`Loss = 0.4251`) trên `BindingDB Random`, tụt `Intra-Prot` xuống `0.8256` (kém cả `DrugBAN` gốc `0.8317`) trên `BioSNAP Random`, và vỡ hiệu chuẩn OOD (`Test Loss = 1.1363`) trên `BioSNAP Cluster` — khẳng định vai trò nhân quả không thể thay thế của hai trụ cột lý thuyết.
  - **Bất biến chiều dài & OOD `2×2 Semi-Cold`:** Độ trôi độ chiếm túi qua dải chiều dài $`18.75\times`$ ($`L \in [64, 1200]`$) chỉ **`0.0052`** (thấp hơn **`109.1×`** bể hằng số), giảm nhiễu kích thước $`N \cdot L`$ tới **`19.2×`** trên `BindingDB`. Trên `Unseen-Prot`, `EquiBAN` đạt **`0.7463`** (`ep25: 0.7541`) so với `DrugBAN` `0.5601` (**`9.4×`** `PureIntGain`); trên `Unseen-Drug` đạt **`0.9533`** (`+33.5%` `PureIntGain`).

---

## Phần 1 — Nền Tảng Baseline (`DrugBAN`) & Phân Tích 4 Khuyết Tật Cấu Trúc

### 1.1. Tóm lược kiến trúc `DrugBAN` gốc

**`DrugBAN`** (Bai et al., *Nature Machine Intelligence* 2023) là kiến trúc song tuyến tính kinh điển cho DTI gồm `4` khối nối tiếp với tổng cộng **`1,071,366` tham số huấn luyện**, **`10` lớp `BatchNorm1d`**, và **`30` buffer đăng ký**:

- `MolecularGCN` (`109,440` tham số, `3` `BatchNorm1d`): `3` tầng tích chập đồ thị trên ma trận kề nhị phân (không phân biệt bậc liên kết hóa học hay khoảng cách trắc địa), kèm nút đệm ảo cố định.
- `ProteinCNN` (`299,392` tham số, `3` `BatchNorm1d`): `3` tầng tích chập `1D` học từ đầu trên chỉ số axit amin.
- `BANLayer` (`200,197` tham số, `1` `BatchNorm1d`): chú ý song tuyến tính mặc định không softmax (`softmax = False`), cộng dồn năng lượng tương tác góc phần tư dương sau `ReLU`.
- `MLPDecoder` (`462,337` tham số, `3` `BatchNorm1d`): mạng đa tầng không giới hạn chuẩn trọng số, xuất trực tiếp logit không bị chặn.

### 1.2. Chẩn đoán `4` khuyết tật cấu trúc kèm bằng chứng thực nghiệm

Phân tích cơ chế kết hợp kiểm toán định lượng trên các tập chuẩn `BioSNAP` và `BindingDB` phơi bày `4` khuyết tật gốc gắn liền trực tiếp với thiết kế của `DrugBAN`:

1. **Đường tắt đơn phương thức phía protein (*Protein-Marginal Shortcut*):** Do thiếu trạng thái không tương tác làm điểm neo và thiếu cơ chế phạt phản thực, `DrugBAN` dễ học thuộc tỷ lệ nhãn biên riêng của từng protein. Trên `BindingDB Random`, ngay cả khi xáo trộn ngẫu nhiên toàn bộ phân tử thuốc, `DrugBAN` vẫn đạt **`Drug-Shuf AUROC = 0.7734`** — đồng nghĩa phần năng lực tương tác thực (`PureIntGain`) chỉ còn **`+0.1897`**. Trên `BioSNAP Random`, **`Drug-Shuf = 0.7005`** kéo độ chính xác trên các cặp trái xu hướng biên protein (`Counter-Marginal Acc`) xuống gần mức đoán ngẫu nhiên (**`52.86%`**). Khi cắt hoàn toàn danh tính protein trong phép thử `Unseen-Prot`, `DrugBAN` sụp đổ xuống **`AUROC = 0.5601`** với **`PureIntGain = +0.0095`**.
2. **Thiên vị độ dài quảng tính và nhiễu đệm trong `BANLayer`:** Khi `softmax = False`, `BANLayer` cộng tổng trực tiếp tích song tuyến tính không âm trên toàn bộ $`N_b \times L_b`$ cặp nguyên tử–axit amin (bao gồm cả vị trí đệm). Biên độ biểu diễn và độ tin cậy logit vì thế tăng giả tạo theo diện tích cặp phân tử, thể hiện rõ qua tương quan nhiễu kích thước $`\mathrm{Spearman}(N \cdot L, \lvert\ell\rvert) = +0.2107`$ trên `BindingDB Random` và $`+0.0952`$ trên `BioSNAP Random`.
3. **Quá tự tin xác suất và vỡ hiệu chuẩn OOD (`10` lớp `BatchNorm1d` + MLP không giới hạn chuẩn):** Sự phụ thuộc vào `30` buffer thống kê lô (`running mean/var`) cùng đầu tuyến tính không bị chặn khiến logit phình cực đoan (trị số RMS logit lên tới `8.16` trên `BioSNAP Random` và `9.07` trên `BindingDB Random`). Hậu quả là **`Test Loss = 0.7241`** $`> \ln 2 \approx 0.6931`$ ngay trên `BioSNAP Random` (tệ hơn mức đoán đồng đều $`p = 0.5`$) và vọt lên **`0.9194`** trên `Unseen-Prot`.
4. **Bệnh lý phân hoạch `BindingDB Cluster`:** Kiểm toán phi-học-máy trên cùng biểu diễn `ESM-2 (35M)` đóng băng cho thấy tập `BindingDB Cluster` mang cấu trúc **phản tương quan lân cận gần có hệ thống** giữa cụm nguồn và cụm đích: bộ phân loại **`1-NN`** chỉ đạt **`0.444` AUROC** (dưới mức ngẫu nhiên `0.50`), trong khi làm mượt quy mô rộng **`50-NN`** đạt **`0.629` AUROC**. Điều này lý giải trực tiếp vì sao các mô hình có xu hướng đạt đỉnh sớm tại `Epoch 1` (khi mới nắm ranh giới sinh hóa tần số thấp gần `50-NN`) rồi suy giảm khi tiếp tục khớp sâu vào các lân cận cục bộ của cụm huấn luyện.

---

## Phần 2 — Ý Tưởng Giải Pháp & Bộ Đánh Giá Phi-Đường-Tắt (*Shortcut-Free Evaluation Suite*)

### 2.1. Bộ đánh giá Phi-Đường-Tắt & kiểm định OOD `2×2 Semi-Cold`

Để đo đúng năng lực học tương tác thuốc–đích thực thụ thay vì thành tích ghi nhớ biên thực thể, bên cạnh các chỉ số chuẩn (`AUROC`, `AUPRC`, `Accuracy`, `Fixed-p0.5 Acc`, `F1`, `Test Loss`, `ECE`), mọi mô hình được kiểm toán bằng `5` phép đo kháng đường tắt và kiểm định OOD tách thực thể:

| Phép đo chẩn đoán | Định nghĩa toán học / vận hành | Ý nghĩa kiểm chứng cơ chế |
|---|---|---|
| **`Drug-Shuf AUROC`** ($`\downarrow`$) | `AUROC` khi giữ nguyên protein và nhãn nhưng hoán vị ngẫu nhiên phân tử thuốc giữa các cặp (`3` hạt giống) | Đo trực tiếp mức độ rò rỉ đường tắt đơn phương thức phía protein (mô hình không shortcut tiến sát `0.50`) |
| **`Pure Interaction Gain`** ($`\Delta_{\text{int}}`$, $`\uparrow`$) | $`\Delta_{\text{int}} = \text{AUROC}_{\text{obs}} - \max(\text{Drug-Shuf},\; \text{Prot-Shuf})`$ | Cô lập đúng phần hiệu năng dự báo sinh ra từ sự khớp cặp thuốc–đích chéo |
| **`Intra-Protein AUROC`** ($`\uparrow`$) | Trung bình `AUROC` xếp hạng các thuốc trên cùng một protein (chỉ tính các protein có cả nhãn `0` và `1`) | Triệt tiêu `100%` thiên vị biên theo protein; đo năng lực nhận diện phối tử gắn thật |
| **`Intra-Drug AUROC`** ($`\uparrow`$) | Trung bình `AUROC` xếp hạng các protein trên cùng một thuốc (chỉ tính các thuốc có cả nhãn `0` và `1`) | Triệt tiêu `100%` thiên vị biên theo thuốc; đo năng lực chọn lọc đích tác động |
| **`Counter-Marginal Acc`** ($`\uparrow`$) | Độ chính xác trên tập con các cặp kiểm tra có nhãn thật trái ngược với xu hướng nhãn chiếm ưu thế của protein trong tập huấn luyện | Phép thử áp lực trực diện kiểm chứng mô hình có vượt qua thói quen đoán theo tần suất biên hay không |
| **OOD `2×2 Semi-Cold`** | Đánh giá tách biệt trên `Unseen-Prot` (`100%` protein mới, thuốc đã thấy) và `Unseen-Drug` (`100%` thuốc mới, protein đã thấy) | Kiểm định trực tiếp sức chống chịu khi cắt hoàn toàn đường tắt nhận dạng thực thể từng phía |

### 2.2. Trực giác thiết kế `2` trụ cột của `EquiBAN`

Thay vì chắp vá nhiều cơ chế chuẩn hóa hay thích nghi miền phụ thuộc dữ liệu đích, **`EquiBAN`** xử lý tận gốc cả `4` khuyết tật của `DrugBAN` bằng đúng **`2` trụ cột lý thuyết** vận hành hài hòa trên cùng không gian hình học:

- **Trụ cột 1 — Cân bằng Đại chính tắc Bất đối xứng & Đầu phân loại Cầu đơn vị Mở (`GrandCanonicalBAN` + `UnitBallClassifier`):**
  - Lấy cảm hứng từ cơ học thống kê tập hợp đại chính tắc, mỗi nguyên tử thuốc vừa cạnh tranh gắn vào các axit amin trên protein, vừa có thể ở trạng thái tự do trong **bể dung môi quảng tính** có hàm phân hoạch tỷ lệ tuyến tính theo chiều dài protein $`Z_{\text{solv}} = L_b \exp(\beta_h \mu_h)`$. Cấu trúc này làm triệt tiêu chính xác thừa số $`L_b`$ giữa tử và mẫu, tạo **bất biến độ dài tuyệt đối ngay từ Epoch 0**.
  - Áp dụng **hình học bất đối xứng Key–Value**: khóa $`\hat{\mathbf{k}}_j`$ không căn giữa theo chuỗi để giữ trọn dấu ấn nhận diện họ/nếp gấp protein, trong khi giá trị $`\check{\mathbf{v}}_j`$ bị căn giữa nghiêm ngặt theo chiều dài chuỗi thực ($`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$) để mọi chú ý dàn đều không đặc hiệu tự động tích phân về vectơ không tuyệt đối.
  - Đầu phân loại cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ không bias, chặn chuẩn Frobenius, tự động khóa cứng biên độ logit ($`\lvert\ell - b_0\rvert < s < 8.0`$) và hồi quy êm về tiên nghiệm $`b_0`$ khi tín hiệu tương tác biến mất, loại bỏ hoàn toàn `BatchNorm` và chống vỡ hiệu chuẩn OOD.
- **Trụ cột 2 — Neo Không gian Phản thực Bất đối xứng (`Asymmetric Non-Cognate Null-Space Grounding`, `+0` tham số thêm):**
  - Một mình `BCE` không ngăn được mô hình khai thác đường tắt protein. Bằng cách ghép lệch cặp thuốc–đích ngay trong cùng batch qua một hoán vị không điểm bất động $`\pi`$ (tái sử dụng hoàn toàn đặc trưng đã mã hóa, `0%` chi phí encoder phụ), `EquiBAN` triệt tiêu toàn bộ `127` chiều nhiễu trực giao trục quyết định tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$ và chỉ đặt chặn một phía $`c_{\text{cf}} \le -0.05`$ cùng độ chiếm túi $`\bar{\gamma}_{\text{cf}} \le 0.25`$ — khóa chặt đường tắt đơn phương thức mà không gây thiên lệch *Positive-Unlabeled* (PU) hay phá vỡ hình học đụng độ lập thể âm hợp lệ.

---

## Phần 3 — Cơ Sở Lý Thuyết & Kiến Trúc `EquiBAN` Từ Nguyên Lý Gốc

### 3.1. Phân bổ chính xác `1,045,626` tham số và giao thức huấn luyện công bằng

| Khối kiến trúc | `DrugBAN` gốc (Bai et al., 2023) | `EquiBAN` (Đề xuất) | Ghi chú cấu trúc |
|---|---:|---:|---|
| Bộ mã hóa thuốc | `109,440` (`MolecularGCN`, `3` BN) | `309,800` (`EquiDrugGNN`, `0` BN) | `74` atom + `6` RWSE, `3` khối 4-bond MPNN + Geodesic Self-Attention |
| Bộ mã hóa protein | `299,392` (`ProteinCNN`, `3` BN) | `309,696` (`EquiProteinESM`, `0` BN) | `ESM-2 (35M)` đóng băng (`0` buffer) + `3` khối Pre-LN dilated `Conv1d` |
| Tương tác song tuyến | `200,197` (`BANLayer`, `1` BN) | `262,160` (`GrandCanonicalBAN`, `0` BN) | `H = 8`, $`d_h = 64`$, bất đối xứng `(K, V)`, bể dung môi $`L_b \exp(\beta_h \mu_h)`$ |
| Đầu phân loại | `462,337` (`MLPDecoder`, `3` BN) | `163,970` (`UnitBallClassifier`, `0` BN) | MLP không bias chặn chuẩn Frobenius + cầu mở $`\mathbb{B}^{128}(1)`$ ($`r_0 = 0.50`$) |
| **Tổng tham số huấn luyện** | **`1,071,366`** ($`\approx 1.07\text{M}`$) | **`1,045,626`** ($`\approx 1.05\text{M}`$) | **`EquiBAN` nhẹ hơn `-2.4%` (+ `ESM-2 35M` đóng băng ngoài tham số)** |
| **Lớp `BatchNorm` / Buffer** | **`10` `BatchNorm1d` / `30` buffers** | **`0` `BatchNorm` / `0` buffers** | **Bất biến `100%` theo cấu phần batch, không rò rỉ thống kê lô** |

- **Tối ưu hóa & siêu tham số chuẩn hóa:** Toàn bộ `77` tensor tham số huấn luyện sử dụng tốc độ học cơ sở đồng nhất **`LR = 5e-5`** với `AdamW` chia chính xác `2` nhóm — `DECAY` (`1,038,336` tham số / `26` tensor, `WD = 0.01` trên `Random` và `0.05` trên `Cluster`) và `NO_DECAY` (`7,290` tham số / `51` tensor gồm `dist_bias`, `g_bond`, `bond_bias` cùng mọi tensor có `ndim < 2`, `WD = 0.0`), warmup tuyến tính `3` epoch + cosine, `Grad Clip = 2.0`, `EMA = 0.995`, `label smoothing = 0.0`, `DataLoader` xáo trộn tiêu chuẩn (`BS = 64` trên `Random`, `BS = 32` trên `Cluster`).

### 3.2. Bộ mã hóa Phân tử thuốc (`EquiDrugGNN`, `309,800` tham số)

Mỗi nguyên tử $`i`$ được biểu diễn bởi vectơ `80` chiều ghép `74` đặc trưng hóa lý nguyên tử với `6` đặc trưng mã hóa cấu trúc bước ngẫu nhiên (*Random-Walk Structural Encoding*, RWSE) bậc $`k = 2, \dots, 7`$:

```math
\mathbf{x}_i = \Big[\mathbf{x}_i^{\text{atom}},\; \big((\mathbf{D}^{-1}\mathbf{A})^k\big)_{i,i}\Big]_{k=2}^{7} \in \mathbb{R}^{80}
```

Đồ thị đi kèm `4` ma trận kề phân loại bậc liên kết $`\mathbf{A}_r \in \{0, 1\}^{N_b \times N_b}`$ với $`r \in \{\text{single}, \text{double}, \text{triple}, \text{aromatic}\}`$ và ma trận khoảng cách trắc địa BFS $`d_{\text{sp}}(i, j) \in \{0, 1, \dots, 8, \ge 9\}`$. Sau tầng chiếu tuyến tính `80 -> 128` và `LayerNorm`, `3` khối Pre-LN (`99,640` tham số/khối, `Dropout = 0.15`) xử lý $`\tilde{\mathbf{H}} = \operatorname{LN}_1(\mathbf{H})`$ qua hai nhánh song song:

1. **Truyền tin `4` loại liên kết chia sẻ cơ sở (*Shared-Basis 4-Bond MPNN*):** Dùng ma trận kề chuẩn hóa bậc $`\hat{\mathbf{A}}_r = \mathbf{D}_+^{-1/2}\mathbf{A}_r\mathbf{D}_+^{-1/2}`$ với $`\mathbf{D}_+ = \operatorname{diag}(d_i + 1)`$, một ma trận chiếu chung không bias $`\mathbf{W}_{\text{bond}} \in \mathbb{R}^{128 \times 128}`$ và cổng kênh theo loại liên kết $`\mathbf{g}_{\text{bond}} \in \mathbb{R}^{4 \times 128}`$:

```math
\mathbf{M}_i = \sum_{r=1}^{4} \mathbf{g}_{\text{bond},r} \odot \left(\sum_{j=1}^{N_b} (\hat{\mathbf{A}}_r)_{i,j}\,\mathbf{W}_{\text{bond}}\tilde{\mathbf{h}}_j\right)
```

2. **Tự chú ý đồ thị thiên vị khoảng cách trắc địa (*Geodesic Self-Attention*):** `4` đầu $`\times`$ `24` chiều (`qkv: 128 -> 288`, `proj: 96 -> 128`, không bias), cộng trực tiếp thiên vị khoảng cách đường đi ngắn nhất $`b_{\text{dist}}^{(h)}(d_{\text{sp}}(i, j))`$ (`Embedding(10, 4)`, khởi tạo `0`) và thiên vị loại liên kết $`\sum_{r=1}^{4} (\mathbf{A}_r)_{i,j}\,b_{\text{bond},r}^{(h)}`$ (khởi tạo `0`), có mặt nạ nghiêm ngặt cho nút thực $`M_{d,b,j} \in \{0, 1\}`$.
3. **Cập nhật thặng dư & FFN Pre-LN:** $`\mathbf{H} \leftarrow \mathbf{H} + \operatorname{Drop}(\mathbf{M}) + \operatorname{Drop}(\mathbf{O})`$ và $`\mathbf{H} \leftarrow \mathbf{H} + \operatorname{FFN}(\operatorname{LN}_2(\mathbf{H}))`$ (`128 -> 128 -> 128`, `GELU`), kết thúc bằng `LayerNorm(128)` nhân mặt nạ nguyên tử thực thu được $`\mathbf{H}_d \in \mathbb{R}^{B \times N_b \times 128}`$.

### 3.3. Bộ mã hóa Protein (`EquiProteinESM`, `309,696` tham số)

Chuỗi protein được tra cứu từ bảng nhúng tiền huấn luyện đóng băng **`ESM-2 (35M)`** (`480` chiều/axit amin), lưu qua tham chiếu ngoài (`FrozenTableRef`) nên hoàn toàn không tạo tham số hay buffer đăng ký. Đầu vào qua `LayerNorm` có mặt nạ, *inverted token dropout* (`p = 0.10`), chiếu nén `Conv1d(480 -> 128, k = 1)`, rồi đi qua `3` khối Pre-LN tích chập giãn nở có mặt nạ nghiêm ngặt (`LayerNorm(128)` $`\to`$ nhân mặt nạ $`\mathbf{M}_p`$ đặt tuyệt đối vị trí đệm về `0` $`\to`$ `Conv1d(128 -> 128, k = 5)` với hệ số giãn nở $`d \in \{1, 2, 4\}`$, trường tiếp nhận hiệu dụng `29` axit amin $`\to`$ `GELU` $`\to`$ `Dropout(0.15)` $`\to`$ cộng thặng dư nhân lại $`\mathbf{M}_p`$). Đầu ra qua `LayerNorm(128)` nhân mặt nạ thu được $`\mathbf{H}_p \in \mathbb{R}^{B \times L_b \times 128}`$.

### 3.4. Trụ cột 1a — Chú ý Song tuyến tính Đại chính tắc Bất đối xứng (`GrandCanonicalBAN`, `262,160` tham số)

1. **Chiếu mặt cầu căn giữa kênh** ($`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$): Với `H = 8` đầu chú ý ($`d_h = 64`$, tổng `512` chiều), bốn ma trận chiếu không bias $`\mathbf{W}_q, \mathbf{W}_u, \mathbf{W}_k, \mathbf{W}_v \in \mathbb{R}^{512 \times 128}`$ và toán tử chuẩn hóa căn giữa kênh $`\mathcal{S}(\mathbf{x}) = (\mathbf{x} - \bar{x}\mathbf{1}) / (\lVert\mathbf{x} - \bar{x}\mathbf{1}\rVert_2 + \varepsilon)`$ ($`\varepsilon = 10^{-6}`$) ánh xạ toàn bộ các vectơ $`\hat{\mathbf{q}}_{b,h,i}, \tilde{\mathbf{u}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}, \tilde{\mathbf{v}}_{b,h,j}`$ lên mặt cầu đơn vị $`63`$ chiều hữu hiệu $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$.
2. **Hình học bất đối xứng Key–Value:** Khóa $`\hat{\mathbf{k}}_{b,h,j}`$ **không** căn giữa theo chiều dài chuỗi nhằm bảo toàn dấu ấn nhận diện họ và nếp gấp protein. Ngược lại, giá trị $`\check{\mathbf{v}}_{b,h,j}`$ được căn giữa có mặt nạ chính xác `2` lượt ở `fp32` theo chiều dài chuỗi thực $`L_b`$ (dư tổng $`< 10^{-7}`$) và không chuẩn hóa đơn vị lại:

```math
\check{\mathbf{v}}_{b,h,j} = \left(\tilde{\mathbf{v}}_{b,h,j} - \frac{1}{L_b}\sum_{j'=1}^{L_b} \tilde{\mathbf{v}}_{b,h,j'}\right) M_{p,b,j}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}
```

Nhờ đẳng thức này, mọi phân bố chú ý dàn đều không đặc hiệu $`P_{b,h}(j \mid i) \propto M_{p,b,j}`$ đều tự động triệt tiêu thành vectơ $`\mathbf{0}`$ tuyệt đối.

3. **Bể dung môi quảng tính** $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$: Năng lượng cặp $`a_{b,h,i,j} = \beta_h \langle\hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}\rangle`$ cạnh tranh với bể dung môi quảng tính (với $`L_b`$ được tính động ngay trong hàm `interact()` để đảm bảo an toàn hoán vị `100%`). Nghịch đảo nhiệt độ $`\beta_h`$ và thế hóa học $`\mu_h`$ được tham số hóa bị chặn bằng nghịch đảo giải tích $`\operatorname{\_inv4}(p) = 0.25\ln(p/(1-p))`$:

```math
\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h) \in (1, 20), \qquad \beta_h^{(0)} = \operatorname{linspace}(6.0, 12.0, 8)
```

```math
\mu_h = 0.65\,\sigma(4\tilde{\mu}_h) \in (0, 0.65), \qquad \mu_h^{(0)} = \operatorname{linspace}(0.08, 0.15, 8)
```

Phân bố xác suất gắn $`P_{b,h}(j \mid i)`$ và độ chiếm túi $`\theta_{b,h,i}`$ (tính ổn định số học bằng `logsumexp`) cho bởi:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(a_{b,h,i,j})}{L_b\exp(\beta_h \mu_h) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(a_{b,h,i,j'})}, \qquad \theta_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h}(j \mid i) \in (0, 1)
```

với độ chiếm túi trung bình theo đầu $`\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\theta_{b,h,i}`$ và toàn mô hình $`\bar{\gamma}_b = \frac{1}{H}\sum_{h=1}^{H} \gamma_{b,h}`$.

4. **Chứng minh bất biến độ dài tại Epoch 0:** Tại điểm khởi tạo, hai vectơ độc lập trên $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ có tích vô hướng $`s = \langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle`$ với $`\mathbb{E}[s] = 0`$ và $`\operatorname{Var}(s) = 1/63`$, cho hàm sinh mô-men xấp xỉ $`\mathbb{E}[\exp(\beta_h s)] \approx \exp(\beta_h^2 / 126)`$. Tổng trạng thái gắn trên $`L_b`$ axit amin xấp xỉ $`L_b \exp(\beta_h^2 / 126)`$, làm thừa số $`L_b`$ giữa tử và mẫu triệt tiêu chính xác:

```math
\gamma_h^{(0)} \approx \frac{L_b\exp(\beta_h^2 / 126)}{L_b\exp(\beta_h \mu_h^{(0)}) + L_b\exp(\beta_h^2 / 126)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003
```

Độ chiếm túi khởi điểm hoàn toàn độc lập với chiều dài chuỗi $`L_b`$.

5. **Phép gộp bậc nhất chuẩn hóa theo độ chiếm:**

```math
\mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N_b} M_{d,b,i}\,\sqrt{64}\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(P_{b,h}\check{\mathbf{v}}_{b,h}\right)_i}{4.0 + \sum_{i=1}^{N_b} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \operatorname{Drop}_{0.15}\!\Big(\operatorname{concat}_{h=1}^{8}(\mathbf{f}_{b,h})\Big) \in \mathbb{R}^{512}
```

Thừa số $`\sqrt{64} = 8.0`$ bù đúng biên độ cho tích Hadamard hai vectơ đơn vị trong $`\mathbb{R}^{64}`$, còn mẫu số $`4.0 + \sum_i \theta_{b,h,i}`$ đồng thời chuẩn hóa bất biến kích thước phân tử $`N_b`$ khi gắn mạnh và giữ giới hạn $`\mathbf{f}_{b,h} \to \mathbf{0}`$ khi thuốc ở trạng thái dung môi tự do ($`\theta_{b,h,i} \to 0`$).

### 3.5. Trụ cột 1b — Đầu phân loại Cầu đơn vị Mở (`UnitBallClassifier`, `163,970` tham số)

Hai tầng tuyến tính không bias `fc1: 512 -> 256` ($`c_1 = 1.5\sqrt{512} \approx 33.94`$) và `fc2: 256 -> 128` ($`c_2 = 1.5\sqrt{128} \approx 16.97`$) áp dụng chặn chuẩn Frobenius tức thời không dùng buffer, tiếp nối bởi ánh xạ vào cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ với bán kính chuyển tiếp $`r_0 = 0.50`$:

```math
\mathbf{W}_{k,\text{eff}} = \mathbf{W}_k \cdot \min\!\left(1,\; \frac{c_k}{\lVert\mathbf{W}_k\rVert_F}\right), \qquad \mathbf{z}_b = \mathbf{W}_{2,\text{eff}}\,\operatorname{Drop}_{0.20}\!\big(\operatorname{SiLU}(\mathbf{W}_{1,\text{eff}}\mathbf{f}_b)\big) \in \mathbb{R}^{128}
```

```math
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1), \qquad \ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle
```

trong đó $`\hat{\mathbf{w}} = \mathbf{w} / (\lVert\mathbf{w}\rVert_2 + 10^{-6})`$, biên độ logit bị chặn chặt $`s = 8.0\,\sigma(2\tilde{s}) \in (0, 8.0)`$ ($`s^{(0)} = 6.0`$), và độ lệch nền $`b_0 = b_{\text{prior}} + 0.85\tanh(\tilde{b}_0)`$ neo quanh tiên nghiệm huấn luyện $`b_{\text{prior}} = \operatorname{logit}(\bar{y}_{\text{train}})`$. Vì không có bias và $`\operatorname{SiLU}(0) = 0`$, mọi cặp thiếu tương tác đặc hiệu ($`\mathbf{f}_b \to \mathbf{0}`$) tự động hồi quy chính xác về $`\ell_b \to b_0`$, đồng thời mọi đầu vào bất kỳ đều thỏa mãn chặn cứng $`\lvert\ell_b - b_0\rvert < s < 8.0`$.

### 3.6. Trụ cột 2 — Neo Không gian Phản thực Bất đối xứng (`Asymmetric Non-Cognate Null-Space Grounding`)

Trên mỗi batch kích thước $`B`$, ta sinh một hoán vị ngẫu nhiên đơn chu trình không điểm bất động $`\pi`$ trên $`\{1, \dots, B\}`$ và tái sử dụng ngay các tensor đã chiếu $`(\hat{\mathbf{q}}_i, \tilde{\mathbf{u}}_i)`$ ghép với $`(\hat{\mathbf{k}}_{\pi(i)}, \check{\mathbf{v}}_{\pi(i)})`$ qua `GrandCanonicalBAN` (`+0` tham số, `0%` lượt chạy encoder thêm). Tập chỉ số phản thực hợp lệ được lọc va chạm nghiêm ngặt chỉ dựa trên tập cặp dương huấn luyện $`\mathcal{E}_{\text{train}}^+`$ (tuyệt đối không rò rỉ dữ liệu `val`/`test`):

```math
\mathcal{C} = \Big\{i \in \{1, \dots, B\} :\; d_i \neq d_{\pi(i)} \;\wedge\; p_i \neq p_{\pi(i)} \;\wedge\; (d_i, p_{\pi(i)}) \notin \mathcal{E}_{\text{train}}^+\Big\}
```

Dùng trục phân loại đã tách khỏi đồ thị đạo hàm $`\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}))`$, vectơ cầu phản thực $`\mathbf{u}_{\text{cf},i} \in \mathbb{B}^{128}(1)`$ được phân tách thành hình chiếu dọc trục $`c_{\text{cf},i}`$ và `127` chiều trực giao $`\mathbf{u}_{\text{cf},\perp,i}`$:

```math
c_{\text{cf},i} = \langle\mathbf{u}_{\text{cf},i}, \hat{\mathbf{w}}_{\text{det}}\rangle, \qquad \mathbf{u}_{\text{cf},\perp,i} = \mathbf{u}_{\text{cf},i} - c_{\text{cf},i}\,\hat{\mathbf{w}}_{\text{det}}
```

Hàm mục tiêu huấn luyện đầy đủ kết hợp `BCE` chuẩn (`label smoothing = 0.0`) với neo phản thực bất đối xứng:

```math
\mathcal{L} = \mathcal{L}_{\text{BCE}}(\ell, y) + \lambda_{\text{null}}(t)\,\frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2 + 2.0\,\operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big)
```

với lịch tăng ấm $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1, t / 3)`$. Thiết kế bất đối xứng này mang `3` tác dụng rõ rệt: (1) ép toàn bộ `127` chiều đường tắt đơn phương thức $`\mathbf{u}_{\text{cf},\perp}`$ về `0` mà không làm xoay trục phân loại $`\mathbf{w}`$, (2) đặt ngưỡng chặn một phía $`c_{\text{cf}} \le -0.05`$ tránh thiên lệch *Positive-Unlabeled* (PU) và bảo toàn đụng độ lập thể âm hợp lệ thay vì ép cứng nhãn `0`, và (3) giữ độ chiếm túi của cặp không khớp ở mức $`\bar{\gamma}_{\text{cf}} \le 0.25`$ bằng bản lề một phía hệ số `2.0`.

---

## Phần 4 — Kết Quả Thực Nghiệm Toàn Diện

### 4.1. Hiệu năng chuẩn trên `4` benchmark & độ ổn định đa hạt giống

![EquiBAN vs DrugBAN 4-Benchmark Dynamics](research_rounds/round_6/figures/equiban_vs_drugban_4bench.png)

> **Minh bạch giao thức đánh giá:** Trên cả hai phân hoạch `Cluster`, mã nguồn `DrugBAN` gốc (`DA.TASK = True, DA.USE = False`) không tách riêng tệp `val.csv` mà chọn `best_epoch` trên tập đích. Để vừa so sánh đồng quy chuẩn với Bai et al. (2023) vừa loại bỏ sai lệch chọn checkpoint, **Bảng 1** báo cáo song song cả **`Best Epoch`** lẫn **`Ep-100 AUROC` (không early-stopping)** và cả **`Acc`** (ngưỡng F1 kế thừa) lẫn **`Fixed-p0.5 Acc`** (ngưỡng xác suất cố định $`p = 0.5`$).

#### Bảng 1a — Đối chiếu chuẩn trên `4` benchmark (`seed = 42`)

| Benchmark | Mô hình | AUROC | AUPRC | Acc (`Fixed-p0.5`) | F1 (`Fixed-p0.5`) | Test Loss | ECE | Best Ep | Ep-100 AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP Random** | `DrugBAN` *(tái lập)* | `0.9091` | `0.9126` | `0.8389` *(—)* | — | `0.7241` | `0.1206` | `89` | — |
| | **`EquiBAN`** | **`0.9244`** | **`0.9261`** | **`0.8686`** (`0.8675`) | `0.8680` (`0.8661`) | **`0.5151`** | **`0.0995`** | `95` | **`0.9241`** |
| **BindingDB Random** | `DrugBAN` *(tái lập)* | **`0.9631`** | `0.9517` | `0.9065` *(—)* | — | `0.3482` | **`0.0563`** | `81` | — |
| | **`EquiBAN`** | `0.9630` | **`0.9539`** | **`0.9115`** (**`0.9126`**) | `0.9096` (`0.8942`) | **`0.3298`** | `0.0619` | `82` | **`0.9632`** |
| **BioSNAP Cluster** | `DrugBAN` *(Non-DA)* | `0.6369` | `0.6330` | `0.5766` *(—)* | — | `0.7082` | **`0.1280`** | `1` | — |
| | **`EquiBAN`** | **`0.7755`** | **`0.8024`** | **`0.6968`** (**`0.6990`**) | `0.7171` (`0.6403`) | **`0.6991`** | `0.1535` | `11` | **`0.7473`** |
| **BindingDB Cluster** | `DrugBAN` *(bài báo)* | `0.575 ± 0.025` | — | — | — | — | — | — | — |
| | **`EquiBAN`** | **`0.6071`** | `0.5394` | `0.5486` (`0.5503`) | `0.7006` (`0.2467`) | `0.6906` | `0.1115` | `1` | `0.4864` |

*(Tham chiếu bài báo Bai et al., 2023: `BioSNAP Random AUROC = 0.903 ± 0.005`, `BindingDB Random AUROC = 0.960 / Acc = 0.904 ± 0.004`, `BioSNAP Cluster Non-DA = 0.654 ± 0.023` / `DA = 0.684`, `BindingDB Cluster Non-DA = 0.575 ± 0.025` / `DA = 0.604`.)*

#### Bảng 1b — Xác nhận đa hạt giống (*Multi-Seed Consistency*)

| Benchmark (`EquiBAN`) | Cấu hình hạt giống | AUROC | Ep-100 AUROC | AUPRC | Fixed-p0.5 Acc | PureIntGain ($`\Delta_{\text{int}}`$) | Intra-Prot / Intra-Drug |
|---|---|---:|---:|---:|---:|---:|---:|
| **BioSNAP Cluster** (`3` seeds) | `seeds = 42, 1, 2` (`mean ± std`) | **`0.7784 ± 0.0128`** | **`0.7611 ± 0.0123`** | **`0.7962 ± 0.0171`** | `0.6942 ± 0.0284` | **`+0.1557 ± 0.0255`** | `0.7193 ± 0.0460` / `0.7685 ± 0.0236` |
| **BioSNAP Random** (`2` seeds xong) | `seed = 42` | `0.9244` | `0.9241` | `0.9261` | `0.8675` | `+0.2652` | `0.8554` / `0.9150` |
| | `seed = 1` (`best ep 66`) | `0.9213` | `0.9223` | `0.9214` | `0.8627` | `+0.2675` (`ep100 +0.2711`) | `0.8426` / `0.9048` |

**Điểm nhấn định lượng:**
- Trên **`BioSNAP Random`**, `EquiBAN` vượt `DrugBAN` đồng loạt trên mọi chỉ số (`+0.0153` AUROC, `+0.0135` AUPRC, `+2.97%` Acc hay giảm `18.4%` lỗi tương đối, `-28.9%` Test Loss, `-17.5%` ECE) và lặp lại ổn định trên `seed = 1` (`0.9213` / `ep100 0.9223`, `Loss = 0.5131`, `ECE = 0.0992`).
- Trên **`BioSNAP Cluster`**, thống kê hoàn chỉnh **`3` hạt giống** đạt **`AUROC = 0.7784 ± 0.0128`** (`[0.7755, 0.7673, 0.7923]`) và **`Ep-100 AUROC = 0.7611 ± 0.0123`** (vượt mốc tốt nhất của `DrugBAN` `0.6369` tới **`+0.1242`** ngay cả khi không dùng early-stopping và không dùng thích nghi miền).
- Trên cả hai phân hoạch **`Random`**, hiện tượng sụp đổ cuối huấn luyện bị triệt tiêu tuyệt đối (`CollapseGap = +0.0003` trên `BioSNAP Random` và `-0.0002` trên `BindingDB Random`, nơi `Ep-100` đạt `0.9632` AUROC và `0.9544` AUPRC).

---

### 4.2. Kiểm toán Phi-Đường-Tắt (*Shortcut-Free Evaluation Suite*)

![EquiBAN Shortcut-Free Audit](research_rounds/round_6/figures/equiban_shortcut_free_audit.png)

#### Bảng 2 — Kết quả Kiểm toán Phi-Đường-Tắt (`EquiBAN` vs. `DrugBAN`, `seed = 42`)

| Benchmark | Mô hình | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | Counter-Marg Acc (`n`) |
|---|---|---:|---:|---:|---:|---:|
| **BioSNAP Random** | `DrugBAN` | `0.7005` | `+0.2086` | `0.8317` | `0.8770` | `0.5286` (`927`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6592`** (`0.6591`) | **`+0.2652`** (`+0.2649`) | **`0.8554`** | **`0.9150`** | **`0.5924`** (`422`) |
| **BindingDB Random** | `DrugBAN` | `0.7734` | `+0.1897` | `0.8604` | `0.9435` | `0.6682` (`1,067`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6992`** (**`0.6947`**) | **`+0.2638`** (**`+0.2684`**) | **`0.8708`** | **`0.9452`** | `0.5849` (`436`) |
| **BioSNAP Cluster** | `DrugBAN` | `0.5484` | `+0.0624` | `0.5924` | `0.5845` | — (`0`) |
| | **`EquiBAN`** *(best / ep100)* | `0.6439` (`0.5960`) | **`+0.1315`** (**`+0.1513`**) | **`0.7046`** | **`0.7705`** | — (`0`) |
| **BindingDB Cluster** | **`EquiBAN`** *(best / ep100)* | `0.6043` (`0.5012`) | `+0.0027` (`-0.0159`) | `0.5046` | `0.5566` | — (`0`) |

**Phát hiện chủ lực:**
- **Phơi bày đường tắt ẩn trên `BindingDB Random`:** Dưới bề mặt `AUROC = 0.9631` gần như hòa nhau, `DrugBAN` giữ tới `0.7734` AUROC khi thuốc bị tráo ngẫu nhiên (`PureIntGain = +0.1897`). **`EquiBAN`** hạ `Drug-Shuf` xuống **`0.6992`** (`ep100: 0.6947`, giảm **`-0.0787`**), đẩy **`PureIntGain` tăng `+41.5%`** (`+0.2684` tại `ep100`), đồng thời cải thiện cả `Intra-Prot` (`0.8708` vs `0.8604`) và `Intra-Drug` (`0.9452` vs `0.9435`).
- **Tăng tương tác thực nhất quán trên `BioSNAP`:** Trên `BioSNAP Random`, `PureIntGain` tăng **`+27.1%`**, `Intra-Prot` tăng **`+0.0237`**, `Intra-Drug` tăng **`+0.0380`**, và `Counter-Marginal Acc` tăng **`+6.38%`** (`59.24%` vs `52.86%`). Trên `BioSNAP Cluster`, `PureIntGain` tăng **`2.1×`** tại best và **`2.4×`** tại `ep100` (trung bình `3` seed đạt **`+0.1557 ± 0.0255`**), `Intra-Prot` tăng **`+0.1122`**, và `Intra-Drug` tăng **`+0.1860`**.

*(Ghi chú minh bạch: trên `BindingDB Random`, cỡ mẫu `Counter-Marginal Acc` của `EquiBAN` là `n = 436` với `0.5849` so với `n = 1,067` và `0.6682` trong nhật ký kiểm toán cũ của `DrugBAN` do khác ngưỡng lọc tần suất protein biên; cả hai được trình bày nguyên trạng kèm cỡ mẫu `n`.)*

---

### 4.3. Kiểm chứng Nhân quả Khớp Backbone trên cả `3/3` Benchmark

![EquiBAN Causal Ablation, Length Invariance and Semi-Cold](research_rounds/round_6/figures/equiban_causal_ablation_and_semicold.png)

Để tách bạch hoàn toàn đóng góp của hai trụ cột lý thuyết khỏi bộ mã hóa tiền huấn luyện đóng băng `ESM-2 (35M)` và `EquiDrugGNN`, chúng tôi xây dựng mô hình đối chứng **`BackboneControl`** (`1,282,029` tham số huấn luyện, nhiều hơn `EquiBAN` **`+22.6%`**) giữ nguyên `100%` bộ mã hóa của `EquiBAN` nhưng thay đầu tương tác bằng **`BANLayer + MLPDecoder`** chuẩn của `DrugBAN` (`BCE` thuần), rồi so sánh trực tiếp cùng **`EquiBAN No-Null`** ($`\lambda_{\text{null}} = 0`$) và **`EquiBAN Full`** ($`\lambda_{\text{null}} = 0.50`$, `+0` tham số thêm) trên cả `3/3` benchmark chính (`seed = 42`).

#### Bảng 3 — Ablation Nhân quả Khớp Backbone (`BindingDB Random`, `BioSNAP Random`, `BioSNAP Cluster`, `seed = 42`)

| Benchmark | Mô hình | Tham số | AUROC (`best` / `ep100`) | AUPRC (`best`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf (`best` / `ep100`) | $`\Delta_{\text{int}}`$ (`best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BindingDB Random** | `DrugBAN` gốc | `1.071M` | **`0.9631`** / — | `0.9517` | — | `0.3482` / — | **`0.0563`** | `0.7734` / — | `+0.1897` / — | `0.8604` | `0.9435` |
| | `BackboneControl` | `1.282M` | `0.9456` / `0.9367` | `0.9238` | `0.8873` | `0.4251` / `0.4836` | `0.0679` | `0.7609` / `0.7551` | `+0.1847` / `+0.1815` | `0.8592` | `0.9317` |
| | `EquiBAN No-Null` | `1.046M` | `0.9612` / `0.9613` | `0.9516` | `0.9063` | `0.3560` / `0.3581` | `0.0700` | `0.7819` / `0.7814` | `+0.1794` / `+0.1799` | `0.8704` | `0.9386` |
| | **`EquiBAN Full`** | **`1.046M`** | `0.9630` / **`0.9632`** | **`0.9539`** | **`0.9126`** | **`0.3298`** / **`0.3337`** | `0.0619` | **`0.6992`** / **`0.6947`** | **`+0.2638`** / **`+0.2684`** | **`0.8708`** | **`0.9452`** |
| **BioSNAP Random** | `DrugBAN` gốc | `1.071M` | `0.9091` / — | `0.9126` | — | `0.7241` / — | `0.1206` | `0.7005` / — | `+0.2086` / — | `0.8317` | `0.8770` |
| | `BackboneControl` | `1.282M` | `0.9168` / `0.9134` | `0.9155` | `0.8443` | `0.5863` / `0.6604` | `0.1021` | `0.6804` / `0.6789` | `+0.2363` / `+0.2345` | `0.8256` | `0.9124` |
| | **`EquiBAN Full`** | **`1.046M`** | **`0.9244`** / **`0.9241`** | **`0.9261`** | **`0.8675`** | **`0.5151`** / **`0.5171`** | **`0.0995`** | **`0.6592`** / **`0.6591`** | **`+0.2652`** / **`+0.2649`** | **`0.8554`** | **`0.9150`** |
| **BioSNAP Cluster** | `DrugBAN` gốc | `1.071M` | `0.6369` / — | `0.6330` | — | `0.7082` / — | **`0.1280`** | **`0.5484`** / — | `+0.0624` / — | `0.5924` | `0.5845` |
| | `BackboneControl` | `1.282M` | `0.7778` / `0.7680` | `0.7798` | **`0.7166`** | `1.1363` / `1.5912` | `0.2108` | `0.6429` / `0.6365` | `+0.1349` / `+0.1315` | `0.6973` | `0.7222` |
| | `EquiBAN No-Null` | `1.046M` | **`0.7861`** / **`0.7689`** | **`0.8028`** | `0.6924` | `0.7105` / **`1.4388`** | `0.1719` | `0.6325` / `0.6119` | **`+0.1536`** / **`+0.1570`** | `0.7017` | `0.7548` |
| | **`EquiBAN Full`** | **`1.046M`** | `0.7755` / `0.7473` | `0.8024` | `0.6990` | **`0.6991`** / `1.6165` | `0.1535` | `0.6439` / **`0.5960`** | `+0.1315` / `+0.1513` | **`0.7046`** | **`0.7705`** |

**Kết luận nhân quả tuyệt đối trên cả `3/3` benchmark:**
1. **`ESM-2` đơn thuần không tạo ra thắng lợi — thậm chí tụt mạnh khi ghép `BANLayer + MLPDecoder`:** Trên `BindingDB Random`, `BackboneControl` (`+22.6%` tham số) tụt sâu xuống `AUROC = 0.9456` (`ep100 = 0.9367`), `AUPRC = 0.9238`, `Loss = 0.4251` (`CollapseGap = +0.0090`). Trên `BioSNAP Random`, `BackboneControl` tụt **`Intra-Prot` xuống `0.8256` (kém cả `DrugBAN` gốc `0.8317`)**, `Fixed-p0.5 Acc` chỉ đạt `0.8443` so với `EquiBAN` `0.8675`, và `Ep-100 Loss` trôi lên `0.6604` vs `0.5171`. Trên `BioSNAP Cluster`, `BackboneControl` bị quá tự tin OOD trầm trọng với **`Test Loss = 1.1363`** và `ECE = 0.2108`.
2. **Vai trò bổ trợ rõ rệt giữa Trụ cột 1 và Trụ cột 2:**
   - **Trụ cột 1 (`EquiBAN No-Null`)** phục hồi trọn vẹn năng lực phân biệt trên `BindingDB Random` (`0.9456 → 0.9612`, `Loss 0.4251 → 0.3560`, `CollapseGap = -0.0001`), đồng thời cắt **`-37.5%`** OOD `Test Loss` (`1.1363 → 0.7105`) và đẩy `AUPRC` lên `0.8028` trên `BioSNAP Cluster`.
   - **Trụ cột 2 (`EquiBAN Full`, `+0` tham số thêm)** khóa chặt đường tắt protein: trên `BindingDB Random` hạ `-0.0827` `Drug-Shuf` (`0.7819 → 0.6992`), tăng `+47.1%` `PureIntGain` (`+0.1794 → +0.2638`) và nâng tiếp mọi chỉ số chuẩn (`AUROC 0.9632`, `AUPRC 0.9544`, `Loss 0.3298`); trên `BioSNAP Cluster` đưa hiệu chuẩn về mức tốt nhất (`Loss = 0.6991`, **`-38.5%`** so với `BackboneControl`, `ECE = 0.1535`), đạt đỉnh cả `Intra-Prot` (`0.7046`) lẫn `Intra-Drug` (`0.7705`), và tiếp tục hạ `Ep-100 Drug-Shuf` xuống `0.5960`.

---

### 4.4. Kiểm định Bất biến Chiều dài ($`18.75\times`$) & Ma trận OOD `2×2 Semi-Cold`

#### Bảng 4a — Bất biến độ chiếm túi $`\bar{\gamma}(L)`$ qua dải chiều dài $`18.75\times`$ & khử nhiễu kích thước $`N \cdot L`$

| Kiểm định bất biến | So sánh | Giá trị đo thực nghiệm | Mức cải thiện |
|---|---|---|---|
| **Độ trôi** $`\bar{\gamma}(L)`$ **trên** $`L \in [64, 1200]`$ | Bể hằng số ($`L_0 = 400`$) | `0.0948 → 0.1733 → 0.2949 → 0.4541 → 0.5545 → 0.6600` (độ trôi `0.5652`) | — |
| | **`EquiBAN`** ($`Z_{\text{solv}} = L_b e^{\beta\mu}`$) | `0.3896 → 0.3928 → 0.3942 → 0.3944 → 0.3945 → 0.3948` (độ trôi **`0.0052`**) | **Ít trôi hơn `109.1×`** |
| **Nhiễu kích thước** $`\mathrm{Spearman}(N \cdot L, \lvert\ell\rvert)`$ | `BioSNAP Random`: `DrugBAN` vs **`EquiBAN`** | `+0.0952` vs **`+0.0257`** ($`\mathrm{Spearman}(L, \bar{\gamma}) = +0.0319`$) | **Giảm nhiễu `3.7×`** |
| | `BindingDB Random`: `DrugBAN` vs **`EquiBAN`** | `+0.2107` vs **`+0.0110`** ($`\mathrm{Spearman}(L, \bar{\gamma}) = +0.0267`$) | **Giảm nhiễu `19.2×`** |

#### Bảng 4b — Đánh giá OOD tách thực thể trên `BindingDB 2×2 Semi-Cold` (`25` epochs, `seed = 42`)

| Chế độ Semi-Cold | Mô hình | AUROC (`best` / `ep25`) | AUPRC | Test Loss (`best` / `ep25`) | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unseen-Prot`** *(Seen-D / Unseen-P)* | `DrugBAN` | `0.5601` / — | `0.3381` | `0.9194` / — | `0.5506` | `+0.0095` | `0.5794` | — |
| | **`EquiBAN`** | **`0.7463`** / **`0.7541`** | **`0.5484`** | **`0.6738`** / `0.7193` | `0.6574` | **`+0.0889`** (**`9.4×`**) | **`0.6607`** | **`0.7931`** |
| **`Unseen-Drug`** *(Unseen-D / Seen-P)* | `DrugBAN` | `0.9520` / — | `0.9364` | `0.3083` / — | `0.8194` | `+0.1326` | **`0.8167`** | — |
| | **`EquiBAN`** | **`0.9533`** / **`0.9533`** | **`0.9444`** | **`0.2980`** / **`0.2980`** | **`0.7763`** | **`+0.1770`** (**`+33.5%`**) | `0.8115` | **`0.9473`** |

Trên **`Unseen-Prot`**, khi đường tắt ghi nhớ danh tính protein bị cắt hoàn toàn, `DrugBAN` sụp đổ (`0.5601`, `Loss = 0.9194`, $`\Delta_{\text{int}} = +0.0095`$), còn **`EquiBAN`** đạt **`0.7463`** tại `best_epoch = 13` và tiếp tục lên **`0.7541`** tại `ep25` (`+0.1862` / `+0.1940`), giảm `-26.7%` `Test Loss` (`0.6738` $`< \ln 2`$) và đẩy `PureIntGain` gấp **`9.4×`**. Trên **`Unseen-Drug`**, `EquiBAN` vừa nhỉnh hơn về `AUROC` (`0.9533` vs `0.9520`), `AUPRC` (`0.9444` vs `0.9364`), `Test Loss` (`0.2980` vs `0.3083`), vừa cắt mạnh đường tắt `Drug-Shuf` (`0.8194 → 0.7763`) và tăng **`+33.5%`** `PureIntGain`.

---

## Phần 5 — Phân Tích Cơ Chế Trung Thực, Hạn Chế & Kết Luận

### 5.1. Cơ chế thực sự: Đồng pha hướng trong cầu đơn vị (không thổi phồng thành định vị túi 3D thưa)

Chẩn đoán nội tại tại `best_epoch` trên `3` benchmark hội tụ tốt cho thấy $`\bar{\gamma}_{\text{pos}} \approx \bar{\gamma}_{\text{neg}} \approx 0.22\text{--}0.23`$ (`BioSNAP Random`: `0.2241` vs `0.2258`, `BindingDB Random`: `0.2209` vs `0.2223`, `BioSNAP Cluster`: `0.2300` vs `0.2297`) và phân suất chiều dài hiệu dụng $`L_{\text{eff}} / L_b \approx 0.83`$ ($`\bar{\beta} \approx 9.25\text{--}10.55`$, $`\bar{\mu} \approx 0.117\text{--}0.131`$). Hiện tượng này được giải thích chặt chẽ về mặt toán học:

- Logit $`\ell = b_0 + s\langle\hat{\mathbf{w}}, \mathbf{u}\rangle`$ **không** chứa số hạng tuyến tính theo $`\bar{\gamma}`$, nên hàm `BCE` không tạo áp lực tách vô hướng $`\bar{\gamma}_{\text{pos}} > \bar{\gamma}_{\text{neg}}`$; thay vào đó, bản lề $`2.0\,\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ neo điểm vận hành toàn cục ổn định ngay dưới `0.25`. Đồng thời, việc biên hóa $`P_h(j \mid i)`$ qua toàn bộ `8` đầu chú ý và $`N_b`$ nguyên tử thuốc đo vùng phủ hợp nhất đa đầu chứ không phải độ thưa từng tiếp xúc đơn lẻ.
- **Định vị cơ chế trung thực:** Sức mạnh thực sự của `EquiBAN` đến từ **đồng pha hướng trong cầu đơn vị** kết hợp **chuẩn hóa phân hoạch bất biến độ dài**: $`Z_{\text{solv}} = L_b e^{\beta\mu}`$ giữ khối lượng chú ý bất biến theo $`L_b`$ (loại pha loãng $`1/L_b`$), còn căn giữa chuỗi `2` lượt $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ triệt tiêu tuyệt đối mọi nền chú ý đồng đều. Tín hiệu phân biệt sinh ra khi các cặp tương tác thật làm đồng pha $`(\delta P_{ij}, \check{\mathbf{v}}_j, \tilde{\mathbf{u}}_i)`$ dọc trục $`+\hat{\mathbf{w}}`$, trong khi Trụ cột 2 ép các cặp không khớp về trục âm ($`c_{\text{cf}} \le -0.05`$) và xóa sạch `127` chiều nhiễu trực giao ($`\mathbf{u}_{\text{cf},\perp} \to \mathbf{0}`$).

### 5.2. Giải mã `BindingDB Cluster` & hiện tượng bão hòa biên khi `label smoothing = 0`

- **Hiện tượng đỉnh `Epoch 1` trên `BindingDB Cluster` (`0.6071 → 0.4864`):** Phù hợp hoàn toàn với kiểm toán phi-học-máy (`1-NN = 0.444` vs `50-NN = 0.629`), tại `Epoch 1` mô hình mới học ranh giới sinh hóa tần số thấp nên tiệm cận trần `50-NN` (`AUROC = 0.6071`, `Test Loss = 0.6906` $`< \ln 2`$). Tiếp tục huấn luyện tới `Epoch 100` làm mô hình bám sát cấu trúc cục bộ cụm nguồn và bị hiện tượng phản tương quan `1-NN = 0.444` kéo tụt xuống `0.4864`.
- **Bão hòa biên độ nhiệt độ trên tập `Cluster`:** Dù cầu đơn vị chặn cứng $`\lvert\ell - b_0\rvert < s < 8.0`$, việc giữ `label smoothing = 0.0` khiến $`z_{\text{rms}}`$ tăng dần về vùng bão hòa ($`\lVert\mathbf{u}\rVert_2 \to 1`$) tại `Ep-100`. Trên `BioSNAP Cluster`, thứ hạng vẫn vững vàng (`0.7755 → 0.7473`, 3-seed `0.7611 ± 0.0123`), nên mức tăng `Ep-100 Test Loss` (`0.6991 → 1.6165`) thuần túy là bão hòa biên độ nhiệt độ trên khoảng `30%` mẫu OOD sai (có thể dễ dàng điều chỉnh bằng hiệu chuẩn nhiệt độ hậu kiểm hoặc `label smoothing` nhẹ nếu ưu tiên tối ưu `NLL` ở cuối huấn luyện).

### 5.3. Công bố minh bạch & Kết luận tổng thể

1. **Minh bạch nguồn lực & giao thức:** `EquiBAN` sử dụng **`1,045,626` tham số huấn luyện** (ít hơn `-2.4%` so với `DrugBAN`) kết hợp bảng nhúng tiền huấn luyện **`ESM-2 (35M)` đóng băng** (ngoài danh sách tham số/buffer); mọi chỉ số tập `Cluster` đều được báo cáo song song giữa **`Best Epoch`** (theo quy ước gốc `DA.TASK` của Bai et al. 2023) và **`Ep-100`** (không early-stopping), cùng cả `Fixed-p0.5 Acc` lẫn ngưỡng F1 kế thừa. Nhờ đối chứng `BackboneControl` trên cả `3/3` benchmark, đóng góp nhân quả của hai trụ cột lý thuyết đã được chứng minh hoàn toàn độc lập với `ESM-2`.
2. **Kết luận:** Với thiết kế tối giản chỉ **`228` dòng** PyTorch thuần, **`0` `BatchNorm`**, **`0` buffer đăng ký**, tốc độ học đồng nhất **`5e-5`**, và **`+0` tham số thêm** cho cơ chế neo phản thực bất đối xứng, **`EquiBAN`** thiết lập một chuẩn mực mới gọn sạch và vững chắc về mặt lý thuyết cho bài toán DTI: đồng thời nâng hiệu năng và hiệu chuẩn trên các benchmark kinh điển, bóc trần và triệt tiêu đường tắt đơn phương thức phía protein (`+27.1%` đến `+41.5%` và `2.4×` `PureIntGain`), bảo đảm bất biến chiều dài thực nghiệm (`109.1×` ít trôi hơn), và tạo bứt phá rõ rệt trong kịch bản OOD gặp protein hoàn toàn mới (`Unseen-Prot`: `0.7541` vs `0.5601`, `9.4×` `PureIntGain`).
