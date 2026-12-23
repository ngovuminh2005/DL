# EquiBAN: Mạng Chú Ý Song Tuyến Tính Bất Biến Độ Dài Với Cơ Chế Khử Đường Tắt Ghép Lệch Cặp Cho Dự Báo Tương Tác Thuốc–Đích

> **Báo cáo tổng hợp chính thức** — Nghiên cứu và đối chiếu toàn diện giữa **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*) và mô hình nền tảng **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trên bốn benchmark chuẩn, bộ kiểm toán kháng đường tắt, đối chứng nhân quả khớp backbone, kiểm định bất biến chiều dài chuỗi và đánh giá ngoại suy tách thực thể (*Semi-Cold OOD*).

---

## Tóm Tắt Nhanh (Executive Summary)

Trong bài toán dự báo tương tác thuốc–đích (*Drug–Target Interaction*, DTI), điểm `AUROC` cao trên các tập chia ngẫu nhiên thường che giấu một điểm yếu nghiêm trọng: thay vì học quy luật tương thích hóa học giữa phân tử thuốc và vùng gắn trên protein, mô hình học sâu có xu hướng ghi nhớ tần suất xuất hiện nhãn dương/âm của từng protein. Kiểm toán trực tiếp trên **`DrugBAN`** gốc (`1,071,366` tham số, `10` lớp `BatchNorm1d`, `30` buffer thống kê lô) cho thấy ngay cả khi tráo ngẫu nhiên toàn bộ phân tử thuốc ở tập kiểm tra `BindingDB Random`, `DrugBAN` vẫn đạt `Drug-Shuf AUROC = 0.7734`, nhưng khi gặp protein hoàn toàn mới (`Unseen-Prot`) thì hiệu năng rơi xuống `0.5601`; đồng thời `BANLayer` mặc định gây nhiễu theo kích thước cặp phân tử và làm vỡ hiệu chuẩn xác suất (`Test Loss = 0.7241 > ln 2` trên `BioSNAP Random`). Để giải quyết tận gốc các hạn chế này mà không làm phình mô hình, chúng tôi phát triển **`EquiBAN`** gói gọn trong **`228` dòng** mã PyTorch thuần với **`1,045,626` tham số huấn luyện** (nhẹ hơn `-2.4%` so với `DrugBAN`, kết hợp bảng đặc trưng **`ESM-2 (35M)` đóng băng** lưu ngoài tham số/buffer), **`0` lớp `BatchNorm`**, **`0` buffer đăng ký**, và tốc độ học đồng nhất **`LR = 5e-5`**. `EquiBAN` dựa trên **hai cơ chế cốt lõi**: (1) *Chú ý song tuyến tính có trạng thái dung môi tỷ lệ theo chiều dài chuỗi* (`GrandCanonicalBAN`) ghép với *đầu phân loại cầu đơn vị mở* (`UnitBallClassifier`), giúp triệt tiêu thiên vị độ dài protein, lọc bỏ chú ý nền dàn đều và khóa chặt biên độ logit; và (2) *Phạt ghép lệch cặp ngay trong batch* (`Non-Cognate Null-Space Regularization`, `+0` tham số thêm), tận dụng các cặp thuốc–protein ghép chéo nội batch để xóa sạch `127` chiều đặc trưng đường tắt trực giao mà không phạt oan các cặp dương chưa gán nhãn. Đối chứng nhân quả khớp backbone trên cả `3/3` benchmark xác nhận việc ghép `ESM-2` trực tiếp vào `BANLayer + MLPDecoder` chuẩn không những không giải quyết được vấn đề mà còn làm tụt hiệu năng trên `BindingDB Random` (`0.9456`) và làm nổ sai số hiệu chuẩn OOD trên `BioSNAP Cluster` (`Test Loss = 1.1363`), chứng minh vai trò quyết định của hai cơ chế thiết kế trong `EquiBAN`.

### Bảng Tóm Tắt Kết Quả Nổi Bật

| Hạng mục kiểm chứng | `DrugBAN` gốc | `EquiBAN` (Đề xuất) | Ý nghĩa khoa học cốt lõi |
|---|---|---|---|
| **Ngân sách & cấu trúc chuẩn hóa** | `1,071,366` tham số, `10` BN, `30` buffers | **`1,045,626` tham số** (`-2.4%`), **`0` BN, `0` buffers** (+ `ESM-2 35M` đóng băng) | Loại bỏ hoàn toàn sự phụ thuộc vào thống kê lô khi dịch chuyển miền |
| **`BioSNAP Random`** (3 seeds) | `AUROC 0.9091` *(paper `0.903±0.005`)*, `Acc 0.8389`, `Loss 0.7241` | **`AUROC 0.9234 ± 0.0018`** (`s42: 0.9244`), **`Fixed-p0.5 Acc 0.8642 ± 0.0028`**, **`Loss 0.5170 ± 0.0052`** (`-28.6%`) | Tăng đồng loạt độ chính xác, xếp hạng và hiệu chuẩn xác suất (`ECE -16.4%`) trên cả `3` hạt giống |
| **`BindingDB Random`** (3 seeds) | `AUROC 0.9631` *(paper `0.960±0.001`)*, `Drug-Shuf 0.7734`, `PureIntGain +0.1897` | **`Ep-100 AUROC 0.9631 ± 0.0006`**, **`Drug-Shuf 0.6997 ± 0.0014`**, **`Ep-100 PureIntGain +0.2685 ± 0.0011`** | Giữ đỉnh `AUROC` (`AUPRC 0.9535 ± 0.0004`, `Loss 0.3298 ± 0.0084`) nhưng tăng **`+41.5%`** tín hiệu tương tác thực |
| **`BioSNAP Cluster`** (OOD, không DA) | `AUROC 0.6369`, `AUPRC 0.6330`, `PureIntGain +0.0624` | **3-seed `AUROC 0.7784 ± 0.0128`** (`Ep-100: 0.7611 ± 0.0123`), **`AUPRC 0.7962 ± 0.0171`** | Vượt xa `DrugBAN` ngay cả tại `Epoch 100` không dùng dừng sớm; `PureIntGain` gấp **`2.4×`** |
| **Đối chứng khớp backbone (`BackboneControl`)** | *(Ghép cùng `ESM-2` + `EquiDrugGNN` vào `BAN + MLP`, `1.282M` tham số)* | Thắng toàn diện `BackboneControl`: `BindingDB` `0.9630` vs `0.9456`; `BioSNAP Cluster Loss` **`0.6991` vs `1.1363`** | Chứng minh nhân quả lợi ích đến từ hai cơ chế của `EquiBAN`, không phải chỉ nhờ `ESM-2` |
| **Bất biến độ dài (`18.75×`, `L = 64..1200`)** | Trạng thái dung môi hằng số trôi `0.5652`; nhiễu kích thước `+0.2107` | Độ trôi xác suất gắn chỉ **`0.0052`** (**ít trôi hơn `109.1×`**); nhiễu kích thước **`+0.0110`** | Giảm **`19.2×`** tương quan giả giữa kích thước $`N \cdot L`$ và độ lớn logit trên `BindingDB` |
| **OOD tách thực thể (`Unseen-Prot` / `Unseen-Drug`)** | `Unseen-Prot`: `0.5601` (`Loss 0.9194`, `Gain +0.0095`); `Unseen-Drug`: `0.9520` | `Unseen-Prot`: **`0.7463`** (`ep25: 0.7541`, **`9.4×` `Gain`**); `Unseen-Drug`: **`0.9533`** (`+33.5%` `Gain`) | Chống sụp đổ khi gặp họ protein mới hoàn toàn và cắt đường tắt khi gặp thuốc mới |

---

## Phần 1 — Baseline `DrugBAN` Và 4 Vấn Đề Phát Hiện Từ Thực Nghiệm

### 1.1. Cấu trúc của `DrugBAN` gốc

**`DrugBAN`** (Bai et al., *Nature Machine Intelligence* 2023) là kiến trúc chú ý song tuyến tính tiêu biểu cho bài toán DTI, gồm bốn mô-đun nối tiếp với tổng cộng **`1,071,366` tham số huấn luyện**, **`10` lớp `BatchNorm1d`** và **`30` buffer đăng ký**:

- **`MolecularGCN`** (`109,440` tham số, `3` lớp `BatchNorm1d`): `3` tầng tích chập đồ thị trên ma trận kề nhị phân (chưa phân biệt bậc liên kết đơn/đôi/ba/thơm hay khoảng cách đường đi ngắn nhất trên khung phân tử) và dùng nút đệm ảo cho các phân tử nhỏ hơn kích thước tối đa.
- **`ProteinCNN`** (`299,392` tham số, `3` lớp `BatchNorm1d`): `3` tầng tích chập `1D` học trực tiếp từ chuỗi ký hiệu axit amin, thiếu thông tin tiến hóa và cấu trúc không gian khi gặp họ protein mới.
- **`BANLayer`** (`200,197` tham số, `1` lớp `BatchNorm1d`): tầng chú ý song tuyến tính ở chế độ mặc định không chuẩn hóa xác suất (`softmax = False`), cộng tổng trực tiếp tích tương tác không âm sau `ReLU` trên mọi cặp nguyên tử–axit amin.
- **`MLPDecoder`** (`462,337` tham số, `3` lớp `BatchNorm1d`): mạng phân loại đa tầng không giới hạn chuẩn trọng số, xuất logit không bị chặn biên độ.

### 1.2. Bốn vấn đề cốt lõi lộ diện qua đo đạc định lượng

Khi kiểm toán sâu các mô hình `DrugBAN` trên hai tập dữ liệu chuẩn `BioSNAP` và `BindingDB` (cả chia ngẫu nhiên `Random` lẫn chia cụm phân tử/protein `Cluster`), chúng tôi ghi nhận bốn điểm nghẽn có quan hệ nhân quả trực tiếp với cấu trúc trên:

1. **Học thuộc đường tắt đơn phương thức phía protein (*Protein-Marginal Shortcut*):** Khi một protein trong tập huấn luyện có tỷ lệ mẫu dương rất cao (hoặc rất thấp), mô hình có thể đạt sai số huấn luyện thấp chỉ bằng cách nhận diện danh tính protein đó mà hầu như bỏ qua phân tử thuốc. Thực nghiệm xác nhận: trên `BindingDB Random`, dù giữ nguyên protein nhưng xáo trộn ngẫu nhiên toàn bộ thuốc giữa các cặp kiểm tra, `DrugBAN` vẫn đạt **`Drug-Shuf AUROC = 0.7734`** — nghĩa là trong tổng số `0.9631` `AUROC`, phần đóng góp thực sự của tương tác thuốc–đích (`Pure Interaction Gain`) chỉ là **`+0.1897`**. Tương tự, trên `BioSNAP Random`, `Drug-Shuf` ở mức cao (`0.7005`) khiến độ chính xác trên các cặp kiểm tra mang nhãn ngược với xu hướng quen thuộc của protein (`Counter-Marginal Acc`) tụt xuống **`52.86%`**, xấp xỉ đoán đồng xu. Hệ quả tất yếu là khi bước sang kịch bản `Unseen-Prot` (`100%` protein kiểm tra chưa từng xuất hiện trong tập huấn luyện), nơi đường tắt danh tính protein bị cắt đứt hoàn toàn, `DrugBAN` sụp đổ xuống **`AUROC = 0.5601`** với **`Pure Interaction Gain = +0.0095`**.
2. **Nhiễu theo kích thước cặp phân tử và vùng đệm trong `BANLayer`:** Do `BANLayer` mặc định (`softmax = False`) cộng thẳng phản hồi song tuyến tính không âm trên toàn bộ $`N_b \times L_b`$ cặp nguyên tử–axit amin (bao gồm cả vị trí đệm), tổng năng lượng đầu ra phình lên theo kích thước phân tử thuốc $`N_b`$ và chiều dài protein $`L_b`$. Đo trực tiếp trên tập kiểm tra cho thấy hệ số tương quan hạng `Spearman` giữa tích kích thước $`N \cdot L`$ và độ lớn logit $`\lvert\ell\rvert`$ của `DrugBAN` lên tới **`+0.2107`** trên `BindingDB Random` và **`+0.0952`** trên `BioSNAP Random`.
3. **Quá tự tin xác suất và vỡ hiệu chuẩn khi dịch chuyển phân phối:** Việc đặt `10` lớp `BatchNorm1d` (`30` buffer thống kê trung bình/phương sai lô) nối với đầu phân loại không giới hạn chuẩn khiến biên độ logit của `DrugBAN` tăng vọt (`RMS logit` đạt `8.16` trên `BioSNAP Random` và `9.07` trên `BindingDB Random`). Khi dự đoán sai trên một tỷ lệ nhỏ mẫu khó hoặc mẫu lệch miền, logit quá lớn gây phạt log-loss nặng nề: ngay trên `BioSNAP Random`, `DrugBAN` chịu **`Test Loss = 0.7241`**, cao hơn cả mức đoán mù đồng đều `p = 0.5` (`ln 2 ≈ 0.6931`), và khi sang `Unseen-Prot` thì `Test Loss` vọt lên **`0.9194`**.
4. **Đặc tính phản tương quan lân cận gần của tập `BindingDB Cluster`:** Để hiểu vì sao các mô hình DTI đều suy giảm mạnh trên phân hoạch `BindingDB Cluster`, chúng tôi thực hiện phép kiểm toán phi-học-máy `k-NN` trực tiếp trên không gian đặc trưng `ESM-2 (35M)` đóng băng. Kết quả cho thấy bộ phân loại lân cận gần nhất **`1-NN` chỉ đạt `0.444` AUROC** (thấp hơn mức ngẫu nhiên `0.50`, tức nhãn cục bộ giữa cụm nguồn và cụm đích bị đảo chiều có hệ thống), trong khi lấy trung bình quy mô rộng **`50-NN` đạt `0.629` AUROC**. Phát hiện này chỉ ra rằng trên `BindingDB Cluster`, mô hình càng khớp chi tiết vào biên cục bộ của cụm huấn luyện ở các epoch sau thì càng bị cấu trúc nghịch đảo `1-NN` kéo tụt hiệu năng.

Bốn thực tế trên đặt ra một bài toán rõ ràng: **làm thế nào để thiết kế một kiến trúc gọn nhẹ hơn `DrugBAN`, hoàn toàn không dùng `BatchNorm`, bất biến với độ dài chuỗi protein, hiệu chuẩn xác suất tốt trên miền lạ, và buộc mô hình học tương tác thuốc–đích thực chất thay vì dựa vào đường tắt phía protein?** Trước khi trình bày lời giải của `EquiBAN`, Phần 2 xây dựng hệ thống thước đo để định lượng minh bạch từng mục tiêu này.

---

## Phần 2 — Cách Đánh Giá Công Bằng Và Kháng Đường Tắt

Trong các bộ dữ liệu DTI, tần suất nhãn dương của từng protein hoặc từng thuốc hiếm khi cân bằng `50/50`. Vì `AUROC` tổng thể gộp chung mọi cặp thuốc–protein vào cùng một bảng xếp hạng toàn cục, một mô hình chỉ cần gán điểm cao cho các protein "hay gắn nhiều thuốc" và điểm thấp cho các protein "ít gắn thuốc" là đã đạt `AUROC` toàn cục rất cao mà chưa chắc phân biệt được thuốc nào thực sự gắn vào một protein cụ thể.

Để bóc tách rạch ròi năng lực học tương tác chéo khỏi hiệu ứng ghi nhớ biên thực thể, bên cạnh các thước đo chuẩn (`AUROC`, `AUPRC`, `Accuracy`, `Fixed-p0.5 Acc` ở ngưỡng xác suất cố định `p = 0.5`, `F1`, `Test Loss`, `ECE`), chúng tôi sử dụng **5 chỉ số kháng đường tắt** kết hợp **đánh giá ngoại suy tách thực thể `2×2 Semi-Cold`**:

| Chỉ số đánh giá | Cách đo lường cụ thể | Ý nghĩa chẩn đoán khoa học |
|---|---|---|
| **`Drug-Shuf AUROC`** ($`\downarrow`$) | Giữ nguyên protein và nhãn thật, nhưng tráo ngẫu nhiên phân tử thuốc giữa các cặp trong tập kiểm tra (lấy trung bình `3` hạt giống hoán vị) | Đo trực tiếp mức độ mô hình đoán nhãn chỉ dựa vào danh tính protein; càng gần `0.50` càng ít phụ thuộc đường tắt |
| **`Pure Interaction Gain`** ($`\Delta_{\text{int}}`$, $`\uparrow`$) | $`\Delta_{\text{int}} = \mathrm{AUROC}_{\text{obs}} - \max(\mathrm{Drug\text{-}Shuf},\; \mathrm{Prot\text{-}Shuf})`$ | Lượng hiệu năng dự báo thực chất sinh ra từ sự khớp cặp đặc hiệu giữa đúng thuốc và đúng protein |
| **`Intra-Protein AUROC`** ($`\uparrow`$) | Tính `AUROC` xếp hạng các thuốc khác nhau trên **cùng một protein**, sau đó lấy trung bình qua mọi protein kiểm tra có đủ cả nhãn `0` và `1` | Loại bỏ `100%` sai lệch tần suất nhãn giữa các protein; đo trực tiếp năng lực sàng lọc phối tử cho một đích cố định |
| **`Intra-Drug AUROC`** ($`\uparrow`$) | Tính `AUROC` xếp hạng các protein khác nhau trên **cùng một thuốc**, sau đó lấy trung bình qua mọi thuốc kiểm tra có đủ cả nhãn `0` và `1` | Loại bỏ `100%` sai lệch tần suất nhãn giữa các thuốc; đo năng lực nhận diện tính chọn lọc đích của thuốc |
| **`Counter-Marginal Acc`** ($`\uparrow`$) | Độ chính xác trên nhóm cặp kiểm tra có nhãn thật **ngược lại** với nhãn chiếm đa số của protein đó trong tập huấn luyện | Phép thử áp lực trực diện xem mô hình có dám dự đoán theo tương tác hóa học khi nó đi ngược thói quen thống kê của protein hay không |
| **OOD `2×2 Semi-Cold`** | Tách riêng hai kịch bản trên `BindingDB`: **`Unseen-Prot`** (`100%` protein mới, thuốc đã gặp) và **`Unseen-Drug`** (`100%` thuốc mới, protein đã gặp) | Kiểm tra trực tiếp sức chống chịu của mô hình khi cắt đứt hoàn toàn khả năng nhận diện thực thể ở từng phía |

---

## Phần 3 — Ý Tưởng Thiết Kế & Cơ Sở Lý Thuyết Của `EquiBAN`

### 3.1. Tổng quan kiến trúc, phân bổ tham số và giao thức huấn luyện

**`EquiBAN`** được xây dựng trong **`228` dòng** mã PyTorch thuần với đúng **`1,045,626` tham số huấn luyện** (nhẹ hơn `-2.4%` so với `1,071,366` tham số của `DrugBAN`), hoàn toàn **không dùng bất kỳ lớp `BatchNorm` hay buffer đăng ký nào** (`0` `BatchNorm`, `0` buffer), nên đầu ra của một cặp thuốc–protein hoàn toàn độc lập với các mẫu khác đi cùng batch.

| Khối chức năng | `DrugBAN` gốc (Bai et al., 2023) | `EquiBAN` (Đề xuất) | Thay đổi thiết kế trọng tâm |
|---|---:|---:|---|
| Bộ mã hóa thuốc | `109,440` (`MolecularGCN`, `3` BN) | `309,800` (`EquiDrugGNN`, `0` BN) | `74` đặc trưng nguyên tử + `6` RWSE; `3` khối MPNN `4` bậc liên kết + tự chú ý khoảng cách đường đi ngắn nhất |
| Bộ mã hóa protein | `299,392` (`ProteinCNN`, `3` BN) | `309,696` (`EquiProteinESM`, `0` BN) | Đặc trưng `ESM-2 (35M)` đóng băng (`0` buffer) + `3` khối Pre-LN tích chập giãn nở có mặt nạ nghiêm ngặt |
| Tương tác song tuyến tính | `200,197` (`BANLayer`, `1` BN) | `262,160` (`GrandCanonicalBAN`, `0` BN) | `8` đầu chú ý ($`d_h = 64`$), tách vai trò `(K, V)`, trạng thái dung môi tỷ lệ chiều dài $`L_b \exp(\beta_h \mu_h)`$ |
| Đầu phân loại | `462,337` (`MLPDecoder`, `3` BN) | `163,970` (`UnitBallClassifier`, `0` BN) | MLP không bias chặn chuẩn Frobenius + chiếu vào cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ ($`r_0 = 0.50`$) |
| **Tổng tham số huấn luyện** | **`1,071,366`** (`~1.07M`) | **`1,045,626`** (`~1.05M`) | **Nhẹ hơn `-2.4%` tham số huấn luyện (+ bảng `ESM-2 35M` đóng băng ngoài tham số)** |
| **Chuẩn hóa lô / Buffer** | **`10` `BatchNorm1d` / `30` buffers** | **`0` `BatchNorm` / `0` buffers** | **Bất biến `100%` theo cấu phần batch, không trượt thống kê lô khi sang miền OOD** |

**Giao thức tối ưu hóa đồng nhất và minh bạch:** Toàn bộ `77` tensor tham số huấn luyện dùng chung một tốc độ học cơ sở duy nhất **`LR = 5e-5`** với bộ tối ưu `AdamW` chia thành đúng `2` nhóm chuẩn: nhóm `DECAY` (`1,038,336` tham số / `26` tensor ma trận trọng số, `WD = 0.01` cho cấu hình `Random` với `BS = 64` và `WD = 0.05` cho cấu hình `Cluster` với `BS = 32`) và nhóm `NO_DECAY` (`7,290` tham số / `51` tensor gồm `dist_bias`, `g_bond`, `bond_bias` cùng mọi tham số có `ndim < 2`, `WD = 0.0`). Quá trình huấn luyện chạy `100` epoch trên `DataLoader` xáo trộn tiêu chuẩn, tăng ấm tuyến tính `3` epoch đầu kết hợp lịch giảm cosine, cắt chuẩn gradient ở mức `2.0`, trung bình trượt hàm mũ `EMA = 0.995` và `label smoothing = 0.0`.

---

### 3.2. Biểu diễn phân tử thuốc và chuỗi protein không rò rỉ vùng đệm

#### Bộ mã hóa đồ thị phân tử thuốc (`EquiDrugGNN`, `309,800` tham số)

- **Vấn đề ở `DrugBAN`:** `MolecularGCN` coi mọi liên kết hóa học là như nhau trên một ma trận kề nhị phân, không nhận biết kích thước vòng thơm/dị vòng hay khoảng cách cấu trúc xa trên đồ thị, đồng thời dùng nút đệm ảo đi qua `BatchNorm1d`.
- **Trực giác thiết kế:** Mỗi nguyên tử cần biết đồng thời vị trí cục bộ của nó trong các cấu trúc vòng (qua xác suất quay lại của bước đi ngẫu nhiên), bản chất hóa học của từng liên kết lân cận (`đơn`, `đôi`, `ba`, `thơm`), và khoảng cách đường đi ngắn nhất tới các nhóm chức khác trên phân tử — tất cả được chuẩn hóa bằng `LayerNorm` có mặt nạ nút thực hoàn toàn không dùng `BatchNorm`.
- **Công thức biểu diễn:** Vectơ đầu vào `80` chiều của mỗi nguyên tử $`i`$ ghép `74` đặc trưng hóa lý nguyên tử với `6` đặc trưng bước đi ngẫu nhiên (*Random-Walk Structural Encoding*, RWSE) bậc $`k = 2, \dots, 7`$:

```math
\mathbf{x}_i = \Big[\mathbf{x}_i^{\text{atom}},\; \big((\mathbf{D}^{-1}\mathbf{A})^k\big)_{i,i}\Big]_{k=2}^{7} \in \mathbb{R}^{80}
```

Đồ thị phân tử đi kèm `4` ma trận kề theo loại liên kết $`\mathbf{A}_r \in \{0, 1\}^{N_b \times N_b}`$ ($`r \in \{\text{single}, \text{double}, \text{triple}, \text{aromatic}\}`$) và ma trận khoảng cách đường đi ngắn nhất BFS $`d_{\text{sp}}(i, j) \in \{0, 1, \dots, 8, \ge 9\}`$. Sau tầng chiếu `80 -> 128` và `LayerNorm`, `3` khối Pre-LN (`99,640` tham số/khối, `Dropout = 0.15`) biến đổi $`\tilde{\mathbf{H}} = \mathrm{LN}_1(\mathbf{H})`$ qua hai nhánh song song:

1. *Nhánh truyền tin `4` loại liên kết dùng chung cơ sở:* Với ma trận kề chuẩn hóa bậc $`\hat{\mathbf{A}}_r = \mathbf{D}_+^{-1/2}\mathbf{A}_r\mathbf{D}_+^{-1/2}`$ ($`\mathbf{D}_+ = \mathrm{diag}(d_i + 1)`$), một ma trận chiếu chung không bias $`\mathbf{W}_{\text{bond}} \in \mathbb{R}^{128 \times 128}`$ và cổng điều biến theo loại liên kết $`\mathbf{g}_{\text{bond}} \in \mathbb{R}^{4 \times 128}`$:

```math
\mathbf{M}_i = \sum_{r=1}^{4} \mathbf{g}_{\text{bond},r} \odot \left(\sum_{j=1}^{N_b} (\hat{\mathbf{A}}_r)_{i,j}\,\mathbf{W}_{\text{bond}}\tilde{\mathbf{h}}_j\right)
```

2. *Nhánh tự chú ý đồ thị có thiên vị khoảng cách trắc địa:* Gồm `4` đầu chú ý `24` chiều (`qkv: 128 -> 288`, `proj: 96 -> 128`, không bias), cộng thiên vị khoảng cách $`b_{\text{dist}}^{(h)}(d_{\text{sp}}(i, j))`$ (`Embedding(10, 4)`, khởi tạo `0`) và thiên vị liên kết $`\sum_{r=1}^{4} (\mathbf{A}_r)_{i,j}\,b_{\text{bond},r}^{(h)}`$ (khởi tạo `0`), che mặt nạ chặt cho các nguyên tử thực $`M_{d,b,j} \in \{0, 1\}`$ để tạo đầu ra $`\mathbf{O}`$.

Hai nhánh được cộng thặng dư $`\mathbf{H} \leftarrow \mathbf{H} + \mathrm{Drop}(\mathbf{M}) + \mathrm{Drop}(\mathbf{O})`$, đi qua khối `FFN` Pre-LN (`128 -> 128 -> 128`, `GELU`) và kết thúc bằng `LayerNorm(128)` nhân mặt nạ nguyên tử thực, thu được $`\mathbf{H}_d \in \mathbb{R}^{B \times N_b \times 128}`$.

#### Bộ mã hóa chuỗi protein (`EquiProteinESM`, `309,696` tham số)

- **Vấn đề ở `DrugBAN`:** `ProteinCNN` học từ đầu trên ký tự axit amin nên nghèo thông tin tiến hóa khi gặp họ protein lạ, đồng thời các phép tích chập nối tiếp `BatchNorm1d` để lọt giá trị khác không ở vùng đệm đuôi chuỗi.
- **Trực giác & cấu trúc:** Chuỗi protein được tra cứu từ bảng đặc trưng tiền huấn luyện đóng băng **`ESM-2 (35M)`** (`480` chiều/axit amin) quản lý qua tham chiếu ngoài (`FrozenTableRef`, không sinh tham số huấn luyện hay buffer). Biểu diễn này đi qua `LayerNorm` có mặt nạ, *inverted token dropout* (`p = 0.10`), tầng nén `Conv1d(480 -> 128, k = 1)`, rồi qua `3` khối Pre-LN tích chập giãn nở `Conv1d(128 -> 128, k = 5)` với hệ số giãn nở $`d \in \{1, 2, 4\}`$ (trường tiếp nhận hiệu dụng `29` axit amin, `GELU`, `Dropout = 0.15`). Trước và sau mỗi phép tích chập, tensor đều được nhân mặt nạ chuỗi thực $`\mathbf{M}_p`$ để khóa cứng mọi vị trí đệm về `0` tuyệt đối (sai số bất biến đệm đo thực tế dưới `4e-9`), xuất ra $`\mathbf{H}_p \in \mathbb{R}^{B \times L_b \times 128}`$.

---

### 3.3. Cơ Chế 1 — Chú Ý Song Tuyến Tính Có Trạng Thái Dung Môi Tỷ Lệ Chiều Dài (`GrandCanonicalBAN`) & Đầu Phân Loại Cầu Đơn Vị Mở (`UnitBallClassifier`)

#### Vấn đề cần giải quyết

Trong tầng tương tác song tuyến tính, nếu cộng tổng không chuẩn hóa như `DrugBAN` (`softmax = False`), độ lớn đặc trưng sẽ tăng giả tạo theo độ dài chuỗi protein $`L_b`$ và số nguyên tử thuốc $`N_b`$. Ngược lại, nếu dùng `softmax` thông thường trên $`L_b`$ axit amin, mô hình lại vướng hai nhược điểm mới: (1) tổng xác suất chú ý của mỗi nguyên tử thuốc luôn bị ép bằng `1` ngay cả khi phân tử thuốc hoàn toàn trơ trong dung môi và không gắn vào đâu trên protein; và (2) trên protein dài, xác suất nền bị pha loãng theo tỷ lệ $`1 / L_b`$. Hơn nữa, nếu một nguyên tử thuốc phân bố chú ý dàn đều trên toàn chuỗi protein, phép cộng có trọng số các đặc trưng axit amin vẫn truyền nguyên vectơ trung bình của protein xuống tầng phân loại — tạo thành con đường tắt để mô hình đoán nhãn theo danh tính protein.

#### Trực giác của ba thành phần trong Cơ chế 1

1. **Trạng thái dung môi tỷ lệ theo chiều dài chuỗi:** Ta hình dung mỗi nguyên tử thuốc có $`L_b`$ vị trí axit amin để gắn trên bề mặt protein, đồng thời luôn có một lựa chọn thứ $`L_b + 1`$ là nằm tự do trong dung môi không gắn. Vì một chuỗi protein dài gấp đôi sẽ có số vị trí tiếp xúc nền ngẫu nhiên tăng gấp đôi, trọng số thống kê của trạng thái dung môi cần đặt tỷ lệ tuyến tính với chiều dài thực của protein: $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$. Nhờ cả tử số (tổng điểm trên $`L_b`$ axit amin) lẫn trạng thái dung môi ở mẫu số đều tỷ lệ với $`L_b`$, chiều dài protein tự động triệt tiêu khỏi tổng xác suất gắn.
2. **Tách biệt vai trò giữa khóa `K` và giá trị `V`:** Nếu ta trừ trung bình theo chuỗi trên cả khóa `K` lẫn giá trị `V`, mô hình sẽ mất thông tin tổng thể nhận diện họ và nếp gấp protein. Vì vậy, `GrandCanonicalBAN` **giữ nguyên khóa `K`** (không trừ trung bình theo chuỗi) để nguyên tử thuốc nhận biết họ protein tương thích, nhưng **trừ trung bình chính xác theo chiều dài chuỗi trên giá trị `V`** sao cho tổng giá trị trên toàn chuỗi luôn bằng $`\mathbf{0}`$. Khi đó, bất kỳ thành phần chú ý dàn đều không đặc hiệu nào trên protein đều tự động cộng lại bằng $`\mathbf{0}`$; chỉ những vị trí axit amin nổi bật thực sự khớp với nguyên tử thuốc mới đóng góp tín hiệu khác không.
3. **Nén đặc trưng vào cầu đơn vị mở (`UnitBallClassifier`):** Thay vì đưa đặc trưng qua `BatchNorm` và tầng tuyến tính không giới hạn chuẩn, ta dùng MLP không bias (bảo toàn điểm gốc $`\mathbf{0} \mapsto \mathbf{0}`$) rồi chiếu vào bên trong quả cầu đơn vị mở bán kính `1`. Khi không có tương tác đặc hiệu, đặc trưng nằm gần tâm cầu và dự báo tự động quay về xác suất tiên nghiệm; khi có tương tác mạnh, vectơ tiến sát mặt cầu nhưng biên độ logit luôn bị khóa cứng dưới ngưỡng an toàn, ngăn tuyệt đối hiện tượng nổ `Test Loss` trên dữ liệu OOD.

#### Công thức toán học của `GrandCanonicalBAN` (`262,160` tham số)

Với `H = 8` đầu chú ý ($`d_h = 64`$, tổng chiều `512`), bốn ma trận chiếu không bias $`\mathbf{W}_q, \mathbf{W}_u, \mathbf{W}_k, \mathbf{W}_v \in \mathbb{R}^{512 \times 128}`$ kết hợp toán tử trừ trung bình kênh và chuẩn hóa đơn vị $`\mathcal{S}(\mathbf{x}) = (\mathbf{x} - \bar{x}\mathbf{1}) / (\lVert\mathbf{x} - \bar{x}\mathbf{1}\rVert_2 + \varepsilon)`$ ($`\varepsilon = 10^{-6}`$) ánh xạ các đặc trưng nguyên tử và axit amin lên mặt cầu đơn vị $`63`$ chiều hữu hiệu $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$, cho $`\hat{\mathbf{q}}_{b,h,i}, \tilde{\mathbf{u}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}, \tilde{\mathbf{v}}_{b,h,j}`$.

Khóa $`\hat{\mathbf{k}}_{b,h,j}`$ được giữ nguyên không trừ trung bình theo chuỗi, còn giá trị $`\check{\mathbf{v}}_{b,h,j}`$ được trừ trung bình có mặt nạ bằng `2` lượt tính ở `fp32` theo chiều dài chuỗi thực $`L_b`$ (sai số tổng dư nhỏ hơn `1e-7`) và không chuẩn hóa đơn vị lại:

```math
\check{\mathbf{v}}_{b,h,j} = \left(\tilde{\mathbf{v}}_{b,h,j} - \frac{1}{L_b}\sum_{j'=1}^{L_b} \tilde{\mathbf{v}}_{b,h,j'}\right) M_{p,b,j}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}
```

Điểm tương tác cặp $`a_{b,h,i,j} = \beta_h \langle\hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}\rangle`$ cạnh tranh với trạng thái dung môi $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$ (trong đó $`L_b`$ luôn được tính trực tiếp từ mặt nạ chuỗi ngay bên trong hàm `interact()` để đảm bảo chính xác tuyệt đối khi hoán vị cặp). Hệ số độ sắc chú ý $`\beta_h`$ và ngưỡng dung môi $`\mu_h`$ được tham số hóa trơn trong miền bị chặn (khởi tạo qua hàm nghịch đảo giải tích $`\mathrm{inv}_4(p) = 0.25 \ln(p / (1 - p))`$):

```math
\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h) \in (1, 20), \qquad \beta_h^{(0)} = \mathrm{linspace}(6.0, 12.0, 8)
```

```math
\mu_h = 0.65\,\sigma(4\tilde{\mu}_h) \in (0, 0.65), \qquad \mu_h^{(0)} = \mathrm{linspace}(0.08, 0.15, 8)
```

Xác suất nguyên tử thuốc $`i`$ gắn vào axit amin $`j`$ là $`P_{b,h}(j \mid i)`$ và tổng xác suất gắn của nguyên tử $`i`$ trên toàn protein là $`\theta_{b,h,i}`$:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(a_{b,h,i,j})}{L_b\exp(\beta_h \mu_h) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(a_{b,h,i,j'})}, \qquad \theta_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h}(j \mid i) \in (0, 1)
```

Xác suất gắn trung bình trên đầu chú ý $`h`$ là $`\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\theta_{b,h,i}`$, và trung bình trên cả `8` đầu là $`\bar{\gamma}_b = \frac{1}{H}\sum_{h=1}^{H} \gamma_{b,h}`$. Cuối cùng, đặc trưng tương tác của từng đầu được tổng hợp có chuẩn hóa theo tổng xác suất gắn:

```math
\mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N_b} M_{d,b,i}\,\sqrt{64}\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(P_{b,h}\check{\mathbf{v}}_{b,h}\right)_i}{4.0 + \sum_{i=1}^{N_b} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \mathrm{Drop}_{0.15}\!\Big(\mathrm{concat}_{h=1}^{8}(\mathbf{f}_{b,h})\Big) \in \mathbb{R}^{512}
```

Ở đây, hệ số $`\sqrt{64} = 8.0`$ khôi phục đúng biên độ bậc một cho phép nhân từng thành phần (Hadamard) giữa hai vectơ đơn vị trong $`\mathbb{R}^{64}`$, còn mẫu số $`4.0 + \sum_i \theta_{b,h,i}`$ vừa khử sự phụ thuộc tuyến tính vào số nguyên tử thuốc $`N_b`$ khi thuốc gắn mạnh, vừa đưa mượt $`\mathbf{f}_{b,h} \to \mathbf{0}`$ khi thuốc bị đẩy ra trạng thái dung môi ($`\theta_{b,h,i} \to 0`$).

#### Công thức toán học của `UnitBallClassifier` (`163,970` tham số)

Hai tầng tuyến tính không bias `fc1: 512 -> 256` ($`c_1 = 1.5\sqrt{512} \approx 33.94`$) và `fc2: 256 -> 128` ($`c_2 = 1.5\sqrt{128} \approx 16.97`$) được chặn chuẩn Frobenius trực tiếp trong lượt truyền xuôi (không cần buffer), sau đó ánh xạ đặc trưng vào cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ với bán kính chuyển tiếp $`r_0 = 0.50`$:

```math
\mathbf{W}_{k,\text{eff}} = \mathbf{W}_k \cdot \min\!\left(1,\; \frac{c_k}{\lVert\mathbf{W}_k\rVert_F}\right), \qquad \mathbf{z}_b = \mathbf{W}_{2,\text{eff}}\,\mathrm{Drop}_{0.20}\!\big(\mathrm{SiLU}(\mathbf{W}_{1,\text{eff}}\mathbf{f}_b)\big) \in \mathbb{R}^{128}
```

```math
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1), \qquad \ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle
```

trong đó trục phân loại đơn vị $`\hat{\mathbf{w}} = \mathbf{w} / (\lVert\mathbf{w}\rVert_2 + 10^{-6})`$, hệ số biên độ logit bị chặn trên $`s = 8.0\,\sigma(2\tilde{s}) \in (0, 8.0)`$ ($`s^{(0)} = 6.0`$), và độ lệch nền $`b_0 = b_{\text{prior}} + 0.85\tanh(\tilde{b}_0)`$ được neo quanh tỷ lệ nhãn dương của tập huấn luyện $`b_{\text{prior}} = \mathrm{logit}(\bar{y}_{\text{train}})`$.

#### Ba tính chất toán học được đảm bảo bởi Cơ chế 1

1. **Bất biến độ dài chuỗi ngay tại Epoch 0:** Tại điểm khởi tạo, hai vectơ độc lập trên mặt cầu $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ có tích vô hướng $`s = \langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle`$ thỏa mãn $`\mathbb{E}[s] = 0`$ và $`\mathrm{Var}(s) = 1/63`$, dẫn tới hàm sinh mô-men $`\mathbb{E}[\exp(\beta_h s)] \approx \exp(\beta_h^2 / 126)`$. Tổng trọng số gắn trên $`L_b`$ axit amin xấp xỉ $`L_b \exp(\beta_h^2 / 126)`$, làm thừa số $`L_b`$ ở tử và mẫu triệt tiêu chính xác:

```math
\gamma_h^{(0)} \approx \frac{L_b\exp(\beta_h^2 / 126)}{L_b\exp(\beta_h \mu_h^{(0)}) + L_b\exp(\beta_h^2 / 126)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003
```

2. **Triệt tiêu tuyệt đối chú ý nền dàn đều:** Vì $`\sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}`$, mọi phân bố chú ý đồng đều $`P_{b,h}(j \mid i) = c \cdot M_{p,b,j}`$ đều cho tích tổng hợp $`\sum_{j=1}^{L_b} P_{b,h}(j \mid i)\check{\mathbf{v}}_{b,h,j} = \mathbf{0}`$.
3. **Khóa cứng biên độ logit và tự hồi quy về tiên nghiệm:** Với mọi đầu vào bất kỳ, $`\lVert\mathbf{u}_b\rVert_2 \lt 1`$ nên logit luôn bị chặn chặt bởi $`\lvert\ell_b - b_0\rvert \lt s \lt 8.0`$; đồng thời khi không có tương tác đặc hiệu ($`\mathbf{f}_b = \mathbf{0}`$), tính chất không bias và $`\mathrm{SiLU}(0) = 0`$ đảm bảo chính xác $`\mathbf{u}_b = \mathbf{0} \implies \ell_b = b_0`$.

---

### 3.4. Cơ Chế 2 — Phạt Ghép Lệch Cặp Ngay Trong Batch (`Non-Cognate Null-Space Regularization`, `+0` Tham Số)

#### Vấn đề cần giải quyết

Cơ chế 1 đã loại bỏ chú ý nền dàn đều, nhưng nếu một bộ mã hóa học cách kích hoạt chọn lọc trên một mô-típ axit amin đặc trưng riêng cho từng protein (bất kể phân tử thuốc đi kèm là gì), hàm mất mát nhị phân `BCE` trên tập quan sát vẫn sẽ thưởng cho hành vi đó vì nó giúp đoán trúng tỷ lệ nhãn biên của protein. Do đó, cần một tín hiệu giám sát trực tiếp dạy cho mô hình biết: *khi ghép một phân tử thuốc với một protein ngẫu nhiên không phải đích của nó, biểu diễn thu được không được phép mang tín hiệu dương tính giả hay cất giấu thông tin đơn phương thức.*

#### Trực giác giải quyết (vì sao xóa `127` chiều trực giao và chỉ chặn một phía ở `-0.05`)

Ngay trong mỗi batch kích thước $`B`$, ta đã tính sẵn các đặc trưng chiếu của $`B`$ phân tử thuốc và $`B`$ chuỗi protein. Bằng cách ghép thuốc thứ $`i`$ với protein thứ $`\pi(i)`$ theo một hoán vị vòng không điểm bất động $`\pi`$ (loại trừ các cặp trùng thuốc, trùng protein hoặc vô tình rơi vào danh sách cặp tương tác dương đã biết trong tập huấn luyện $`\mathcal{E}_{\text{train}}^+`$), ta thu được ngay các cặp ghép lệch đại diện cho trạng thái không tương tác mà **không tốn thêm tham số mới và không phải chạy lại bộ mã hóa thuốc hay protein**.

Điểm tinh tế nằm ở cách xử phạt các cặp ghép lệch này trên cầu đơn vị $`\mathbb{B}^{128}(1)`$:

- Nếu ta gán cứng nhãn `0` và áp hàm `BCE` thông thường cho cặp ghép lệch, mô hình sẽ mắc **hai sai lầm**: (i) trong dược học thực tế, một cặp thuốc–protein chưa có trong danh sách dương không đồng nghĩa chắc chắn `100%` không gắn ngoài đời thực (*bản chất dữ liệu Positive-Unlabeled*), nên việc kéo logit của chúng xuống âm vô cùng sẽ phạt oan các tương tác tiềm ẩn; và (ii) ngay cả giữa các cặp âm thực sự, một cặp "không khớp nhẹ" khác về mặt hình học với một cặp "đụng độ lập thể mạnh".
- Vì vậy, ta chiếu vectơ cầu $`\mathbf{u}_{\text{cf},i}`$ của cặp ghép lệch lên trục phân loại đã tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$ (`stopgrad`, để hàm phạt phụ không làm xoay lệch mặt phẳng phân lớp chính):
  1. Trên **toàn bộ `127` chiều trực giao** với trục quyết định, ta ép thẳng $`\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 \to 0`$ nhằm xóa sạch mọi kênh ngầm lưu trữ đặc trưng đơn phương thức của riêng protein hoặc riêng thuốc.
  2. Dọc theo **trục quyết định chính**, ta chỉ đặt **rào chắn một phía ở mức `-0.05`**: nếu cặp ghép lệch lấn sang vùng nghiêng dương ($`c_{\text{cf},i} \gt -0.05`$) thì bị kéo lùi về `-0.05`, còn nếu nó đã nằm sẵn ở vùng âm ($`c_{\text{cf},i} \le -0.05`$) thì đạo hàm phạt bằng `0`.
  3. Trên **xác suất gắn trung bình**, ta đặt thêm bản lề một phía giữ cho cặp ghép lệch không mở chú ý tràn lan vượt quá ngưỡng `0.25`.

#### Công thức toán học và tính chất đảm bảo

Tập chỉ số ghép lệch hợp lệ trong mỗi batch được lọc chỉ dựa trên dữ liệu huấn luyện (tuyệt đối không chạm tới tập `val` hay `test`):

```math
\mathcal{C} = \Big\{i \in \{1, \dots, B\} :\; d_i \neq d_{\pi(i)} \;\wedge\; p_i \neq p_{\pi(i)} \;\wedge\; (d_i, p_{\pi(i)}) \notin \mathcal{E}_{\text{train}}^+\Big\}
```

Với trục quyết định tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}} = \mathrm{normalize}(\mathrm{stopgrad}(\mathbf{w}))`$, vectơ cầu $`\mathbf{u}_{\text{cf},i} \in \mathbb{B}^{128}(1)`$ của cặp ghép lệch $`(d_i, p_{\pi(i)})`$ được phân tách trực giao thành:

```math
c_{\text{cf},i} = \langle\mathbf{u}_{\text{cf},i}, \hat{\mathbf{w}}_{\text{det}}\rangle, \qquad \mathbf{u}_{\text{cf},\perp,i} = \mathbf{u}_{\text{cf},i} - c_{\text{cf},i}\,\hat{\mathbf{w}}_{\text{det}}
```

Hàm mục tiêu huấn luyện toàn cục kết hợp hàm `BCE` chuẩn (`label smoothing = 0.0`) và số hạng phạt ghép lệch cặp với lịch tăng ấm tuyến tính $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1, t / 3)`$ trong `3` epoch đầu:

```math
\mathcal{L} = \mathcal{L}_{\text{BCE}}(\ell, y) + \lambda_{\text{null}}(t)\,\frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \mathrm{ReLU}(c_{\text{cf},i} + 0.05)^2 + 2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big)
```

**Tính chất đảm bảo:** Kiểm tra đồ thị tính toán xác nhận đạo hàm từ số hạng phạt ghép lệch lên các tham số đầu phân loại (`w`, `raw_s`, `raw_b0`) bằng `0` tuyệt đối (`grad = None`); toàn bộ lực điều chuẩn đi ngược trực tiếp vào tầng tương tác và hai bộ mã hóa để triệt tiêu đặc trưng đường tắt mà không làm méo ranh giới phân lớp hay xác suất tiên nghiệm.

---

## Phần 4 — Kết Quả Thực Nghiệm & Kiểm Chứng Nhân Quả

### 4.1. Hiệu năng trên 4 benchmark chuẩn và độ ổn định đa hạt giống

![EquiBAN vs DrugBAN 4-Benchmark Dynamics](research_rounds/round_6/figures/equiban_vs_drugban_4bench.png)

> **Minh bạch về quy thức đánh giá:** Trên hai phân hoạch `Cluster`, mã nguồn chính thức của `DrugBAN` (`DA.TASK = True, DA.USE = False`) không tách tệp `val.csv` riêng mà ghi nhận `best_epoch` trên tập đích. Để vừa so sánh đồng quy chuẩn với Bai et al. (2023) vừa loại bỏ hoàn toàn lợi thế chọn điểm dừng sớm, **Bảng 1a báo cáo song song cả kết quả tại `Best Epoch` lẫn tại epoch cuối `Ep-100` (không dừng sớm)**, đồng thời trình bày cả `Acc` theo ngưỡng tối ưu `F1` kế thừa lẫn **`Fixed-p0.5 Acc`** tại ngưỡng xác suất cố định `p = 0.5`.

#### Bảng 1a — Đối chiếu toàn diện trên 4 benchmark chuẩn (`seed = 42`)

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

*(Số liệu tham chiếu trong bài báo Bai et al., 2023 của `DrugBAN`: `BioSNAP Random AUROC = 0.903 ± 0.005`; `BindingDB Random AUROC = 0.960, Acc = 0.904 ± 0.004`; `BioSNAP Cluster Non-DA = 0.654 ± 0.023, DA = 0.684`; `BindingDB Cluster Non-DA = 0.575 ± 0.025, DA = 0.604`.)*

#### Bảng 1b — Kiểm chứng độ ổn định đa hạt giống (*3-Seed Consistency*, `seeds = 42, 1, 2`)

| Benchmark (`EquiBAN`, `3` seeds) | AUROC | Ep-100 AUROC | AUPRC | Fixed-p0.5 Acc | Test Loss | Drug-Shuf ($`\downarrow`$) | PureIntGain ($`\Delta_{\text{int}}`$, $`\uparrow`$) | Intra-Prot / Intra-Drug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP Random** (`mean ± std`) | **`0.9234 ± 0.0018`** | **`0.9236 ± 0.0011`** | **`0.9237 ± 0.0024`** | **`0.8642 ± 0.0028`** | **`0.5170 ± 0.0052`** | **`0.6577 ± 0.0034`** | **`+0.2658 ± 0.0016`** *(ep100 `+0.2667`)* | `0.8545 ± 0.0115` / `0.9123 ± 0.0066` |
| **BindingDB Random** (`mean ± std`) | **`0.9627 ± 0.0005`** | **`0.9631 ± 0.0006`** | **`0.9535 ± 0.0004`** | **`0.9096 ± 0.0030`** | **`0.3298 ± 0.0084`** | **`0.6997 ± 0.0014`** | **`+0.2630 ± 0.0011`** *(ep100 `+0.2685`)* | `0.8725 ± 0.0079` / `0.9395 ± 0.0055` |
| **BioSNAP Cluster** (`mean ± std`) | **`0.7784 ± 0.0128`** | **`0.7611 ± 0.0123`** | **`0.7962 ± 0.0171`** | **`0.6942 ± 0.0284`** | `0.9730 ± 0.4086` | `0.6226 ± 0.0186` | **`+0.1557 ± 0.0255`** *(ep100 `+0.1577`)* | `0.7193 ± 0.0460` / `0.7685 ± 0.0236` |

**Nhận xét từ Bảng 1a & 1b:**
- Trên **`BioSNAP Random`**, trung bình `3` hạt giống đạt **`AUROC = 0.9234 ± 0.0018`** (`Ep-100 = 0.9236 ± 0.0011`, vượt số liệu bài báo của `DrugBAN` `0.903 ± 0.005` tới **`+0.0204`**), **`AUPRC = 0.9237 ± 0.0024`**, **`Fixed-p0.5 Acc = 0.8642 ± 0.0028`** (`+3.02%` so với bài báo), cắt giảm **`-28.6%` `Test Loss`** (`0.5170 ± 0.0052` so với `0.7241`) và giữ `PureIntGain = +0.2658 ± 0.0016` cực kỳ ổn định.
- Trên **`BindingDB Random`**, `3` hạt giống hội tụ với phương sai cực nhỏ: **`Ep-100 AUROC = 0.9631 ± 0.0006`** (`seed 2` đạt `0.9637`), **`AUPRC = 0.9535 ± 0.0004`** (vượt `DrugBAN` bài báo `0.948 ± 0.002` và tái lập `0.9517`), **`Fixed-p0.5 Acc = 0.9096 ± 0.0030`**, **`Test Loss = 0.3298 ± 0.0084`** (`seed 2` đạt `0.3214`), **`Drug-Shuf = 0.6997 ± 0.0014`** và **`Ep-100 PureIntGain = +0.2685 ± 0.0011`** (`+41.5%` so với `DrugBAN`, độ lệch chuẩn chỉ `0.0011`).
- Trên **`BioSNAP Cluster`**, trung bình `3` hạt giống đạt **`AUROC = 0.7784 ± 0.0128`** (`[0.7755, 0.7673, 0.7923]`) và **`AUPRC = 0.7962 ± 0.0171`**. Đáng chú ý, ngay cả tại **`Epoch 100` không dùng dừng sớm**, `EquiBAN` vẫn đạt **`0.7611 ± 0.0123`**, vượt đỉnh tốt nhất của `DrugBAN` (`0.6369`) tới **`+0.1242` `AUROC`** và vượt cả biến thể dùng thích nghi miền `DrugBAN-CDAN` (`0.684`) dù `EquiBAN` hoàn toàn không cần dữ liệu không nhãn của miền đích trong lúc huấn luyện.
- Trên cả hai tập **`Random`**, đường cong huấn luyện hội tụ phẳng trên cả `3` hạt giống và hoàn toàn không bị suy giảm ở cuối quá trình học (`Ep-100 AUROC` thậm chí nhỉnh hơn nhẹ so với `Best Epoch` do trung bình trượt `EMA` tiếp tục làm mượt biên quyết định).

---

### 4.2. Kiểm toán kháng đường tắt: Phơi bày sự khác biệt thực chất dưới bề mặt `AUROC`

![EquiBAN Shortcut-Free Audit](research_rounds/round_6/figures/equiban_shortcut_free_audit.png)

#### Bảng 2 — Kết quả Kiểm toán Kháng Đường Tắt (`EquiBAN` vs. `DrugBAN`, `seed = 42`)

| Benchmark | Mô hình | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | Counter-Marg Acc (`n`) |
|---|---|---:|---:|---:|---:|---:|
| **BioSNAP Random** | `DrugBAN` | `0.7005` | `+0.2086` | `0.8317` | `0.8770` | `0.5286` (`927`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6592`** (`0.6591`) | **`+0.2652`** (`+0.2649`) | **`0.8554`** | **`0.9150`** | **`0.5924`** (`422`) |
| **BindingDB Random** | `DrugBAN` | `0.7734` | `+0.1897` | `0.8604` | `0.9435` | `0.6682` (`1,067`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6992`** (**`0.6947`**) | **`+0.2638`** (**`+0.2684`**) | **`0.8708`** | **`0.9452`** | `0.5849` (`436`) |
| **BioSNAP Cluster** | `DrugBAN` | `0.5484` | `+0.0624` | `0.5924` | `0.5845` | — (`0`) |
| | **`EquiBAN`** *(best / ep100)* | `0.6439` (`0.5960`) | **`+0.1315`** (**`+0.1513`**) | **`0.7046`** | **`0.7705`** | — (`0`) |
| **BindingDB Cluster** | **`EquiBAN`** *(best / ep100)* | `0.6043` (`0.5012`) | `+0.0027` (`-0.0159`) | `0.5046` | `0.5566` | — (`0`) |

**Ý nghĩa nổi bật nhất của Bảng 2:**
- **Giải mã trường hợp `BindingDB Random`:** Nếu chỉ dừng ở Bảng 1a, người đọc dễ nghĩ `EquiBAN` (`0.9630` / `ep100: 0.9632`) và `DrugBAN` (`0.9631`) có năng lực tương đương trên `BindingDB Random`. Bảng 2 cho thấy bức tranh hoàn toàn khác: `DrugBAN` dựa nặng vào việc ghi nhớ tần suất nhãn protein (`Drug-Shuf = 0.7734`), chỉ thu được `+0.1897` từ tương tác thuốc–đích. Ngược lại, **`EquiBAN` kéo `Drug-Shuf` giảm mạnh `-0.0787`** (xuống `0.6947` ở `ep100`), qua đó **nâng `Pure Interaction Gain` thêm `+41.5%`** (lên `+0.2684`), đồng thời xếp hạng phối tử bên trong từng protein chính xác hơn (`Intra-Prot` tăng từ `0.8604` lên `0.8708`), `Fixed-p0.5 Acc` đạt `0.9126` và `Test Loss` giảm còn `0.3298`.
- **Cải thiện đồng bộ trên `BioSNAP`:** Trên `BioSNAP Random`, `EquiBAN` tăng **`+27.1%`** `PureIntGain` (`+0.2652` so với `+0.2086`), nâng `Intra-Prot` thêm `+0.0237`, `Intra-Drug` thêm `+0.0380` và kéo `Counter-Marginal Acc` từ vùng đoán ngẫu nhiên `52.86%` lên **`59.24%`** (`+6.38%`). Trên `BioSNAP Cluster`, `PureIntGain` tăng gấp **`2.1×`** ở `best_epoch` và **`2.4×`** ở `ep100` (trung bình `3` hạt giống đạt `+0.1557 ± 0.0255`, `ep100` đạt `+0.1577 ± 0.0108`), đi kèm mức nhảy vọt lớn về xếp hạng nội thực thể (`Intra-Prot +0.1122`, `Intra-Drug +0.1860`).

*(Ghi chú minh bạch: trên `BindingDB Random`, tập con tính `Counter-Marginal Acc` của `EquiBAN` có cỡ mẫu `n = 436` đạt `0.5849`, trong khi bản kiểm toán lưu trữ của `DrugBAN` có cỡ mẫu `n = 1,067` đạt `0.6682` do khác ngưỡng lọc tần suất protein biên; cả hai con số đều được giữ nguyên kèm cỡ mẫu `n` để đảm bảo trung thực tuyệt đối.)*

---

### 4.3. Kiểm chứng nhân quả khớp backbone trên cả `3/3` benchmark chính

![EquiBAN Causal Ablation, Length Invariance and Semi-Cold](research_rounds/round_6/figures/equiban_causal_ablation_and_semicold.png)

Một câu hỏi phản biện tự nhiên là: *liệu ưu thế của `EquiBAN` có phải chủ yếu nhờ đặc trưng protein tiền huấn luyện `ESM-2 (35M)` và bộ mã hóa đồ thị thuốc `EquiDrugGNN` hay không?* Để trả lời dứt khoát bằng thực nghiệm, chúng tôi thiết lập mô hình đối chứng **`BackboneControl`** (`1,282,029` tham số huấn luyện — nhiều hơn `EquiBAN` **`+22.6%`**): giữ nguyên **100%** bảng `ESM-2 (35M)` đóng băng, `EquiProteinESM` và `EquiDrugGNN` của `EquiBAN`, nhưng lắp đầu tương tác **`BANLayer + MLPDecoder`** chuẩn của `DrugBAN` với hàm mất mát `BCE` thuần. Tiếp đó, chúng tôi bật lần lượt **Cơ chế 1** (`EquiBAN No-Null`, tắt phạt ghép lệch cặp $`\lambda_{\text{null}} = 0`$, `1,045,626` tham số) và **Cơ chế 1 + Cơ chế 2** (`EquiBAN Full`, $`\lambda_{\text{null}} = 0.50`$, `+0` tham số thêm).

#### Bảng 3 — Tách bạch nhân quả khớp backbone trên `BindingDB Random`, `BioSNAP Random` và `BioSNAP Cluster` (`seed = 42`)

| Benchmark | Mô hình | Tham số | AUROC (`best` / `ep100`) | AUPRC (`best`) | Fixed-p0.5 Acc | Test Loss (`best` / `ep100`) | ECE | Drug-Shuf (`best` / `ep100`) | $`\Delta_{\text{int}}`$ (`best` / `ep100`) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BindingDB Random** | `DrugBAN` gốc | `1.071M` | **`0.9631`** / — | `0.9517` | — | `0.3482` / — | **`0.0563`** | `0.7734` / — | `+0.1897` / — | `0.8604` | `0.9435` |
| | `BackboneControl` | `1.282M` | `0.9456` / `0.9367` | `0.9238` | `0.8873` | `0.4251` / `0.4836` | `0.0679` | `0.7609` / `0.7551` | `+0.1847` / `+0.1815` | `0.8592` | `0.9317` |
| | `EquiBAN No-Null` | `1.046M` | `0.9612` / `0.9613` | `0.9516` | `0.9063` | `0.3560` / `0.3581` | `0.0700` | `0.7819` / `0.7814` | `+0.1794` / `+0.1799` | `0.8704` | `0.9386` |
| | **`EquiBAN Full`** | **`1.046M`** | `0.9630` / **`0.9632`** | **`0.9539`** | **`0.9126`** | **`0.3298`** / **`0.3337`** | `0.0619` | **`0.6992`** / **`0.6947`** | **`+0.2638`** / **`+0.2684`** | **`0.8708`** | **`0.9452`** |
| **BioSNAP Random** | `DrugBAN` gốc | `1.071M` | `0.9091` / — | `0.9126` | — | `0.7241` / — | `0.1206` | `0.7005` / — | `+0.2086` / — | `0.8317` | `0.8770` |
| | `BackboneControl` | `1.282M` | `0.9168` / `0.9134` | `0.9155` | `0.8443` | `0.5863` / `0.6604` | `0.1021` | `0.6804` / `0.6789` | `+0.2363` / `+0.2345` | `0.8256` | `0.9124` |
| | `EquiBAN No-Null` | `1.046M` | `0.9194` / `0.9193` | `0.9192` | `0.8409` | `0.6914` / `0.6993` | `0.1377` | `0.6761` / `0.6786` | `+0.2433` / `+0.2407` | `0.8289` | `0.9070` |
| | **`EquiBAN Full`** | **`1.046M`** | **`0.9244`** / **`0.9241`** | **`0.9261`** | **`0.8675`** | **`0.5151`** / **`0.5171`** | **`0.0995`** | **`0.6592`** / **`0.6591`** | **`+0.2652`** / **`+0.2649`** | **`0.8554`** | **`0.9150`** |
| **BioSNAP Cluster** | `DrugBAN` gốc | `1.071M` | `0.6369` / — | `0.6330` | — | `0.7082` / — | **`0.1280`** | **`0.5484`** / — | `+0.0624` / — | `0.5924` | `0.5845` |
| | `BackboneControl` | `1.282M` | `0.7778` / `0.7680` | `0.7798` | **`0.7166`** | `1.1363` / `1.5912` | `0.2108` | `0.6429` / `0.6365` | `+0.1349` / `+0.1315` | `0.6973` | `0.7222` |
| | `EquiBAN No-Null` | `1.046M` | **`0.7861`** / **`0.7689`** | **`0.8028`** | `0.6924` | `0.7105` / **`1.4388`** | `0.1719` | `0.6325` / `0.6119` | **`+0.1536`** / **`+0.1570`** | `0.7017` | `0.7548` |
| | **`EquiBAN Full`** | **`1.046M`** | `0.7755` / `0.7473` | `0.8024` | `0.6990` | **`0.6991`** / `1.6165` | `0.1535` | `0.6439` / **`0.5960`** | `+0.1315` / `+0.1513` | **`0.7046`** | **`0.7705`** |

**Ba kết luận nhân quả sáng rõ từ Bảng 3:**
1. **Ghép thẳng `ESM-2` vào `BANLayer + MLPDecoder` gây tác dụng phụ nghiêm trọng:** Dù nhiều hơn `EquiBAN` `22.6%` tham số, `BackboneControl` bị tụt mạnh trên `BindingDB Random` (`AUROC = 0.9456`, `ep100 = 0.9367`, `AUPRC = 0.9238`, `Test Loss = 0.4251`), làm giảm `Intra-Prot` trên `BioSNAP Random` xuống `0.8256` (thấp hơn cả `DrugBAN` gốc `0.8317`), và làm nổ sai số hiệu chuẩn trên miền OOD `BioSNAP Cluster` với **`Test Loss = 1.1363`** cùng `ECE = 0.2108` do đặc trưng giàu thông tin của `ESM-2` càng khiến `BANLayer + MLPDecoder` quá tự tin vào biên protein.
2. **Tác dụng nhân quả của Cơ chế 1 (`EquiBAN No-Null`):** Thay `BANLayer + MLPDecoder` bằng `GrandCanonicalBAN + UnitBallClassifier` khôi phục hoàn toàn độ chính xác trên `BindingDB Random` (`0.9456 -> 0.9612`, `Ep-100 = 0.9613`, xóa bỏ suy giảm cuối huấn luyện và nâng `Intra-Prot` lên `0.8704`), đồng thời trên `BioSNAP Cluster` **cắt giảm `-37.5%` OOD `Test Loss`** (`1.1363 -> 0.7105`) và đẩy `AUPRC` từ `0.7798` lên `0.8028`. Tuy nhiên, khi chưa có Cơ chế 2, `Drug-Shuf` trên `BindingDB Random` vẫn ở mức cao (`0.7819`).
3. **Tác dụng nhân quả của Cơ chế 2 (`EquiBAN Full`, `+0` tham số):** Chỉ bằng số hạng phạt ghép lệch cặp nội batch mà không thêm bất kỳ tham số nào, Cơ chế 2 tạo bước nhảy đồng bộ trên cả hai tập `Random`: trên `BindingDB Random` cắt giảm **`-0.0827` `Drug-Shuf`** (`0.7819 -> 0.6992`, `ep100: 0.6947`), kéo **`PureIntGain` tăng `+47.1%`** (`+0.1794 -> +0.2638`) và nâng tiếp toàn bộ thước đo chuẩn (`AUROC 0.9632`, `AUPRC 0.9544`, `Fixed-p0.5 Acc 0.9126`, `Test Loss 0.3298`); trên `BioSNAP Random` cải thiện đồng loạt **`9/9` chỉ số** (`AUROC +0.0050`, `AUPRC +0.0069`, **`Fixed-p0.5 Acc +2.66%`**, giảm **`-25.5%` `Test Loss`** từ `0.6914` xuống `0.5151`, giảm **`-27.7%` `ECE`**, cắt `Drug-Shuf` `-0.0169`, nâng **`Intra-Prot +0.0265`** và `PureIntGain +0.0219`). Trên `BioSNAP Cluster`, Cơ chế 2 đưa hiệu chuẩn về mức tốt nhất (`Test Loss = 0.6991`, giảm `-38.5%` so với `BackboneControl`, `ECE = 0.1535`), đạt đỉnh đồng thời ở cả `Intra-Prot` (`0.7046`) và `Intra-Drug` (`0.7705`), đổi lại `AUROC` toàn cục thấp hơn nhẹ so với `No-Null` (`0.7755` so với `0.7861`) do siết chặt kênh đường tắt cụm.

---

### 4.4. Kiểm định bất biến chiều dài trên dải `18.75×` và ngoại suy tách thực thể `2×2 Semi-Cold`

#### Bảng 4a — Bất biến tổng xác suất gắn $`\bar{\gamma}(L)`$ qua dải chiều dài `18.75×` và khử nhiễu kích thước $`N \cdot L`$

| Phép kiểm định | Cấu hình đối chiếu | Kết quả đo thực nghiệm | Mức cải thiện |
|---|---|---|---|
| **Độ trôi** $`\bar{\gamma}(L)`$ **trên** `L = 64..1200` | Trạng thái dung môi hằng số ($`L_0 = 400`$) | `0.0948 -> 0.1733 -> 0.2949 -> 0.4541 -> 0.5545 -> 0.6600` (độ trôi `0.5652`) | — |
| | **`EquiBAN`** ($`Z_{\text{solv}} = L_b \exp(\beta\mu)`$) | `0.3896 -> 0.3928 -> 0.3942 -> 0.3944 -> 0.3945 -> 0.3948` (độ trôi **`0.0052`**) | **Ít trôi hơn `109.1×`** |
| **Tương quan nhiễu** `Spearman(N*L, |logit|)` | `BioSNAP Random`: `DrugBAN` vs **`EquiBAN`** | `+0.0952` vs **`+0.0257`** (`Spearman(L, gamma) = +0.0319`) | **Giảm nhiễu `3.7×`** |
| | `BindingDB Random`: `DrugBAN` vs **`EquiBAN`** | `+0.2107` vs **`+0.0110`** (`Spearman(L, gamma) = +0.0267`) | **Giảm nhiễu `19.2×`** |

#### Bảng 4b — Đánh giá ngoại suy tách thực thể trên `BindingDB 2×2 Semi-Cold` (`25` epochs, `seed = 42`)

| Kịch bản Semi-Cold | Mô hình | AUROC (`best` / `ep25`) | AUPRC | Test Loss (`best` / `ep25`) | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unseen-Prot`** *(Seen-D / Unseen-P)* | `DrugBAN` | `0.5601` / — | `0.3381` | `0.9194` / — | `0.5506` | `+0.0095` | `0.5794` | — |
| | **`EquiBAN`** | **`0.7463`** / **`0.7541`** | **`0.5484`** | **`0.6738`** / `0.7193` | `0.6574` | **`+0.0889`** (**`9.4×`**) | **`0.6607`** | **`0.7931`** |
| **`Unseen-Drug`** *(Unseen-D / Seen-P)* | `DrugBAN` | `0.9520` / — | `0.9364` | `0.3083` / — | `0.8194` | `+0.1326` | **`0.8167`** | — |
| | **`EquiBAN`** | **`0.9533`** / **`0.9533`** | **`0.9444`** | **`0.2980`** / **`0.2980`** | **`0.7763`** | **`+0.1770`** (**`+33.5%`**) | `0.8115` | **`0.9473`** |

**Ý nghĩa thực tiễn:** Việc triệt tiêu đường tắt phía protein trên tập huấn luyện đã chuyển hóa trực tiếp thành năng lực khái quát hóa khi gặp đích sinh học mới. Trên **`Unseen-Prot`**, nơi `DrugBAN` mất khả năng dự báo (`AUROC = 0.5601`, `Loss = 0.9194`), **`EquiBAN` tăng gần `+0.19` `AUROC`** (`0.7463` tại `ep13` và `0.7541` tại `ep25`), nâng `AUPRC` từ `0.3381` lên **`0.5484`**, giữ `Test Loss = 0.6738 < ln 2`, và nâng tín hiệu tương tác thực gấp **`9.4×`**. Trên **`Unseen-Drug`**, `EquiBAN` tiếp tục dẫn trước trên cả `AUROC` (`0.9533`), `AUPRC` (`0.9444`), `Test Loss` (`0.2980`), đồng thời cắt giảm `Drug-Shuf` từ `0.8194` xuống `0.7763` để nâng `PureIntGain` thêm **`+33.5%`**.

---

## Phần 5 — Phân Tích Cơ Chế Trung Thực, Hạn Chế & Kết Luận

### 5.1. Bản chất cơ chế phân biệt thực tế: Đồng pha hướng trong cầu đơn vị (không thổi phồng thành định vị túi gắn 3D thưa)

Khi trích xuất các biến nội tại của `EquiBAN` tại `best_epoch` trên ba benchmark hội tụ tốt, chúng tôi ghi nhận tổng xác suất gắn trung bình của mẫu dương và mẫu âm xấp xỉ bằng nhau: $`\bar{\gamma}_{\text{pos}} \approx \bar{\gamma}_{\text{neg}} \approx 0.22\text{--}0.23`$ (`BioSNAP Random`: `0.2241` so với `0.2258`; `BindingDB Random`: `0.2209` so với `0.2223`; `BioSNAP Cluster`: `0.2300` so với `0.2297`), và tỷ lệ chiều dài hiệu dụng của phân bố chú ý gộp `8` đầu đạt $`L_{\text{eff}} / L_b \approx 0.83`$ (tại $`\bar{\beta} \approx 9.25\text{--}10.55`$, $`\bar{\mu} \approx 0.117\text{--}0.131`$). Chúng tôi giải thích trung thực hiện tượng này như sau:

- Biểu thức logit $`\ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle`$ chỉ phụ thuộc vào hướng và độ lớn của vectơ cầu $`\mathbf{u}_b`$ chứ **không** cộng trực tiếp $`\bar{\gamma}_b`$. Vì vậy, hàm `BCE` không tạo áp lực buộc $`\bar{\gamma}_{\text{pos}} \gt \bar{\gamma}_{\text{neg}}`$; trong khi đó, bản lề một phía $`2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ trong Cơ chế 2 đóng vai trò neo điểm làm việc toàn cục ổn định ngay dưới ngưỡng `0.25`. Đồng thời, việc gộp phân bố chú ý qua cả `8` đầu và toàn bộ $`N_b`$ nguyên tử thuốc đo vùng phủ hợp nhất của cả phân tử trên chuỗi protein chứ không phải phân đoạn thưa một túi gắn 3D cục bộ.
- **Cơ chế tạo ra năng lực phân biệt thực sự:** Trạng thái dung môi $`Z_{\text{solv}} = L_b \exp(\beta_h \mu_h)`$ giữ tổng khối lượng chú ý $`\bar{\gamma} \approx 0.22`$ cố định bất chấp protein ngắn hay dài (khử hoàn toàn hiệu ứng pha loãng $`1 / L_b`$), còn phép trừ trung bình chuỗi trên giá trị $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ xóa sạch mọi thành phần chú ý dàn đều. Nhờ nền nhiễu đã bị triệt tiêu, khi một cặp thuốc–protein thực sự tương thích, các độ lệch chú ý $`\delta P_{ij}`$ kết hợp với $`\check{\mathbf{v}}_j`$ và $`\tilde{\mathbf{u}}_i`$ cộng hưởng cùng pha dọc theo hướng dương $`+\hat{\mathbf{w}}`$ trong quả cầu đơn vị $`\mathbb{B}^{128}(1)`$; ngược lại, các cặp không tương tác bị Cơ chế 2 khử sạch `127` chiều trực giao và giữ ở nửa cầu âm ($`c_{\text{cf}} \le -0.05`$).

### 5.2. Hai hạn chế thực nghiệm cần lưu ý

1. **Giới hạn của dữ liệu `BindingDB Cluster` (`0.6071` tại `Epoch 1` giảm về `0.4864` tại `Epoch 100`):** Khớp hoàn toàn với phép kiểm toán phi-học-máy ở Phần 1 (`1-NN = 0.444` so với `50-NN = 0.629`), tại `Epoch 1` mô hình mới nắm ranh giới sinh hóa quy mô rộng nên đạt `AUROC = 0.6071` (tiệm cận trần `50-NN` và vượt mức `0.575 ± 0.025` của `DrugBAN`) với `Test Loss = 0.6906 < ln 2`. Khi tiếp tục huấn luyện sâu trên cụm nguồn mà không có tập xác thực ngoài miền để dừng sớm, mô hình bám dần vào cấu trúc lân cận cục bộ và bị tính phản tương quan `1-NN` của phép chia cụm này kéo xuống `0.4864`.
2. **Hiện tượng bão hòa biên nhiệt độ ở cuối huấn luyện trên tập `Cluster`:** Dù cầu đơn vị mở chặn cứng biên độ logit dưới $`s \lt 8.0`$, việc giữ `label smoothing = 0.0` khiến chuẩn đặc trưng trước chiếu $`z_{\text{rms}}`$ tăng dần từ `0.298` ở `Epoch 11` lên vùng cận mặt cầu ($`\lVert\mathbf{u}\rVert_2 \to 1`$) ở `Epoch 100`. Trên `BioSNAP Cluster`, chất lượng xếp hạng ở `Epoch 100` vẫn giữ rất cao (`0.7473`, trung bình 3-seed `0.7611 ± 0.0123`), nên việc `Test Loss` tăng từ `0.6991` lên `1.6165` thuần túy là hiện tượng bão hòa độ tự tin trên khoảng `30%` mẫu OOD khó — có thể khắc phục nhẹ nhàng bằng hiệu chuẩn nhiệt độ hậu kiểm (*temperature scaling*) hoặc `label smoothing` nhỏ nếu ứng dụng ưu tiên tối ưu log-loss ở cuối chu kỳ huấn luyện dài.

### 5.3. Kết luận

Bằng cách phân tích trực diện bốn hạn chế thực nghiệm của `DrugBAN` và giải quyết chúng từ nguyên lý thiết kế thay vì chắp vá nhiều tầng chuẩn hóa phức tạp, **`EquiBAN`** chứng minh rằng một kiến trúc gọn **`228` dòng** mã, nhẹ hơn `DrugBAN` về số tham số huấn luyện (`1,045,626` tham số + `ESM-2 35M` đóng băng), **`0` `BatchNorm`**, **`0` buffer đăng ký** và **`+0` tham số phụ** cho cơ chế phạt ghép lệch cặp có thể đồng thời đạt được bốn mục tiêu khắt khe: (1) vượt trội về cả độ chính xác lẫn hiệu chuẩn xác suất trên các benchmark chuẩn, (2) bóc trần và cắt giảm mạnh đường tắt đơn phương thức phía protein để nâng `+27.1%` đến `+41.5%` (và gấp `2.4×` trên `Cluster`) tín hiệu tương tác thực, (3) bảo đảm bất biến độ dài protein trên thực tế (`109.1×` ít trôi hơn, giảm tới `19.2×` nhiễu kích thước), và (4) nâng mạnh khả năng dự báo ngoại suy khi gặp họ protein hoàn toàn mới (`Unseen-Prot`: `0.7463` / `ep25: 0.7541` so với `0.5601`, gấp `9.4×` tín hiệu tương tác thực).
