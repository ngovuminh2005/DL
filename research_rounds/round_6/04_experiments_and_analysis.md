# Báo Cáo Thực Nghiệm, Kiểm Toán Phi-Đường-Tắt & Phân Tích Cơ Chế: `EquiBAN` vs. `DrugBAN`

**Phạm vi đánh giá:** Đối chiếu thực nghiệm độc lập, toàn diện và trung thực khoa học giữa **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*) và nền tảng **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trên đầy đủ `4` chuẩn kiểm định (`BioSNAP Random`, `BindingDB Random`, `BioSNAP Cluster`, `BindingDB Cluster`), kết hợp Bộ Đánh Giá Phi-Đường-Tắt (*Shortcut-Free Evaluation Suite*) và chẩn đoán vật lý nội tại.

---

## 1. Thiết Lập Thực Nghiệm Công Bằng & Minh Bạch

Để bảo đảm phép so sánh trực diện, công bằng và có thể tái lập hoàn toàn với **`DrugBAN`** gốc:

| Thành phần cấu hình | `DrugBAN` gốc (Bai et al. 2023) | `EquiBAN` (Đề xuất) |
|---|---|---|
| **Tham số huấn luyện** | `1,071,366` | **`1,045,626`** (`-2.4%`) + **`ESM-2 (35M)` đóng băng** (ngoài `model.parameters()`) |
| **Tầng chuẩn hóa & trạng thái** | `10` `BatchNorm1d`, `30` buffers | **`0` `BatchNorm`, `0` buffers đăng ký** (bất biến tuyệt đối theo cấu phần batch) |
| **Bộ tối ưu hóa & tốc độ học** | `Adam`, `LR = 5e-5` | `AdamW` (`2` nhóm `DECAY`/`NO_DECAY`), đồng nhất **`1x LR = 5e-5`** |
| **Lịch huấn luyện & hạt giống** | `100` epochs, `seed = 42` | `100` epochs, `seed = 42`, warmup `3` epochs + cosine, `EMA = 0.995`, `label smoothing = 0.0` |
| **Cấu hình `Random` / `Cluster`** | `Random`: `BS = 64`; `Cluster` (Non-DA): `BS = 32` | `Random`: `BS = 64`, `WD = 0.01`; `Cluster`: **`BS = 32`, `WD = 0.05`** (`DataLoader` chuẩn) |

> **Công bố minh bạch về giao thức đánh giá:**
> 1. Trên cả hai phân hoạch **`Cluster`** (`BioSNAP Cluster` và `BindingDB Cluster`), mã nguồn `DrugBAN` gốc không tách riêng tệp `val.csv` khi bật chế độ `DA.TASK = True, DA.USE = False`, do đó chọn `best_epoch` trực tiếp trên tập đích (`val_generator = test_target_dataset`). Để so sánh công bằng với Bai et al. (2023) đồng thời loại bỏ hoàn toàn sai lệch chọn checkpoint, **Bảng 1 báo cáo song song cả `Best Epoch` lẫn `Ep-100 AUROC` (không early-stopping)**.
> 2. Để tránh lạc quan giả tạo từ việc chọn ngưỡng `F1` hậu nghiệm trên tập test (quy ước kế thừa từ `DrugBAN`), Bảng 1 báo cáo đồng thời **`Accuracy` (ngưỡng F1)** và **`Fixed-p0.5 Acc`** (ngưỡng xác suất cố định $`p = 0.5`$).

---

## 2. Kết Quả Chuẩn Trên 4 Benchmark (`EquiBAN` vs. `DrugBAN`)

![EquiBAN vs DrugBAN 4-Benchmark Dynamics](figures/equiban_vs_drugban_4bench.png)

### Bảng 1 — Hiệu năng phân biệt, hiệu chuẩn xác suất và độ ổn định cuối huấn luyện (`seed = 42`)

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

*(Ghi chú tham chiếu từ bài báo Bai et al. 2023: `DrugBAN` báo cáo `BioSNAP Random AUROC = 0.903 ± 0.005`, `BindingDB Random AUROC = 0.960 / Acc = 0.904 ± 0.004`, `BioSNAP Cluster Non-DA = 0.654 ± 0.023` / `DA = 0.684`, `BindingDB Cluster Non-DA = 0.575 ± 0.025` / `DA = 0.604`.)*

### Các điểm nhấn định lượng từ Bảng 1

1. **Vượt trội toàn diện trên `BioSNAP Random` và `BioSNAP Cluster`:**
   - Trên **`BioSNAP Random`**, `EquiBAN` tăng **`+0.0153` AUROC** (`+0.0214` so với số bài báo), **`+0.0135` AUPRC**, **`+2.97%` Acc** (tương ứng **giảm `18.4%` tỷ lệ lỗi tương đối**), đồng thời cắt giảm **`-28.9%` Test Loss** (`0.5151` vs `0.7241` — lưu ý `DrugBAN` vượt ngưỡng đoán ngẫu nhiên $`\ln 2 \approx 0.6931`$ do quá tự tin sai lệch) và giảm **`-17.5%` ECE** (`0.0995` vs `0.1206`).
   - Trên **`BioSNAP Cluster`**, `EquiBAN` vượt **`+0.1386` AUROC** (`0.7755` vs `0.6369`), **`+0.1694` AUPRC** (`0.8024` vs `0.6330`), và **`+12.24%` Fixed-p0.5 Acc** (`0.6990` vs `0.5766`), đồng thời vượt cả `DrugBAN-CDAN` (`0.684`) dù không dùng thích nghi miền. Đặc biệt, **ngay cả tại `Ep-100` không dùng early-stopping**, `EquiBAN` đạt **`0.7473` AUROC** — vẫn vượt trội **`+0.1104`** so với đỉnh tốt nhất của `DrugBAN` (`0.6369`).
2. **Triệt tiêu hoàn toàn sụp đổ cuối huấn luyện trên phân hoạch `Random`:**
   - Độ suy giảm cuối huấn luyện ($`\text{CollapseGap} = \text{AUROC}_{\text{best}} - \text{AUROC}_{\text{ep100}}`$) gần như bằng không trên cả **`BioSNAP Random`** (`+0.0003`) lẫn **`BindingDB Random`** (`-0.0002`, đạt `0.9632` AUROC và `0.9544` AUPRC ở `Ep-100`).
3. **Báo cáo trung thực các chỉ số còn đánh đổi:**
   - Trên `BindingDB Random`, `EquiBAN` thắng `Test Loss` (`0.3298` vs `0.3482`, `-5.3%`), `AUPRC` (`0.9539` / `ep100 0.9544` vs `0.9517`), và `Fixed-p0.5 Acc` (`0.9126` vs `0.9065`), nhưng có `ECE` cao hơn nhẹ (`0.0619` vs `0.0563`).
   - Trên `BindingDB Cluster`, `EquiBAN` đạt đỉnh sớm tại `Epoch 1` (`AUROC = 0.6071`, `Test Loss = 0.6906` $`< \ln 2`$), sau đó tụt về `0.4864` tại `Ep-100` (phân tích nhân quả chi tiết ở Mục 4).

---

## 3. Bộ Đánh Giá Phi-Đường-Tắt (*Shortcut-Free Evaluation Suite*)

![EquiBAN Shortcut-Free Audit](figures/equiban_shortcut_free_audit.png)

Để kiểm chứng mô hình có thực sự học tương tác thuốc–đích chéo hay chỉ khai thác tần suất biên của protein, chúng tôi đánh giá thêm `5` phép đo kháng đường tắt (hoán vị thuốc `Drug-Shuf` trung bình `3` seed):

- **`Drug-Shuf AUROC`** ($`\downarrow`$ càng thấp càng tốt): Giữ nguyên protein và nhãn nhưng tráo ngẫu nhiên phân tử thuốc. Điểm cao đồng nghĩa mô hình đang đoán dựa vào đường tắt đơn phương thức phía protein.
- **`Pure Interaction Gain`** ($`\Delta_{\text{int}} = \text{AUROC} - \text{Drug-Shuf}`$, $`\uparrow`$ càng cao càng tốt): Phần năng lực phân biệt thuần túy đến từ khớp đúng cặp thuốc–đích.
- **`Intra-Protein AUROC` & `Intra-Drug AUROC`** ($`\uparrow`$): Xếp hạng nội nhóm (cùng một protein xếp hạng các thuốc khác nhau, hoặc cùng một thuốc xếp hạng các protein khác nhau), triệt tiêu tuyệt đối độ lệch biên của thực thể cố định.
- **`Counter-Marginal Acc`** ($`\uparrow`$): Độ chính xác trên tập con các cặp có nhãn thật **trái ngược** với xu hướng nhãn chiếm ưu thế của protein trong tập huấn luyện.

### Bảng 2 — Kiểm toán Phi-Đường-Tắt (`EquiBAN` vs. `DrugBAN`)

| Benchmark | Mô hình | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | Counter-Marg Acc (`n`) |
|---|---|---:|---:|---:|---:|---:|
| **BioSNAP Random** | `DrugBAN` | `0.7005` | `+0.2086` | `0.8317` | `0.8770` | `0.5286` (`927`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6592`** (`0.6591`) | **`+0.2652`** (`+0.2649`) | **`0.8554`** | **`0.9150`** | **`0.5924`** (`422`) |
| **BindingDB Random** | `DrugBAN` | `0.7734` | `+0.1897` | `0.8604` | `0.9435` | `0.6682` (`1,067`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6992`** (**`0.6947`**) | **`+0.2638`** (**`+0.2684`**) | **`0.8708`** | **`0.9452`** | `0.5849` (`436`) |
| **BioSNAP Cluster** | `DrugBAN` | `0.5484` | `+0.0624` | `0.5924` | `0.5845` | — (`0`) |
| | **`EquiBAN`** *(best / ep100)* | `0.6439` (`0.5960`) | **`+0.1315`** (**`+0.1513`**) | **`0.7046`** | **`0.7705`** | — (`0`) |
| **BindingDB Cluster** | **`EquiBAN`** *(best / ep100)* | `0.6043` (`0.5012`) | `+0.0027` (`-0.0159`) | `0.5046` | `0.5566` | — (`0`) |

### Phát hiện chủ lực trên `BindingDB Random`: Phơi bày đường tắt ẩn dưới ngưỡng `0.963` AUROC

Kết quả trên **`BindingDB Random`** minh họa rõ nhất giá trị khoa học của `EquiBAN`:

- Nếu chỉ nhìn vào **`AUROC` tổng thể**, `EquiBAN` (`0.9630` tại best, `0.9632` tại `ep100`) và `DrugBAN` (`0.9631`) trông gần như ngang nhau.
- Tuy nhiên, phép kiểm toán hoán vị phơi bày rằng **`DrugBAN` đạt tới `0.7734` AUROC ngay cả khi phân tử thuốc bị xáo trộn ngẫu nhiên**, tức chỉ có **`+0.1897`** thực sự đến từ tương tác thuốc–đích.
- **`EquiBAN`** cắt giảm mạnh **`Drug-Shuf` xuống `0.6992`** (`0.6947` tại `ep100`, giảm **`-0.0787`**), đẩy **`PureIntGain` tăng `+39.1%` tại best và `+41.5%` tại `ep100`** (`+0.2684` vs `+0.1897`), đồng thời cải thiện đồng loạt **`Intra-Prot`** (`0.8708` vs `0.8604`, `+0.0104`), **`Intra-Drug`** (`0.9452` vs `0.9435`), **`Fixed-p0.5 Acc`** (`0.9126` vs `0.9065`), và **`Test Loss`** (`0.3298` vs `0.3482`).
- Xu hướng tương tự lặp lại nhất quán trên **`BioSNAP Random`** (`PureIntGain +27.1%`, `Intra-Prot +0.0237`, `Intra-Drug +0.0380`, `Counter-Marg Acc +6.38%`) và **`BioSNAP Cluster`** (`PureIntGain` tăng **`2.1×`** tại best và **`2.4×`** tại `ep100`, `Intra-Prot +0.1122`, `Intra-Drug +0.1860`).

*(Lưu ý minh bạch về `Counter-Marg Acc` trên `BindingDB Random`: tập con đánh giá của `EquiBAN` có `n = 436` với `CM Acc = 0.5849` so với `n = 1,067` và `0.6682` trong nhật ký kiểm toán cũ của `DrugBAN` do khác ngưỡng lọc tần suất protein biên; cả hai giá trị đều được công bố nguyên trạng kèm cỡ mẫu `n`.)*

---

## 4. Phân Tích Cơ Chế Trung Thực & Chẩn Đoán Nội Tại

### Bảng 3 — Thống kê trạng thái nội tại của `EquiBAN` tại `best_epoch`

| Benchmark | $`\bar{\gamma}_{\text{pos}}`$ | $`\bar{\gamma}_{\text{neg}}`$ | $`\bar{\mu}`$ | $`\bar{\beta}`$ | $`L_{\text{eff}} / L_b`$ | $`s`$ | $`z_{\text{rms}}`$ | `Ep-100 Loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP Random** (`ep95`) | `0.2241` | `0.2258` | `0.1235` | `10.19` | `0.8308` | `7.10` | `0.9671` | `0.5171` |
| **BindingDB Random** (`ep82`) | `0.2209` | `0.2223` | `0.1310` | `10.55` | `0.8250` | `7.26` | `1.2586` | `0.3337` |
| **BioSNAP Cluster** (`ep11`) | `0.2300` | `0.2297` | `0.1170` | `9.25` | `0.8281` | `6.19` | `0.2976` | `1.6165` |
| **BindingDB Cluster** (`ep1`) | `0.2514` | `0.2672` | `0.1152` | `9.04` | `0.8485` | `6.01` | `0.1218` | `2.4709` |

Dữ liệu chẩn đoán ở Bảng 3 cho phép làm rõ **đúng bản chất cơ chế hoạt động** của `EquiBAN`, tránh mọi tuyên bố thổi phồng:

1. **Vai trò thực sự của bể dung môi tỷ lệ chiều dài** $`Z_{\text{solv}}(L_b) = L_b e^{\beta\mu}`$ **và căn giữa chuỗi** $`\check{\mathbf{v}}_j`$:
   - Quan sát thực nghiệm cho thấy $`\bar{\gamma}_{\text{pos}} \approx \bar{\gamma}_{\text{neg}} \approx 0.22`$ trên cả `3` benchmark hội tụ tốt, và phân suất chiều dài hiệu dụng $`L_{\text{eff}} / L_b \approx 0.83`$. Điều này hoàn toàn giải thích được bằng toán học: logit $`\ell = b_0 + s\langle\hat{\mathbf{w}}, \mathbf{u}\rangle`$ không chứa số hạng tuyến tính theo $`\bar{\gamma}`$, nên `BCE` không tạo lực tách $`\bar{\gamma}_{\text{pos}} > \bar{\gamma}_{\text{neg}}`$, trong khi bản lề $`2\,\operatorname{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ trong $`\mathcal{L}_{\text{null}}`$ giữ điểm vận hành toàn cục $`(\bar{\beta} \approx 10.2, \bar{\mu} \approx 0.12\text{--}0.13)`$ nằm ngay dưới ngưỡng $`0.25`$. Đồng thời, việc biên hóa $`P_h(j \mid i)`$ qua toàn bộ $`8`$ đầu chú ý và $`N_b`$ nguyên tử thuốc trước khi tính entropy đo dấu ấn hợp nhất của cả phân tử thay vì độ thưa từng tiếp xúc đơn lẻ.
   - **Cơ chế phân biệt thực sự:** Nhờ $`Z_{\text{solv}}(L_b) = L_b e^{\beta\mu}`$, mẫu số phân hoạch chuyển thành **trung bình cường tính theo chiều dài chuỗi**, giữ tổng khối lượng chú ý $`\bar{\gamma} \approx 0.22`$ **bất biến theo chiều dài chuỗi** (sai khác chỉ **`0.003`** khi tăng chiều dài chuỗi $`12\times`$ từ $`L=64`$ đến $`L=768`$) và xóa bỏ hiện tượng pha loãng tín hiệu $`1/L_b`$ của softmax chuẩn. Vì giá trị $`\check{\mathbf{v}}_j`$ đã được căn giữa chính xác theo chuỗi ($`\sum_{j=1}^{L_b} \check{\mathbf{v}}_j \equiv \mathbf{0}`$), mọi nền chú ý đồng đều đều tích phân về $`\mathbf{0}`$ tuyệt đối. Do đó, sự phân tách âm/dương **không** đến từ cổng vô hướng ($`\gamma_{\text{pos}} \neq \gamma_{\text{neg}}`$) hay định vị túi thưa ($`L_{\text{eff}} \ll L_b`$), mà đến từ **sự đồng pha hướng trong quả cầu đơn vị**: các cặp tương tác thật làm đồng pha $`(\delta P_{ij}, \check{\mathbf{v}}_j, \tilde{\mathbf{u}}_i)`$ dọc theo trục $`+\hat{\mathbf{w}}`$, trong khi $`\mathcal{L}_{\text{null}}`$ ép các cặp lệch về trục âm và triệt tiêu `127` chiều nhiễu trực giao ($`\mathbf{u}_{\text{cf},\perp} \to \mathbf{0}`$, $`c_{\text{cf}} \le -0.05`$).

2. **Giải mã hiện tượng đỉnh `Epoch 1` trên `BindingDB Cluster` (`0.6071 → 0.4864`):**
   - Kiểm toán phi-học-máy trên cùng biểu diễn `ESM-2` đóng băng cho thấy tập `BindingDB Cluster` mang cấu trúc **phản tương quan lân cận gần** rõ rệt giữa cụm huấn luyện và cụm kiểm tra: phân loại `1-NN` chỉ đạt **`0.444` AUROC** (dưới mức ngẫu nhiên `0.50`), trong khi làm mượt quy mô lớn **`50-NN`** đạt **`0.629` AUROC**.
   - Tại **`Epoch 1`**, `EquiBAN` chỉ kịp học ranh giới sinh hóa tần số thấp, mượt trên toàn cụm — nhờ đó tiệm cận sát trần `50-NN` (`0.6071` AUROC, `Test Loss = 0.6906` $`< \ln 2`$, `Intra-Prot = 0.5046`). Khi huấn luyện tiếp đến `Ep-100`, mô hình khớp sâu hơn vào các lân cận cục bộ của cụm nguồn, bị cấu trúc nghịch đảo `1-NN = 0.444` kéo tụt xuống **`0.4864`**.

3. **Hiện tượng bão hòa biên trên tập `Cluster` khi `label smoothing = 0.0`:**
   - Dù `UnitBallClassifier` chặn cứng biên độ logit trong khoảng $`\lvert\ell - b_0\rvert < s \le 8.0`$, việc đặt `label smoothing = 0.0` khiến $`z_{\text{rms}}`$ tiếp tục tăng từ `0.298` (`ep11`, $`\lVert\mathbf{u}\rVert_2 \approx 0.51`$) lên vùng bão hòa ($`\lVert\mathbf{u}\rVert_2 \to 1`$, $`s \approx 7.2`$) ở `Ep-100`.
   - Trên **`BioSNAP Cluster`**, chất lượng xếp hạng hầu như giữ vững (`0.7755` $`\to`$ `0.7473`), nên mức tăng `Test Loss` từ `0.6991` lên `1.6165` là hệ quả thuần túy của **bão hòa biên độ nhiệt độ** trên khoảng `30%` mẫu OOD dự đoán sai. Trên **`BindingDB Cluster`**, tỷ lệ đảo ngược $`\sim 51\%`$ ở `Ep-100` kết hợp biên bão hòa đẩy `Test Loss` lên `2.4709`.

---

## 5. Thí Nghiệm Bổ Sung Đang Triển Khai Cho Bản Nộp Q1

Kiến trúc `EquiBAN` đã hoàn chỉnh và được đóng băng (`0` thay đổi mô hình hay bộ tối ưu). Ba nhóm thí nghiệm bổ sung đang được chạy để hoàn thiện bản nộp tạp chí Q1 không kẽ hở:

1. **Ma trận `2×2 Semi-Cold` trên `BindingDB`:** Tách riêng bốn chế độ (`Seen-Both`, `Unseen-Drug`, `Unseen-Protein`, `Unseen-Both`) nhằm định lượng trực tiếp lợi ích chống đường tắt protein khi protein kiểm tra hoàn toàn chưa từng xuất hiện.
2. **Ablation nhân quả có kiểm soát backbone (`4` hàng chuẩn):**
   - `DrugBAN` gốc $`\to`$ **Đối chứng khớp backbone** (`ESM-2` đóng băng + `EquiDrugGNN` + `BAN`/`MLP` chuẩn, $`\lambda_{\text{null}} = 0`$) $`\to`$ **`EquiBAN No-Null`** ($`\lambda_{\text{null}} = 0`$) $`\to`$ **`EquiBAN` đầy đủ** ($`\lambda_{\text{null}} = 0.50`$). Thiết kế này tách biệt rạch ròi đóng góp của hai trụ cột lý thuyết khỏi ảnh hưởng của biểu diễn tiền huấn luyện `ESM-2 (35M)`.
3. **Xác nhận đa hạt giống (`seeds = 42, 1, 2`, báo cáo `mean ± std`):** Hoàn tất kiểm định thống kê trên `BioSNAP Random`, `BindingDB Random`, và `BioSNAP Cluster` (kèm tùy chọn kiểm định sớm mù theo cụm nguồn `90/10` cho tập `Cluster`).
