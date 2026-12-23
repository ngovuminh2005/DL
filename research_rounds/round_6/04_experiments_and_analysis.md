# Báo Cáo Thực Nghiệm, Kiểm Toán Kháng Đường Tắt Và Phân Tích Cơ Chế: `EquiBAN` vs. `DrugBAN`

**Phạm vi báo cáo:** Đánh giá thực nghiệm độc lập và toàn diện kiến trúc **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*) đối chiếu trực tiếp với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trên bốn benchmark chuẩn (`BioSNAP Random`, `BindingDB Random`, `BioSNAP Cluster`, `BindingDB Cluster`), kết hợp kiểm chứng độ ổn định đa hạt giống, bộ chỉ số kháng đường tắt và phân tích trung thực các biến nội tại của mô hình.

---

## 1. Thiết Lập Thực Nghiệm Công Bằng Và Minh Bạch

Để phép đối chiếu với **`DrugBAN`** gốc hoàn toàn trực diện và tái lập được:

| Hạng mục cấu hình | `DrugBAN` gốc (Bai et al., 2023) | `EquiBAN` (Đề xuất) |
|---|---|---|
| **Số tham số huấn luyện** | `1,071,366` | **`1,045,626`** (`-2.4%`) + **`ESM-2 (35M)` đóng băng** (lưu ngoài tham số/buffer) |
| **Chuẩn hóa lô & trạng thái lưu trữ** | `10` lớp `BatchNorm1d`, `30` buffers | **`0` `BatchNorm`, `0` buffers đăng ký** (đầu ra độc lập `100%` với các mẫu khác trong batch) |
| **Bộ tối ưu hóa & tốc độ học** | `Adam`, `LR = 5e-5` | `AdamW` (`2` nhóm `DECAY`/`NO_DECAY`), đồng nhất **`LR = 5e-5`** cho mọi tham số |
| **Lịch huấn luyện** | `100` epochs, `seed = 42` | `100` epochs, warmup tuyến tính `3` epochs + cosine, `Grad Clip = 2.0`, `EMA = 0.995`, `label smoothing = 0.0` |
| **Cấu hình `Random` / `Cluster`** | `Random`: `BS = 64`; `Cluster` (Non-DA): `BS = 32` | `Random`: `BS = 64`, `WD = 0.01`; `Cluster`: `BS = 32`, `WD = 0.05` (`DataLoader` xáo trộn chuẩn) |

> **Hai nguyên tắc minh bạch trong báo cáo kết quả:**
> 1. Trên hai tập **`Cluster`** (`BioSNAP Cluster` và `BindingDB Cluster`), mã nguồn `DrugBAN` gốc ở chế độ không thích nghi miền (`DA.TASK = True, DA.USE = False`) không tách tệp `val.csv` riêng mà chọn `best_epoch` trên tập đích. Để vừa so sánh đồng quy chuẩn với Bai et al. (2023) vừa loại bỏ hoàn toàn lợi thế dừng sớm, **Bảng 1a và 1b luôn báo cáo song song cả `Best Epoch` lẫn kết quả tại `Epoch 100` (`Ep-100`, không dừng sớm)**.
> 2. Bên cạnh `Acc` tính theo ngưỡng tối ưu `F1` kế thừa từ mã gốc `DrugBAN`, bảng kết quả báo cáo đồng thời **`Fixed-p0.5 Acc`** tại ngưỡng xác suất cố định `p = 0.5`.

---

## 2. Kết Quả Chuẩn Trên 4 Benchmark Và Độ Ổn Định Đa Hạt Giống

![EquiBAN vs DrugBAN 4-Benchmark Dynamics](figures/equiban_vs_drugban_4bench.png)

### Bảng 1a — Hiệu năng phân lớp, hiệu chuẩn xác suất và độ ổn định cuối huấn luyện (`seed = 42`)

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

*(Tham chiếu bài báo Bai et al., 2023: `BioSNAP Random AUROC = 0.903 ± 0.005`, `BindingDB Random AUROC = 0.960 / Acc = 0.904 ± 0.004`, `BioSNAP Cluster Non-DA = 0.654 ± 0.023 / DA = 0.684`, `BindingDB Cluster Non-DA = 0.575 ± 0.025 / DA = 0.604`.)*

### Bảng 1b — Độ ổn định đa hạt giống (*Multi-Seed Consistency*)

| Benchmark (`EquiBAN`) | Hạt giống | AUROC | Ep-100 AUROC | AUPRC | Fixed-p0.5 Acc | PureIntGain ($`\Delta_{\text{int}}`$) | Intra-Prot / Intra-Drug |
|---|---|---:|---:|---:|---:|---:|---:|
| **BioSNAP Cluster** (`3` seeds) | `seeds = 42, 1, 2` (`mean ± std`) | **`0.7784 ± 0.0128`** | **`0.7611 ± 0.0123`** | **`0.7962 ± 0.0171`** | `0.6942 ± 0.0284` | **`+0.1557 ± 0.0255`** | `0.7193 ± 0.0460` / `0.7685 ± 0.0236` |
| **BioSNAP Random** (`2` seeds) | `seed = 42` (`best ep 95`) | `0.9244` | `0.9241` | `0.9261` | `0.8675` | `+0.2652` | `0.8554` / `0.9150` |
| | `seed = 1` (`best ep 66`) | `0.9213` | `0.9223` | `0.9214` | `0.8627` | `+0.2675` (`ep100: +0.2711`) | `0.8426` / `0.9048` |

### Nhận xét định lượng từ Bảng 1a & 1b

1. **Thắng lợi rõ rệt trên `BioSNAP Random` và `BioSNAP Cluster`:**
   - Trên **`BioSNAP Random`**, `EquiBAN` vượt `DrugBAN` trên mọi thước đo: `+0.0153` `AUROC`, `+0.0135` `AUPRC`, `+2.97%` `Acc` (**giảm `18.4%` tỷ lệ lỗi tương đối**), đồng thời cắt **`-28.9%` `Test Loss`** (`0.5151` so với `0.7241` — mức vượt cả đoán mù `ln 2 ≈ 0.6931` của `DrugBAN`) và giảm **`-17.5%` `ECE`** (`0.0995` so với `0.1206`). Hạt giống thứ hai (`seed = 1`) khẳng định sự ổn định với `AUROC = 0.9213` (`Ep-100 = 0.9223`) và `Test Loss = 0.5131`.
   - Trên **`BioSNAP Cluster`**, thống kê `3` hạt giống đạt **`AUROC = 0.7784 ± 0.0128`** (`[0.7755, 0.7673, 0.7923]`) và **`AUPRC = 0.7962 ± 0.0171`**. Ngay cả ở **`Epoch 100` không dừng sớm**, `EquiBAN` đạt **`0.7611 ± 0.0123`** (`seed = 42`: `0.7473`), vẫn bỏ xa đỉnh tốt nhất của `DrugBAN` (`0.6369`) hơn `+0.11` đến `+0.12` `AUROC`.
2. **Không suy giảm cuối huấn luyện trên phân hoạch `Random`:** Khoảng cách giữa đỉnh và `Epoch 100` (`CollapseGap`) gần như bằng `0` trên cả `BioSNAP Random` (`+0.0003`) lẫn `BindingDB Random` (`-0.0002`, đạt `0.9632` `AUROC` và `0.9544` `AUPRC` ở `Ep-100`).
3. **Các điểm đánh đổi được báo cáo trung thực:** Trên `BindingDB Random`, `EquiBAN` cải thiện `AUPRC`, `Fixed-p0.5 Acc` (`0.9126` so với `0.9065`) và `Test Loss` (`0.3298` so với `0.3482`, `-5.3%`), nhưng có `ECE` cao hơn nhẹ (`0.0619` so với `0.0563`). Trên `BindingDB Cluster`, `EquiBAN` đạt đỉnh tại `Epoch 1` (`0.6071`, `Test Loss = 0.6906 < ln 2`) rồi giảm về `0.4864` ở `Epoch 100` (giải thích ở Mục 4).

---

## 3. Kiểm Toán Kháng Đường Tắt (*Shortcut-Free Evaluation Suite*)

![EquiBAN Shortcut-Free Audit](figures/equiban_shortcut_free_audit.png)

Để kiểm tra xem điểm số của mô hình đến từ tương tác thuốc–đích thực chất hay từ việc nhớ tần suất nhãn protein, chúng tôi đo năm chỉ số kháng đường tắt: `Drug-Shuf AUROC` ($`\downarrow`$, tráo ngẫu nhiên thuốc qua `3` hạt giống), `Pure Interaction Gain` ($`\Delta_{\text{int}} = \mathrm{AUROC}_{\text{obs}} - \max(\mathrm{Drug\text{-}Shuf}, \mathrm{Prot\text{-}Shuf})`$, $`\uparrow`$), xếp hạng nội nhóm `Intra-Protein AUROC` ($`\uparrow`$) và `Intra-Drug AUROC` ($`\uparrow`$), cùng độ chính xác trái xu hướng biên `Counter-Marginal Acc` ($`\uparrow`$).

### Bảng 2 — Đối chiếu Kháng Đường Tắt (`EquiBAN` vs. `DrugBAN`, `seed = 42`)

| Benchmark | Mô hình | Drug-Shuf ($`\downarrow`$) | $`\Delta_{\text{int}}`$ (`PureIntGain`, $`\uparrow`$) | Intra-Prot ($`\uparrow`$) | Intra-Drug ($`\uparrow`$) | Counter-Marg Acc (`n`) |
|---|---|---:|---:|---:|---:|---:|
| **BioSNAP Random** | `DrugBAN` | `0.7005` | `+0.2086` | `0.8317` | `0.8770` | `0.5286` (`927`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6592`** (`0.6591`) | **`+0.2652`** (`+0.2649`) | **`0.8554`** | **`0.9150`** | **`0.5924`** (`422`) |
| **BindingDB Random** | `DrugBAN` | `0.7734` | `+0.1897` | `0.8604` | `0.9435` | `0.6682` (`1,067`) |
| | **`EquiBAN`** *(best / ep100)* | **`0.6992`** (**`0.6947`**) | **`+0.2638`** (**`+0.2684`**) | **`0.8708`** | **`0.9452`** | `0.5849` (`436`) |
| **BioSNAP Cluster** | `DrugBAN` | `0.5484` | `+0.0624` | `0.5924` | `0.5845` | — (`0`) |
| | **`EquiBAN`** *(best / ep100)* | `0.6439` (`0.5960`) | **`+0.1315`** (**`+0.1513`**) | **`0.7046`** | **`0.7705`** | — (`0`) |
| **BindingDB Cluster** | **`EquiBAN`** *(best / ep100)* | `0.6043` (`0.5012`) | `+0.0027` (`-0.0159`) | `0.5046` | `0.5566` | — (`0`) |

### Phát hiện trung tâm: Phơi bày đường tắt ẩn dưới ngưỡng `0.963` `AUROC` trên `BindingDB Random`

- Trên **`BindingDB Random`**, dù `AUROC` tổng thể của `DrugBAN` (`0.9631`) và `EquiBAN` (`0.9630` / `ep100: 0.9632`) ngang nhau, `DrugBAN` đạt tới **`0.7734` `AUROC` khi phân tử thuốc bị xáo trộn hoàn toàn**, chỉ để lại `+0.1897` cho tương tác thực.
- Nhờ cơ chế lọc chú ý nền và phạt ghép lệch cặp nội batch, **`EquiBAN` hạ `Drug-Shuf` xuống `0.6992` (`ep100: 0.6947`, giảm `-0.0787`)**, đẩy **`PureIntGain` tăng `+39.1%` ở `best_epoch` và `+41.5%` ở `ep100`** (`+0.2684` so với `+0.1897`), đồng thời nâng `Intra-Prot` từ `0.8604` lên **`0.8708`** và `Intra-Drug` từ `0.9435` lên **`0.9452`**.
- Cùng quy luật đó diễn ra rõ nét trên **`BioSNAP Random`** (`PureIntGain +27.1%`, `Intra-Prot +0.0237`, `Intra-Drug +0.0380`, `Counter-Marginal Acc` tăng từ `52.86%` lên `59.24%`) và **`BioSNAP Cluster`** (`PureIntGain` tăng gấp **`2.1×`** tại đỉnh và **`2.4×`** tại `ep100`, `Intra-Prot +0.1122`, `Intra-Drug +0.1860`).

*(Lưu ý minh bạch: trên `BindingDB Random`, nhóm mẫu tính `Counter-Marginal Acc` của `EquiBAN` có `n = 436` đạt `0.5849`, trong khi bản kiểm toán lưu trữ của `DrugBAN` có `n = 1,067` đạt `0.6682` do khác ngưỡng lọc tần suất protein biên; cả hai được giữ nguyên kèm cỡ mẫu `n`.)*

---

## 4. Phân Tích Cơ Chế Trung Thực Từ Các Biến Nội Tại

### Bảng 3 — Giá trị các biến nội tại của `EquiBAN` tại `best_epoch`

| Benchmark | $`\bar{\gamma}_{\text{pos}}`$ | $`\bar{\gamma}_{\text{neg}}`$ | $`\bar{\mu}`$ | $`\bar{\beta}`$ | $`L_{\text{eff}} / L_b`$ | $`s`$ | $`z_{\text{rms}}`$ | `Ep-100 Loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioSNAP Random** (`ep95`) | `0.2241` | `0.2258` | `0.1235` | `10.19` | `0.8308` | `7.10` | `0.9671` | `0.5171` |
| **BindingDB Random** (`ep82`) | `0.2209` | `0.2223` | `0.1310` | `10.55` | `0.8250` | `7.26` | `1.2586` | `0.3337` |
| **BioSNAP Cluster** (`ep11`) | `0.2300` | `0.2297` | `0.1170` | `9.25` | `0.8281` | `6.19` | `0.2976` | `1.6165` |
| **BindingDB Cluster** (`ep1`) | `0.2514` | `0.2672` | `0.1152` | `9.04` | `0.8485` | `6.01` | `0.1218` | `2.4709` |

Số liệu Bảng 3 giúp định vị chính xác cơ chế vật lý–toán học thực tế của `EquiBAN`:

1. **Đồng pha hướng trong cầu đơn vị (không thổi phồng thành định vị túi gắn 3D thưa):**
   - Trên ba benchmark hội tụ ổn định, xác suất gắn trung bình của cặp dương và cặp âm xấp xỉ nhau ($`\bar{\gamma}_{\text{pos}} \approx \bar{\gamma}_{\text{neg}} \approx 0.22\text{--}0.23`$) và tỷ lệ chiều dài hiệu dụng đạt $`L_{\text{eff}} / L_b \approx 0.83`$. Nguyên nhân toán học rất rõ ràng: logit $`\ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle`$ không cộng trực tiếp số hạng $`\bar{\gamma}_b`$, nên hàm `BCE` không ép $`\bar{\gamma}_{\text{pos}} \gt \bar{\gamma}_{\text{neg}}`$, còn bản lề $`2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ giữ điểm làm việc chung nằm ngay dưới `0.25`. Đồng thời, entropy của phân bố chú ý gộp qua `8` đầu và $`N_b`$ nguyên tử thuốc đo vùng phủ hợp nhất toàn phân tử chứ không phải tiếp xúc thưa đơn lẻ.
   - Sức mạnh thực sự của Cơ chế 1 nằm ở chỗ: trạng thái dung môi $`Z_{\text{solv}} = L_b \exp(\beta_h \mu_h)`$ giữ tổng khối lượng chú ý $`\bar{\gamma}`$ bất biến theo chiều dài protein (khử pha loãng $`1 / L_b`$), còn phép trừ trung bình chuỗi trên giá trị ($`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$) triệt tiêu hoàn toàn mọi nền chú ý đồng đều. Khi cặp thuốc–protein tương thích thật, các độ lệch chú ý $`\delta P_{ij}`$ nhân với $`\check{\mathbf{v}}_j`$ và $`\tilde{\mathbf{u}}_i`$ cộng hưởng cùng hướng dọc theo trục $`+\hat{\mathbf{w}}`$, trong khi Cơ chế 2 xóa `127` chiều trực giao và giữ các cặp không tương tác ở nửa cầu âm ($`c_{\text{cf}} \le -0.05`$).
2. **Giải thích đỉnh `Epoch 1` trên `BindingDB Cluster` (`0.6071 -> 0.4864`):** Kiểm toán `k-NN` trên đặc trưng `ESM-2 (35M)` đóng băng cho thấy tập `BindingDB Cluster` có tính phản tương quan lân cận gần giữa cụm nguồn và cụm đích (`1-NN = 0.444` so với `50-NN = 0.629`). Ở `Epoch 1`, mô hình mới học ranh giới sinh hóa quy mô rộng nên tiệm cận mức `50-NN` (`0.6071`, `Loss = 0.6906 < ln 2`); khi học tiếp đến `Epoch 100`, mô hình bám sâu vào lân cận cụm huấn luyện nên bị cấu trúc đảo nhãn `1-NN` kéo xuống `0.4864`.
3. **Bão hòa biên độ tự tin trên tập `Cluster` khi `label smoothing = 0.0`:** Trên `BioSNAP Cluster`, dù `AUROC` ở `Epoch 100` giữ rất vững (`0.7473`, 3-seed `0.7611 ± 0.0123`), việc đặt `label smoothing = 0.0` đẩy $`z_{\text{rms}}`$ tăng dần từ `0.2976` (`ep11`) lên cận biên cầu đơn vị ($`\lVert\mathbf{u}\rVert_2 \to 1`$) ở `ep100`, làm `Test Loss` tăng từ `0.6991` lên `1.6165` trên khoảng `30%` mẫu OOD dự đoán sai.

---

## 5. Kết Nối Sang Bước Kiểm Chứng Nhân Quả Và Ngoại Suy Bán Lạnh

Để khép kín hoàn toàn lập luận nhân quả — chứng minh những cải thiện trên đến từ hai cơ chế thiết kế của `EquiBAN` chứ không chỉ từ đặc trưng `ESM-2 (35M)` đóng băng, đồng thời đo trực tiếp tính bất biến chiều dài trên dải `18.75×` và hiệu năng khi gặp protein/thuốc mới hoàn toàn — toàn bộ kết quả đối chứng khớp backbone (`BackboneControl`, `EquiBAN No-Null`, `EquiBAN Full`) và đánh giá `BindingDB 2×2 Semi-Cold` được trình bày chi tiết tại [06_causal_ablations_and_semicold.md](06_causal_ablations_and_semicold.md).
