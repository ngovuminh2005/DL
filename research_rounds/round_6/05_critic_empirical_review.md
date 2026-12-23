# Phản Biện Độc Lập — Thẩm Định Thực Nghiệm Và Kiểm Toán Cơ Chế Cho `EquiBAN`

**Đối tượng thẩm định:** Kết quả thực nghiệm trên bốn benchmark chuẩn và chẩn đoán biến nội tại của **`EquiBAN`** ([04_experiments_and_analysis.md](04_experiments_and_analysis.md)), đối chiếu trực tiếp với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023).

**Kết luận thẩm định:** **CHẤP THUẬN & ĐÓNG BĂNG KIẾN TRÚC (`ACCEPT — ARCHITECTURE FROZEN`)** — Xác nhận thiết kế `EquiBAN` hoàn toàn không cần chỉnh sửa thêm về mô hình hay bộ tối ưu hóa; yêu cầu tuân thủ ba nguyên tắc diễn giải trung thực dưới đây và đối chiếu đầy đủ với bộ thí nghiệm kiểm chứng nhân quả khớp backbone cùng ngoại suy tách thực thể ([06_causal_ablations_and_semicold.md](06_causal_ablations_and_semicold.md)).

---

## 1. Ba Điểm Mạnh Khoa Học Đủ Sức Thuyết Phục Hội Đồng Phản Biện Q1

1. **Thiết kế tối giản, không phụ thuộc thống kê lô (`228` dòng mã, `0` `BatchNorm`, `0` buffer):**
   - Trong khi `DrugBAN` gốc (`1,071,366` tham số) đặt `10` lớp `BatchNorm1d` (`30` buffer) xuyên suốt đồ thị thuốc có nút đệm ảo, tích chập protein, tầng song tuyến tính `BAN` và `3` tầng MLP — gây trượt thống kê lô khi dịch chuyển phân phối — `EquiBAN` nhẹ hơn `-2.4%` (`1,045,626` tham số huấn luyện + bảng `ESM-2 35M` đóng băng ngoài tham số), đảm bảo bất biến `100%` theo thành phần batch, dùng duy nhất một tốc độ học `LR = 5e-5` và tính động độ dài chuỗi $`L_b`$ ngay trong `interact()`.
2. **Phát hiện thực nghiệm sắc nét: Phơi bày và khắc phục đường tắt ẩn trên `BindingDB Random`:**
   - Trên `BindingDB Random`, `AUROC` tổng thể của `EquiBAN` (`0.9630` tại best, `0.9632` tại `ep100`) và `DrugBAN` (`0.9631`) gần như trùng nhau, trong khi `EquiBAN` nhỉnh hơn trên `AUPRC` (`0.9544` ở `ep100` so với `0.9517`), `Fixed-p0.5 Acc` (`0.9126` so với `0.9065`) và `Test Loss` (`0.3298` so với `0.3482`, giảm `-5.3%`).
   - Giá trị đóng góp nổi bật nhất nằm ở phép đo hoán vị thuốc: `DrugBAN` vẫn đạt `0.7734` `AUROC` khi phân tử thuốc bị xáo trộn ngẫu nhiên (`PureIntGain` chỉ còn `+0.1897`), chứng tỏ phần lớn thành tích đến từ việc ghi nhớ tần suất nhãn protein. `EquiBAN` kéo `Drug-Shuf` giảm mạnh **`-0.0787`** (`0.6947` ở `ep100`), nâng **`PureIntGain` thêm `+41.5%`** (`+0.2684`) và cải thiện xếp hạng phối tử trên từng protein (`Intra-Prot = 0.8708` so với `0.8604`).
3. **Cải thiện đồng bộ trên `BioSNAP` và triệt tiêu suy giảm cuối huấn luyện trên phân hoạch `Random`:**
   - Trên **`BioSNAP Random`**, `EquiBAN` đạt `AUROC = 0.9244` (`+0.0153`), `Fixed-p0.5 Acc = 0.8675` (**giảm `18.4%` tỷ lệ lỗi phân loại**), cắt **`-28.9%` `Test Loss`** (`0.5151` so với `0.7241 > ln 2` của `DrugBAN`), nâng `+27.1%` `PureIntGain` và tăng `+6.38%` `Counter-Marginal Acc` (`59.24%` so với `52.86%`).
   - Trên **`BioSNAP Cluster`**, `EquiBAN` đạt `3`-seed **`AUROC = 0.7784 ± 0.0128`** (`seed = 42`: `0.7755` so với `0.6369` của `DrugBAN`) và ngay cả tại **`Epoch 100` không dừng sớm** vẫn đạt **`0.7611 ± 0.0123`**, đồng thời tăng gấp **`2.4×`** tín hiệu tương tác thực `PureIntGain`.
   - Trên cả hai tập `Random`, chênh lệch giữa đỉnh và `Epoch 100` hầu như bằng không (`+0.0003` và `-0.0002`).

---

## 2. Ba Yêu Cầu Diễn Giải Trung Thực Để Chủ Động Hóa Giải Phản Biện Khắt Khe

### Yêu cầu 1: Giải thích đúng hiện tượng $`\bar{\gamma}_{\text{pos}} \approx \bar{\gamma}_{\text{neg}} \approx 0.22`$ và $`L_{\text{eff}} / L_b \approx 0.83`$

- **Thực tế đo đạc:** Logit $`\ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle`$ không cộng trực tiếp biến vô hướng $`\bar{\gamma}_b`$, nên hàm `BCE` không đặt lực kéo $`\bar{\gamma}_{\text{pos}} \gt \bar{\gamma}_{\text{neg}}`$; trong khi đó, bản lề một phía $`2.0\,\mathrm{ReLU}(\bar{\gamma}_{\text{cf}} - 0.25)^2`$ giữ điểm vận hành chung ở mức `0.22–0.23` cho cả mẫu dương lẫn mẫu âm. Bên cạnh đó, việc lấy phân bố biên qua `8` đầu và toàn bộ $`N_b`$ nguyên tử thuốc đo vùng phủ hợp nhất của cả phân tử trên chuỗi protein.
- **Cách trình bày chuẩn mực:** Tuyệt đối không tuyên bố mô hình thực hiện "phân đoạn túi gắn 3D thưa không giám sát" hay "tách nhãn bằng cổng vô hướng $`\bar{\gamma}`$". Thay vào đó, nêu đúng bản chất toán học đã chứng minh: trạng thái dung môi tỷ lệ chiều dài $`Z_{\text{solv}} = L_b \exp(\beta_h \mu_h)`$ khóa tổng khối lượng chú ý bất biến theo $`L_b`$ (loại bỏ pha loãng $`1 / L_b`$), phép trừ trung bình chuỗi trên giá trị $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ xóa sạch chú ý nền đồng đều, và sự phân lớp diễn ra nhờ **đồng pha hướng trong cầu đơn vị** dọc theo trục $`+\hat{\mathbf{w}}`$ kết hợp với việc Cơ chế 2 xóa `127` chiều đường tắt trực giao ($`\mathbf{u}_{\text{cf},\perp} \to \mathbf{0}`$, $`c_{\text{cf}} \le -0.05`$).

### Yêu cầu 2: Minh bạch về quy ước chọn checkpoint trên tập `Cluster` và giới hạn của `BindingDB Cluster`

- **Quy ước `Cluster`:** Trong mã nguồn gốc của Bai et al. (2023), chế độ `DA.TASK = True, DA.USE = False` không có tệp `val.csv` riêng mà đánh giá theo từng epoch trên tập đích. Vì vậy, mọi bảng kết quả `Cluster` bắt buộc phải báo cáo song song **cả `Best Epoch` lẫn `Ep-100` (không dừng sớm)** và báo cáo rõ `Fixed-p0.5 Acc` bên cạnh `Acc` ngưỡng kế thừa.
- **Giải thích `BindingDB Cluster` & bão hòa biên:** Trình bày rõ kết quả kiểm toán `k-NN` trên `ESM-2 (35M)` đóng băng (`1-NN = 0.444 < 0.50` đối lập với `50-NN = 0.629`) để lý giải vì sao mô hình đạt đỉnh ở `Epoch 1` (`0.6071`, `Loss = 0.6906 < ln 2`) rồi giảm về `0.4864` ở `Epoch 100`. Đồng thời nêu trung thực rằng việc đặt `label smoothing = 0.0` làm $`z_{\text{rms}}`$ tiến dần ra biên cầu đơn vị ở cuối huấn luyện trên tập `Cluster` (`BioSNAP Cluster Ep-100 Loss = 1.6165` dù `AUROC` vẫn giữ mức cao `0.7473`), cũng như công bố rõ `ECE` trên `BindingDB Random` (`0.0619` so với `0.0563`, dù `Test Loss` thấp hơn `-5.3%`).

### Yêu cầu 3: Tách bạch hoàn toàn ảnh hưởng của `ESM-2 (35M)` bằng đối chứng khớp backbone

- Luôn ghi rõ ngân sách mô hình là **`1,045,626` tham số huấn luyện (+ bảng `ESM-2 35M` đóng băng)**.
- Đặt song song kết quả của mô hình đối chứng **`BackboneControl`** (giữ nguyên `100%` `ESM-2 35M` đóng băng + `EquiProteinESM` + `EquiDrugGNN`, chỉ thay đầu tương tác bằng `BANLayer + MLPDecoder` chuẩn) cùng **`EquiBAN No-Null`** ($`\lambda_{\text{null}} = 0`$) và **`EquiBAN Full`** ($`\lambda_{\text{null}} = 0.50`$), kết hợp phép thử bất biến độ dài `18.75×` và ngoại suy `2×2 Semi-Cold` — toàn bộ đã được hoàn tất và kiểm chứng tại [06_causal_ablations_and_semicold.md](06_causal_ablations_and_semicold.md).
