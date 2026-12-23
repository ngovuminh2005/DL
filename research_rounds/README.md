# Nhật Ký Và Mục Lục Các Vòng Nghiên Cứu (`Research Rounds`)

> **Báo cáo tổng hợp cuối cùng:** Xem trực tiếp tại [**`FINAL_REPORT.md`**](../FINAL_REPORT.md) — bản trình bày độc lập, hoàn chỉnh đối chiếu **`EquiBAN`** với **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trên bốn benchmark chuẩn, bộ kiểm toán kháng đường tắt, đối chứng nhân quả khớp backbone trên cả `3/3` benchmark, thống kê đa hạt giống, kiểm định bất biến chiều dài `18.75×` và ngoại suy tách thực thể `2×2 Semi-Cold`.

---

## 1. Mục Tiêu Xuyên Suốt Và Mốc Đối Chiếu Khởi Điểm

Mục tiêu của chuỗi vòng lặp nghiên cứu (*Đề xuất lý thuyết -> Phản biện tiền kiểm -> Cài đặt & kiểm thử Bước 0 -> Thực nghiệm & kiểm toán hậu kiểm*) là tìm ra nguyên nhân gốc rễ khiến các mô hình dự báo tương tác thuốc–đích (DTI) bị phụ thuộc vào đường tắt đơn phương thức phía protein và vỡ hiệu chuẩn trên miền lạ, từ đó tinh lọc thành một kiến trúc tối giản, không dùng `BatchNorm`, vững chắc về mặt toán học và vượt trội toàn diện trên thực nghiệm.

| Benchmark | `DrugBAN` gốc (tái lập / bài báo Bai et al., 2023) | Mốc nội bộ ban đầu (`HaTinh v2.0`, `seed = 42`) | Đích nghiên cứu đặt ra |
|---|---|---|---|
| **BioSNAP Random** | `AUROC 0.9091`, `AUPRC 0.9126`, `Acc 0.8389`, `Loss 0.7241` | `AUROC 0.9288`, `AUPRC 0.9272`, `Acc 0.8667`, `Loss 0.6264` | Nâng đồng thời độ chính xác, hiệu chuẩn xác suất và tín hiệu tương tác thực |
| **BindingDB Random** | `AUROC 0.9631`, `AUPRC 0.9517`, `Acc 0.9065`, `Loss 0.3482` | `AUROC 0.9631`, `AUPRC 0.9519`, `Acc 0.9093`, `Loss 0.3437` | Phơi bày và cắt giảm đường tắt protein dưới bề mặt `0.963` `AUROC` |
| **BioSNAP Cluster** | Non-DA: `0.6369` / `0.6330` / `0.5766` / `Loss 0.7082` (`DA: 0.684`) | `AUROC 0.7895`, `AUPRC 0.7920`, `Acc 0.7089`, `Loss 1.1385` | Giữ `AUROC`/`AUPRC` cao trên miền OOD và kéo `Test Loss` xuống dưới `0.70` |
| **BindingDB Cluster** | Non-DA bài báo: `0.575 ± 0.025` (`DA: 0.604`) | `AUROC 0.6664` (`ep 10 -> 0.6033`), `AUPRC 0.5947`, `Loss 0.7975` | Giải mã bản chất suy giảm trên phép chia cụm và kiểm soát độ tự tin OOD |

---

## 2. Danh Mục Tài Liệu Theo Từng Vòng Nghiên Cứu

### Vòng 6 (`round_6/`) — Kiến Trúc Chốt Độc Lập `EquiBAN` Và Kiểm Chứng Nhân Quả Toàn Diện

*(Vòng 6 tổng kết thành phiên bản độc lập hoàn chỉnh của **`EquiBAN`**: `228` dòng mã PyTorch thuần, `1,045,626` tham số huấn luyện + bảng `ESM-2 35M` đóng băng, `0` `BatchNorm`, `0` buffer đăng ký, tốc độ học đồng nhất `LR = 5e-5`, đối chiếu trực tiếp với `DrugBAN` gốc.)*

- [01_theorist_proposal.md](round_6/01_theorist_proposal.md) — **Cơ sở lý thuyết và đặc tả kiến trúc `EquiBAN`**: Trình bày từ nguyên lý gốc hai cơ chế cốt lõi — (1) chú ý song tuyến tính có trạng thái dung môi tỷ lệ theo chiều dài chuỗi (`GrandCanonicalBAN`, $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, giữ khóa `K` và trừ trung bình chuỗi trên giá trị `V`) ghép với đầu phân loại cầu đơn vị mở (`UnitBallClassifier`, $`r_0 = 0.50`$); và (2) phạt ghép lệch cặp ngay trong batch tách đạo hàm (`Non-Cognate Null-Space Regularization`, `+0` tham số).
- [02_critic_theory_review.md](round_6/02_critic_theory_review.md) — **Phản biện tiền kiểm toán học & tối ưu hóa (`CONDITIONAL GO`)**: Xác minh chính xác `1,045,626` tham số, `0` `BatchNorm`, `0` buffer, bất biến độ dài tại Bước 0 ($`\bar{\gamma}^{(0)} = 0.4003`$) và khóa `6` yêu cầu cài đặt bắt buộc (hàm nghịch đảo `_inv4`, tính động $`L_b`$ trong `interact()`, `R0 = 0.50`, `EMA = 0.995`, trọng số bản lề `2.0` và `DataLoader` chuẩn).
- [03_claude_impl_notes.md](round_6/03_claude_impl_notes.md) — **Ghi chú cài đặt và kiểm định đơn vị**: Xác nhận mã nguồn `228` dòng khớp tuyệt đối `6` yêu cầu kiểm toán, vượt qua toàn bộ kiểm tra Bước 0 (sai số trừ trung bình chuỗi `4e-7`, chênh lệch xác suất gắn `0.003` khi độ dài tăng `12×`, sai số vùng đệm `4e-9`, đạo hàm $`\mathcal{L}_{\text{null}}`$ lên đầu phân loại bằng `None`) và bài chạy thử `1` epoch.
- [04_experiments_and_analysis.md](round_6/04_experiments_and_analysis.md) — **Báo cáo thực nghiệm 4 benchmark, kiểm toán kháng đường tắt và phân tích biến nội tại**: Đạt `AUROC 0.9244` (`Test Loss -28.9%`) trên `BioSNAP Random`, `3`-seed `AUROC 0.7784 ± 0.0128` (`Ep-100: 0.7611 ± 0.0123`) trên `BioSNAP Cluster`, cắt `-0.0787` `Drug-Shuf` để nâng `+41.5%` `PureIntGain` trên `BindingDB Random`, kèm giải thích trung thực cơ chế đồng pha hướng trong cầu đơn vị ($`\bar{\gamma} \approx 0.22`$).
- [05_critic_empirical_review.md](round_6/05_critic_empirical_review.md) — **Phản biện hậu kiểm thực nghiệm (`ACCEPT — Đóng băng kiến trúc`)**: Phê duyệt đóng băng kiến trúc `EquiBAN` và chốt ba nguyên tắc diễn giải trung thực (tránh thổi phồng thành phân đoạn túi 3D thưa, báo cáo song song `Best Epoch` và `Ep-100` trên tập `Cluster`, tách bạch nhân quả với `ESM-2`).
- [06_causal_ablations_and_semicold.md](round_6/06_causal_ablations_and_semicold.md) — **Kiểm chứng nhân quả khớp backbone (`3/3` benchmark), bất biến chiều dài `18.75×` và ngoại suy `2×2 Semi-Cold`**: Chứng minh `BackboneControl` (`1.282M` tham số) tụt xuống `0.9456` trên `BindingDB Random` và vỡ hiệu chuẩn OOD (`Test Loss = 1.1363`) trên `BioSNAP Cluster`; xác nhận độ trôi theo chiều dài chỉ `0.0052` (ít trôi hơn `109.1×`, giảm `19.2×` nhiễu kích thước $`N \cdot L`$) và bứt phá trên `Unseen-Prot` (`0.7463` / `ep25: 0.7541` so với `0.5601`, gấp `9.4×` `PureIntGain`).

---

### Vòng 1 (`round_1/`) — Phát Hiện Đường Tắt Đơn Phương Thức Và Thử Nghiệm Trạng Thái Dung Môi Đầu Tiên

- [00_shortcut_and_behavior_interim.md](round_1/00_shortcut_and_behavior_interim.md) — Kiểm toán hoán vị trên `7` checkpoint gốc, phát hiện mức phụ thuộc lớn vào đường tắt đơn phương thức phía protein.
- [00b_feedback_semicold_proof.md](round_1/00b_feedback_semicold_proof.md) — Chứng minh ngưỡng trần đường tắt đơn phương thức và thiết lập ma trận `2×2 Semi-Cold` trên `BindingDB` cùng bộ chỉ số đánh giá không đường tắt.
- [01_theorist_proposal.md](round_1/01_theorist_proposal.md) — Bản phác thảo lý thuyết đầu tiên (`ThermoBAN`, lưu trữ).
- [01_theorist_proposal_v2_equiban.md](round_1/01_theorist_proposal_v2_equiban.md) — Bản rút gọn kiến trúc về một hàm mất mát thống nhất (`EquiBAN` sơ khởi, lưu trữ).
- [02_critic_theory_review.md](round_1/02_critic_theory_review.md) — Phản biện lý thuyết #1 (`MAJOR REVISION`): yêu cầu cắt bỏ các thành phần rườm rà chưa chặt chẽ.
- [02b_critic_equiban_review.md](round_1/02b_critic_equiban_review.md) — Phản biện bổ sung #1 (`CONDITIONAL GO`): chuẩn hóa readout bậc nhất có nhân $`\sqrt{d}`$, tốc độ học `LR = 5e-5` và ngân sách dưới `1.08M` tham số.
- [03_theorist_distilled_spec.md](round_1/03_theorist_distilled_spec.md) — Đặc tả chốt Vòng 1 (`1.048M` tham số, `0` `BatchNorm`).
- [04_claude_impl_notes.md](round_1/04_claude_impl_notes.md) — Ghi chú cài đặt và kiểm thử Vòng 1 (`1,047,978` tham số).
- [05_experiments_and_analysis.md](round_1/05_experiments_and_analysis.md) — Kết quả Vòng 1 trên `4` benchmark: cải thiện mạnh `BioSNAP Cluster` và giảm `Test Loss` trên miền `Random`, đồng thời lộ diện hiện tượng khóa tỷ số tham số dung môi và quá khớp bộ mã hóa thuốc.
- [06_critic_empirical_review.md](round_1/06_critic_empirical_review.md) — Phản biện thực nghiệm #2 (`REJECT` & `7` yêu cầu `D1–D7`): chỉ ra bất biến tỉ lệ kép làm đóng băng tham số dung môi và nghịch lý đường tắt trên `BindingDB Random`.

---

### Vòng 2 (`round_2/`) — Đầu Phân Loại Cầu Đơn Vị Mở Và Cơ Chế Phạt Cặp Ghép Lệch Nội Batch

- [01_theorist_proposal.md](round_2/01_theorist_proposal.md) — Đề xuất Vòng 2 (`1,045,626` tham số, `0` `BatchNorm`): giới thiệu đầu phân loại cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ không bias, bộ mã hóa thuốc `EquiDrugGNN` `309,800` tham số và cơ chế phạt cặp ghép lệch nội batch.
- [02_critic_theory_review.md](round_2/02_critic_theory_review.md) — Phản biện tiền kiểm #3 (`CONDITIONAL GO`): khóa độ lệch tiên nghiệm $`b_0`$, tách chiếu bất đối xứng `qkv`/`proj` cho tự chú ý đồ thị và chặn chuẩn Frobenius không dùng buffer.
- [03_claude_impl_notes.md](round_2/03_claude_impl_notes.md) — Ghi chú cài đặt Vòng 2 (`1,045,626` tham số, `0` `BatchNorm`, `0` buffer, tích hợp sẵn phép đo hoán vị trên GPU).
- [04_experiments_and_analysis.md](round_2/04_experiments_and_analysis.md) — Thực nghiệm Vòng 2: cắt sâu `Drug-Shuf` và nâng mạnh `Intra-Prot` trên `BindingDB Random`, đồng thời phát hiện việc trừ trung bình chuỗi trên cả khóa `K` làm mất dấu ấn họ protein trên `BioSNAP` và ghi nhận cấu trúc `1-NN = 0.444` so với `50-NN = 0.629` của `BindingDB Cluster`.
- [05_critic_empirical_review.md](round_2/05_critic_empirical_review.md) — Phản biện hậu kiểm #4 (`MAJOR REVISION`): phân tích sai lầm của việc trừ trung bình chuỗi trên khóa `K` và hiện tượng độ dốc gốc cầu quá lớn khi $`r_0 = 0.35`$.

---

### Vòng 3 (`round_3/`) — Khảo Sát Nhánh Neo Dư `ESM-2` Và Cổng Xác Suất Gắn

- [01_theorist_proposal.md](round_3/01_theorist_proposal.md) — Đề xuất Vòng 3 (`919,356` tham số, `LR = 5e-5` đồng nhất): thử nghiệm nhánh neo dư `ESM-2`, bỏ trừ trung bình chuỗi và thêm cổng xác suất gắn ở đầu phân loại.
- [02_critic_theory_review.md](round_3/02_critic_theory_review.md) — Phản biện tiền kiểm #5 (`CONDITIONAL GO`, `919,228` tham số): sửa lỗi đảo dấu đạo hàm mẫu âm của cổng đối xứng và chuẩn hóa mặt nạ log-space.
- [03_claude_impl_notes.md](round_3/03_claude_impl_notes.md) — Ghi chú cài đặt và kiểm thử Vòng 3 (`919,228` tham số, `2` nhóm `AdamW` đồng nhất `LR = 5e-5`).
- [04_experiments_and_analysis.md](round_3/04_experiments_and_analysis.md) — Thực nghiệm Vòng 3: đạt hiệu chuẩn `Test Loss`/`ECE` rất tốt trên `BioSNAP`, nhưng xác định việc bỏ hoàn toàn trừ trung bình chuỗi trên `V` làm rò rỉ trở lại `Drug-Shuf`.
- [05_critic_empirical_review.md](round_3/05_critic_empirical_review.md) — Phản biện hậu kiểm #6 (`MAJOR REVISION`): chỉ ra sự cần thiết phải **tách bất đối xứng giữa khóa `K` và giá trị `V`** (giữ nguyên `K`, chỉ trừ trung bình chuỗi trên `V`) và đưa thừa số $`\beta_h`$ vào trạng thái dung môi.

---

### Vòng 4 (`round_4/`) — Tách Vai Trò Khóa–Giá Trị Và Kiểm Chứng Ngoại Suy `Unseen-Protein`

- [01_theorist_proposal.md](round_4/01_theorist_proposal.md) — Đề xuất Vòng 4 (`1,049,916` tham số): áp dụng tách vai trò `(K, V)` sao cho $`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$ trong khi giữ dấu ấn họ protein trên `K`.
- [02_critic_theory_review.md](round_4/02_critic_theory_review.md) — Phản biện tiền kiểm #7 (`CONDITIONAL GO`): tăng độ nhạy đạo hàm cho $`\mu_h`$, điều chỉnh bán kính cầu mở và sửa mặt nạ lọc cặp ghép lệch.
- [03_claude_impl_notes.md](round_4/03_claude_impl_notes.md) — Ghi chú cài đặt Vòng 4 (trừ trung bình chuỗi `2` lượt ở `fp32` và kiểm định Bước 0).
- [04_experiments_and_analysis.md](round_4/04_experiments_and_analysis.md) — Thực nghiệm Vòng 4: nâng mạnh `Intra-Prot` và `Test Loss`/`ECE` trên `3/4` benchmark cùng `Semi-Cold Unseen-Protein`, nhưng nhận thấy phạt đối xứng $`\lVert\mathbf{u}_{\text{cf}}\rVert_2^2`$ và `EMA = 0.999` làm hẹp biên độ xếp hạng toàn cục trên tập `Random`.
- [05_critic_empirical_review.md](round_4/05_critic_empirical_review.md) — Phản biện hậu kiểm #8 (`MINOR REVISION`): chứng minh cần tách đạo hàm trục phân loại $`\hat{\mathbf{w}}_{\text{det}}`$ và dùng rào chắn một phía thay cho phạt chuẩn đối xứng trên cặp ghép lệch.

---

### Vòng 5 (`round_5/`) — Thử Nghiệm Tách Đạo Hàm Trục Phân Loại Trước Khi Tinh Giản Thành Bản Độc Lập

- [01_theorist_proposal.md](round_5/01_theorist_proposal.md) — Đề xuất Vòng 5 (`1,050,211` tham số): đưa vào cơ chế phạt ghép lệch cặp bất đối xứng theo trục quyết định tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$.
- [02_critic_theory_review.md](round_5/02_critic_theory_review.md) — Phản biện tiền kiểm #9 (`GO`): xác minh đạo hàm từ hàm phạt ghép lệch lên trục phân loại bằng `0` tuyệt đối và kiểm tra biên chuẩn Frobenius Bước 0.
- [03_claude_impl_notes.md](round_5/03_claude_impl_notes.md) — Ghi chú cài đặt và kiểm thử Vòng 5, làm bước đệm trực tiếp để loại bỏ mọi nhánh phụ không cần thiết và đúc kết thành kiến trúc `EquiBAN` tối giản (`1,045,626` tham số, `228` dòng mã) ở **Vòng 6** và [**`FINAL_REPORT.md`**](../FINAL_REPORT.md).
