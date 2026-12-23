# Phản Biện Lý Thuyết Trước Cài Đặt — Vòng 1 (Phản Biện Độc Lập #1)

**Tài liệu được phản biện:** [01_theorist_proposal.md](01_theorist_proposal.md) (*ThermoBAN*) & [01_theorist_proposal_v2_equiban.md](01_theorist_proposal_v2_equiban.md) (*EquiBAN*)  
**Đối chiếu mã nguồn:** `models.py`, `ban.py`, `hatinh.py`, `featurizer.py`, `esm_embed.py`, `dataloader.py`, `trainer.py`, `main.py`, `REPORT.md`, `README.md`, `results/curves_biosnap.json`, `configs/*.yaml`.

---

## Kết Luận: **SỬA CHỮA LỚN — CHẶN CÀI ĐẶT Ở PHƯƠNG ÁN HIỆN TẠI (MAJOR REVISION)**

Mục 1 chứa **một ý tưởng bài báo Q1 đích thực**, nhưng đang bị chôn vùi dưới kiến trúc chắp vá quá đà, **một số mệnh đề & công thức toán sai**, **nguy cơ phình 9.1 GB VRAM/đĩa từ ESM đa tầng + lỗi `NaN` từ RDKit**, và **nhiễu đối chứng thực nghiệm** (tăng LR gấp 3 lần so với quy tắc `5e-5` của `REPORT.md`, phình tham số `+36%`, và thêm nhiều đặc trưng thủ công).

**Chưa được phép triển khai mã** cho tới khi cắt bỏ hoàn toàn phần thừa, sửa dứt điểm lỗi toán học, khôi phục đối chứng công bằng (`LR = 5e-5`, ≤ 1.08M tham số, đúng `74-D` nguyên tử chuẩn, đúng bảng `esm_embed.py` 35M, 1 hàm loss duy nhất), và chốt đặc tả tinh gọn.

---

## 1. Tính Rõ Ràng, Tối Giản & Nguyên Tắc Chống Chắp Vá

- **Cắt bỏ phần chắp vá**: Ghép cùng lúc `100-D` đặc trưng RDKit + RWSE + BFS + Edge-Gated MPNN + Graph Transformer song song + SwiGLU + ESM 3 tầng `{6,9,12}` dài `1200` + bảng AA `8-D` tĩnh + Gated Dilated Conv + vector ghép `656-D` + 16 vô hướng heuristic + hàm loss 4 thành phần + UDA 2 thành phần là thiết kế quá nặng nề, khó quy nhân quả.
- **Chuẩn hóa thuật ngữ**:
  - Bỏ từ **"Transport"**: $`P^{\text{d}\to\text{p}}`$ và $`P^{\text{p}\to\text{d}}`$ chuẩn hóa độc lập (không phải Sinkhorn OT song ngẫu nhiên). Gọi chính xác là **Grand-Canonical / Langmuir Solvent-Sink Bilinear Attention**.
  - Bỏ **bảng AA tĩnh `8-D`**: thông tin này đã nằm trong vector ESM-2 `480-D`.
  - Bỏ **tổ hợp loss 4 thành phần** ($`\mathcal{L}_{\text{rank}}, \mathcal{L}_{\text{align}}, \mathcal{L}_{\text{pkt}}`$): chỉ giữ **DUY NHẤT 1 loss** ($`\mathcal{L}_{\text{BCE}}^{(\varepsilon)}`$).
- **2 ý tưởng cốt lõi chuẩn Q1 cần giữ + 1 nâng cấp tối thiểu**:
  1. **Grand-Canonical (Solvent-Sink) Intensive Bilinear Attention**: Thay tổng bậc 4 không chuẩn hóa trong miền không âm (`ReLU`, phương sai $`\propto N_b^2 L_b^2`$, đường tắt `+b_h`) của `DrugBAN` bằng tương tác siêu cầu có dấu cạnh tranh với trạng thái dung môi không gắn — cho phép bác bỏ mẫu không gắn ($`\omega^{\text{bound}} \to 0`$) và readout nội tại $`\mathcal{O}(1)`$.
  2. **Đầu Log-Odds Siêu Cầu Chuẩn Chặn (`LayerNorm` thuần, `0` BatchNorm)**: Thay 10 tầng `BatchNorm` và `MLPDecoder` không chặn của `DrugBAN` bằng $`\ell_b = s \langle \hat{\mathbf{w}}, \hat{\mathbf{z}}_b \rangle + b_0`$ ($`s \in (0, s_{\max}]`$), triệt tiêu tận gốc phân kỳ $`\lVert\mathbf{w}\rVert \to \infty`$ khiến Test Loss tăng vọt khi chọn checkpoint theo AUROC.
  3. **Nâng cấp GNN tối thiểu trong ngân sách tham số**: GNN nhận biết liên kết & tô-pô thuần túy trên đúng **`74-D` nguyên tử chuẩn** + `4` loại liên kết sẵn có trong `featurizer.py` (chiếu cạnh chia sẻ ít tham số, truyền tin chuẩn hóa bậc + RWSE tính thuần từ $`\mathbf{A}`$), giữ tổng tham số huấn luyện **≤ 1.08M**.

---

## 2. Sáu Lỗi Toán Học, Logic & Hệ Thống Đã Phát Hiện

1. **Lỗi suy giảm bậc hai** $`\omega^2`$ (có trong cả `ThermoBAN` và `EquiBAN`):
   Vì $`\sum_j P(j \mid i) = \omega_i \in (0, 1)`$, vector đối tác có trọng số $`\bar{\mathbf{u}}`$ (hoặc $`\mathbf{z}_{h,i}`$) *vốn đã* tỷ lệ tuyến tính với $`\omega`$. Nhân thêm $`\omega`$ **lần thứ hai** ở tử số ($`\sum \omega \cdot \mathbf{z} / (1 + \sum \omega)`$) làm readout thu nhỏ theo $`\omega^2`$ và tạo vùng triệt tiêu gradient khi $`\omega`$ nhỏ.
   - **Cách sửa**: Bỏ nhân tử $`\omega`$ thừa bên ngoài: $`\mathbf{f} = \frac{\sum (\tilde{\mathbf{v}} \odot \bar{\mathbf{u}})}{1 + \sum \omega}`$ (triệt tiêu bậc nhất theo $`\omega \to 0`$, nội tại $`\mathcal{O}(1)`$ với mọi kích thước túi $`K`$).
2. **Tiệm cận sai ở Mệnh đề 1(c) & vô hướng rò rỉ độ dài**:
   Trong $`P_{i,\mathcal{S}^*} = \frac{KA}{e^{\mu}(L_b/L_0)^{\beta} + KA + (L_b - K)c_0}`$, đặt $`\beta = 1`$ **KHÔNG** giữ ổn định tỷ lệ túi/nền khi $`L_b \to \infty`$ (cả tổng nền lẫn bể dung môi đều tăng theo $`\mathcal{O}(L_b)`$). Thứ mà $`\beta = 1`$ *thực sự* ổn định là **độ chiếm dụng nhiễu nền khi không gắn** $`\omega_{\text{null}} = \frac{c_0}{e^\mu/L_0 + c_0}`$ độc lập $`L_b`$, còn túi kích thước $`K`$ chỉ thắng thế khi $`K e^{\tau s^*} \gg L_b c_0`$. Đồng thời xóa các vô hướng rò rỉ độ dài $`\frac{1}{L_b}\sum_j \omega_j^{\text{pocket}}`$ và $`\text{LSE}(S) - \ln(N_b L_b)`$.
3. **Ngụy biện quy tắc dây chuyền ở Mệnh đề 2**:
   $`\frac{\partial \mathcal{L}_{\text{rank}}}{\partial s} = 0`$ không tách được ranking khỏi hiệu chuẩn nếu $`\mathcal{L}_{\text{rank}}`$ ép $`c^+ \to +1, c^- \to -1`$ (gián tiếp đẩy $`s \to s_{\max}`$ qua BCE). Hãy bỏ $`\mathcal{L}_{\text{rank}}`$ và chứng minh **nghiệm cực tiểu hữu hạn & chặn trên NLL OOD** của BCE làm mượt trên logit cosin chặn ($`s^* \le \ln\frac{2-\varepsilon}{\varepsilon}`$, NLL xấu nhất $`\le \ln(1 + e^{s_{\max} + \lvert b_0 \rvert})`$).
4. **Mệnh đề 3 sai về mặt toán học**:
   Khi có `LayerNorm` affine ($`\gamma = 0, \beta = 1`$) hoặc tọa độ hằng trong $`\hat{\mathbf{g}}_d \odot \hat{\mathbf{g}}_p`$, hợp nhất nhân nối với chiếu tuyến tính *vẫn* dựng được đường tắt cộng tính đơn biến $`w_1\psi_p(p) + w_2\psi_d(d)`$. Ngoài ra InfoNCE bị va chạm mẫu âm giả trong dãy đồng đẳng BindingDB. Hãy xóa Mệnh đề 3 và $`\mathcal{L}_{\text{align}}`$; thay vào đó dùng chiếu value không bias, tâm 0 (không `ReLU`, không `+h_bias`) để loại bỏ thiên lệch dương ban đầu của `DrugBAN`.
5. **Nguy cơ crash `NaN`/`Inf` từ RDKit `GasteigerCharge`**:
   `featurizer.py` chứa 43 nguyên tố gồm nhiều kim loại/á kim (`Pt, Fe, Zn, As, Hg, ...`) khiến `ComputeGasteigerCharges` trả về `NaN`/`Inf`. Phải giữ nguyên `74-D` chuẩn của `featurizer.py`.
6. **Phình 9.1 GB từ ESM-2 `{6,9,12} × 1200` + lỗi tỷ lệ Pre-LN + ngoại suy RoPE**:
   `EsmModel` chỉ áp `emb_layer_norm_after` ở tầng 12 (không áp cho tầng 6/9), `max_position_embeddings=1026` (góc RoPE chưa huấn luyện trên 1022), và 3 tầng × 1200 làm bảng phình lên 9.1 GB. Hãy tái sử dụng nguyên `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len=1022`) và tách bảng `table` đóng băng khỏi `deepcopy`.

---

## 3. Yêu Cầu Công Bằng Khoa Học & Giao Thức

1. **Không tăng LR gây nhiễu đối chứng**: Các lần chạy chính bắt buộc dùng **`SOLVER.LR = 5e-5`** (khớp quy tắc của `REPORT.md` §1), `BATCH_SIZE = 64` (random) / `32` (cluster), `MAX_EPOCH = 100`, `SEED = 42`.
2. **Ngân sách tham số ngang bằng**: Giới hạn tham số huấn luyện **≤ 1.08M** (tương đương `DrugBAN` `1.07M` / `HaTinh v2.0` `1.08M`).
3. **Đầu vào công bằng**: Đúng `74-D` nguyên tử từ `featurizer.py` + `4` loại liên kết sẵn có + RWSE tính thuần từ $`\mathbf{A}`$, và đúng bảng 35M từ `esm_embed.py`.
4. **Báo cáo kép trên cluster**: Giữ nguyên toàn bộ chỉ số `Trainer.test()` (`DECODER.BINARY: 1` mọi nơi), ĐỒNG THỜI báo cáo thêm **Epoch 100 AUROC/AUPRC/Test Loss**, **Độ ổn định cuối huấn luyện** ($`\text{AUROC}_{\text{best}} - \text{AUROC}_{\text{ep100}}`$), **ECE / Brier Score**, và **Acc/F1 tại ngưỡng cố định `p=0.5`**.

---

## 4. Danh Sách Kiểm Tra Bắt Buộc Trước Khi Cài Đặt

- [ ] Tối giản triệt để: 1 hàm loss $`\mathcal{L}_{\text{BCE}}^{(\varepsilon)}`$, đúng `74-D` nguyên tử, đúng `esm_embed.py` 35M (`max_len=1022`), không UDA trong Vòng 1.
- [ ] Khớp ngân sách tham số **≤ 1.08M**, `0` tầng `BatchNorm`, `SOLVER.LR = 5e-5`.
- [ ] Sửa lỗi suy giảm bậc hai $`\omega^2`$ + kiểm tra phương sai $`\mathcal{O}(1)`$ của tích Hadamard (tránh suy giảm $`1/\sqrt{d}`$ trên siêu cầu đơn vị).
- [ ] Sửa trung thực các Mệnh đề 1, 2, 3 và nêu rõ toàn bộ siêu tham số & khởi tạo (gồm $`\mu_h^{(0)}`$ để $`\omega^{(0)} \approx 0.5`$).
- [ ] Kèm 3 chẩn đoán cơ chế cụ thể (bất biến kích thước & độ chiếm dụng không gắn, quỹ đạo hiệu chuẩn 100 epoch, bảng ablation tích lũy 4 bước).
