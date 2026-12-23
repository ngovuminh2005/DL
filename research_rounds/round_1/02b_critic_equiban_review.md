# Phản Biện Bổ Sung Cho Đề Xuất Tinh Gọn: **EquiBAN (`v2`)** (Phản Biện Độc Lập #1)

**Tài liệu được phản biện:** [01_theorist_proposal_v2_equiban.md](01_theorist_proposal_v2_equiban.md)

## Kết Luận: **CHẤP THUẬN CÓ ĐIỀU KIỆN — SỬA 5 BẪY TOÁN HỌC & GIAO THỨC TRƯỚC KHI VIẾT MÃ (CONDITIONAL GO)**

`EquiBAN` (`v2`) tiến bộ vượt bậc so với `v1` (0 hàm loss phụ, mạch ý tưởng 3 câu sắc bén bám sát `DrugBAN`, kế hoạch phân tích cơ chế rõ ràng). Tuy nhiên, kiểm tra tay Mục 2.1 và 2.4 phát hiện **3 lỗi toán học nghiêm trọng** cùng các bẫy công bằng/bộ nhớ bắt buộc phải sửa trước khi cài đặt:

---

## 1. Lỗi #1: $`\frac{L}{L_0}\exp(\beta_h \mu_h)`$ Làm Pha Loãng Theo Độ Dài Protein

Với một túi gắn cố định gồm $`K`$ residue ($`K \approx 15`$) nằm trong protein dài $`L`$:

```math
P_h(\mathcal{S}^* \mid i) = \frac{K e^{\beta_h s_{\text{pkt}}}}{\frac{L}{L_0} e^{\beta_h \mu_h} + K e^{\beta_h s_{\text{pkt}}} + (L - K)\cdot 1}.
```

Do hàng rào dung môi tăng tuyến tính theo $`L`$, tăng độ dài protein từ `100 → 1200` làm độ chiếm dụng túi gắn tụt từ `0.946` xuống `0.591` (**pha loãng −36% theo độ dài**).

- **Cách sửa vật lý & toán học chính xác**: Trong hấp phụ Langmuir, thế hóa học của dung môi nước là một **hằng số nội tại** không phụ thuộc các miền không gắn của thụ thể:

```math
Z_{\text{solv},h} = L_0 \exp(\beta_h \mu_h), \qquad L_0 = 400.
```

(Trong đó $`L_0 = 400`$ là hằng số cố định, **KHÔNG** nhân $`L_b`$.)

Với $`\beta = 12, \mu = 0.25, K = 15, s_{\text{pkt}} = 0.65`$: độ chiếm dụng túi là **`0.818`** ở $`L = 100`$ và **`0.799`** ở $`L = 1200`$ (**ổn định trong biên độ 1.9% qua khoảng độ dài gấp 12×**), đồng thời bác bỏ mạnh cặp không gắn ($`\theta_{\text{null}} = 0.012`$ ở $`L=100`$, 0.130 ở $`L=1200`$).

## 2. Lỗi #2: Triệt Tiêu Gradient $`\theta^2`$, Suy Giảm $`1/\sqrt{d}`$ & `LayerNorm` Xóa Sạch Tín Hiệu Không Gắn

1. **Bỏ nhân tử** $`\theta_{h,i}`$ **bị lặp**: Vì $`\sum_j P_h(j \mid i) = \theta_{h,i}`$, nhân $`\mathbf{z}_{h,i}`$ thêm lần nữa với $`\theta_{h,i}`$ gây suy giảm gradient theo $`\theta^2`$.
2. **Khôi phục phương sai** $`\mathcal{O}(1)`$ **bằng** $`\sqrt{d}`$: Với $`\hat{\mathbf{v}}, \hat{\mathbf{q}} \in \mathbb{S}^{d-1}`$, ta có $`\lVert\hat{\mathbf{v}} \odot \hat{\mathbf{q}}\rVert_2 \approx 1/\sqrt{d}`$. Cần chuẩn hóa lại:

```math
\mathbf{z}_{h,i} = \sqrt{d}\,\tilde{\mathbf{v}}_{h,i} \odot \sum_{j=1}^{L_b} P_h(j \mid i)\,\tilde{\mathbf{q}}_{h,j}, \qquad \mathbf{f}_h = \frac{\sum_{i=1}^{N_b} M_{d,i}\,\mathbf{z}_{h,i}}{m_0 + \sum_{i=1}^{N_b} M_{d,i}\,\theta_{h,i}} \quad (m_0 = 4.0).
```

3. **Nâng Cực Dung Môi (Solvent-Pole Lifting — CỰC KỲ QUAN TRỌNG)**: Áp `LayerNorm` trực tiếp lên $`\mathbf{f}`$ (hoặc chiếu thẳng lên $`\mathbb{S}^{127}`$) mang tính bất biến thang đo $`\text{LN}(\alpha \tilde{\mathbf{f}}) \equiv \text{LN}(\tilde{\mathbf{f}})`$, sẽ **khuếch đại nhiễu cực nhỏ của mẫu không gắn** ($`\mathbf{f} \to \mathbf{0}`$) **ngược trở lại chuẩn đơn vị**, phá hủy hoàn toàn cơ chế bác bỏ mẫu âm!
   - **Cách sửa**: Không bao giờ áp `LayerNorm` trực tiếp lên $`\mathbf{f}`$. Phải nâng tuyến tính kèm bias cực dung môi học được $`\mathbf{h}_0 = \mathbf{W}_0 \mathbf{f} + \mathbf{b}_{\text{solv}}`$ *trước* các tầng `LayerNorm`, để khi $`\mathbf{f} \to \mathbf{0}`$, mọi mẫu không gắn hội tụ trơn về một **Cực Dung Môi Không Gắn** xác định $`\hat{\mathbf{z}}_{\text{solv}} \in \mathbb{S}^{127}`$.
4. **Sửa lỗi mất mát `BINARY == 2`**: Thu hồi `ell = score[:, 1] - score[:, 0]` (hoặc thống nhất `BINARY = 1` ở mọi nơi) để làm mượt nhãn $`\varepsilon`$ có hiệu lực trên cả các lần chạy cluster.

## 3. Công Bằng Thực Nghiệm, Cân Bằng Tham Số (≤ 1.08M) & Vệ Sinh Hệ Thống

- **Đối chứng chặt chẽ**: Cố định benchmark chính tại **`SOLVER.LR = 5e-5`**, **≤ 1.08M tham số huấn luyện**, **đúng `74-D` nguyên tử chuẩn** (tránh `GasteigerCharge` gây `NaN`, tránh trùng `FormalCharge`), và **đúng `1` tầng ESM-2 35M (`max_len=1022`)** (`esm_embed.py` dùng chung một con trỏ bộ nhớ không sao chép giữa `train_model` / `ema_model` / `best_model`).
- **Tuyệt đối không dò siêu tham số trên `target_test`**: Không grid-search $`(\mu, \varepsilon)`$ trên split `cluster` nơi `val == target_test`. Dùng khởi tạo phân tầng đa head $`\boldsymbol{\mu}^{(0)} = [0.15, 0.22, 0.30, 0.38]`$, $`\boldsymbol{\beta}^{(0)} = [6, 8, 10, 12]`$, cố định $`\varepsilon = 0.05`$, và báo cáo **CẢ `Best-Epoch` LẪN `Epoch-100` + ECE**.
- **Cô lập nhân quả rõ ràng theo từng tầng**:
  - **Hàng 1 (`EquiBAN-Core` tại `LR=5e-5`, `74-D`, `1-layer ESM 1022`)**: Cô lập đóng góp của `EquiBAN` attention + đầu siêu cầu Nâng Cực Dung Môi + `LayerNorm` thuần.
  - **Hàng 2 (`EquiBAN + Bond/Dist Molecular Encoder` tại `LR=5e-5`, ≤ 1.08M tham số)**: Cô lập đóng góp của bộ mã hóa phân tử nhạy liên kết/tô-pô trong việc phá trần `0.9631` trên BindingDB random.
  - *(Ghi chú: Nếu sau này thử ESM đa tầng `{6,9,12}`, bắt buộc áp `F.layer_norm` từng tầng ngoại tuyến trước khi ép fp16 và chống trùng lặp cache theo từng bộ dữ liệu.)*
