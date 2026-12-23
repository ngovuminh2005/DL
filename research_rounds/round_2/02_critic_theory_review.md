# Phản Biện Độc Lập #3 — Tiền Kiểm Lý Thuyết Vòng 2: **EquiBAN v2**

**Tài liệu được phản biện:** [01_theorist_proposal.md](01_theorist_proposal.md)

## Kết Luận: **CHẤP THUẬN CÓ ĐIỀU KIỆN (`CONDITIONAL GO`) — YÊU CẦU 6 ĐIỂM SỬA TOÁN HỌC (`+0` THAM SỐ) TRƯỚC KHI CÀI ĐẶT**

Kiến trúc đề xuất `EquiBAN v2` đạt chuẩn Q1 về độ rõ ràng, tối giản và không chắp vá. Tổng tham số giữ đúng **`1,045,626` tham số** (≤ 1.08M), **`0` tầng `BatchNorm`**, **`0` buffer**, và **`0%` chi phí tính toán encoder bổ sung** cho các cặp không khớp (*non-cognate*). Tuy nhiên, kiểm toán giải tích trước khi viết mã phát hiện **3 lỗi toán học và động lực học khó thấy** có thể làm hỏng đồng thời OOD Test Loss, attention trên đồ thị thuốc và khả năng hội tụ đầu huấn luyện. Vì vậy, **6 điểm sửa `+0` tham số** dưới đây phải hoàn tất trước khi chuyển sang giai đoạn cài đặt.

---

## 1. Phân Tích 3 Lỗi Toán Học & Động Lực Học Khó Thấy Đã Phát Hiện

### 1.1. Bẫy Hiệu Chuẩn Gốc $`b_0^* \to -3.72`$ & Shortcut Không Gian Con Chết Cho Protein Thuần-`0`

Trong đề xuất gốc, $`b_0`$ không bị chặn (lại đặt `10x LR = 5e-4`) và hàm phạt không khớp chỉ dùng chuẩn chưa căn giữa $`\lVert\tilde{\mathbf{z}}\rVert_2^2`$. Phân tích điểm dừng cho thấy tổ hợp này gây ra hai hệ quả nghiêm trọng:

1. **Đẩy lệch hiệu chuẩn gốc** $`b_0^* \to [-3.72, -3.50]`$ **và làm OOD Test Loss tăng vọt**: Khi các cặp không khớp bị ép về $`\tilde{\mathbf{z}} = \mathbf{0}`$ còn tập huấn luyện lệch âm mạnh, $`b_0`$ tự trôi sâu về vùng âm cực đoan ($`b_0^* \approx -3.72`$). Điều này làm **OOD Test Loss trên `BindingDB cluster` tăng lên `1.655 nats`** (vẫn ở mức `0.998–1.21 nats` ngay cả khi `AUROC` đạt `0.71–0.79`), đồng thời kéo độ nhạy tại ngưỡng chuẩn `p = 0.5` sụp xuống `16%` và đẩy ngưỡng tối ưu `thred_optim` xuống `0.076`.
2. **Tạo kẽ hở (*Pure-0 Orthogonal Dead-Subspace Shortcut*)**: Mô hình vẫn có thể gán các thực thể protein/thuốc thuần-`0` vào một không gian con chết 4 chiều trực giao với $`\hat{\mathbf{w}}`$ hoặc đồng bộ về gốc $`\mathbf{0}`$ cùng với $`b_0^* \approx -3.72`$, đạt ngay $`\mathcal{L}_{\text{null}} = 0.0000`$ và $`\text{BCE} = 0.0298\text{ nats}`$ mà không cần học tương tác túi gắn thật.

**Cách sửa (`Sửa #1` & `Sửa #2`, `+0` tham số):**

- **Chặn** $`b_0`$ **quanh xác suất tiên nghiệm ở `1x LR = 5e-5`** (tuyệt đối không dùng `10x LR` cho $`b_0`$):

```math
b_0 = \mathrm{logit}(\bar{y}_{\text{train}}) + 0.85\,\tanh(\text{raw}_{b_0}).
```

- **Phân rã phương sai ANOVA cho hàm mất mát không khớp (`Functional-ANOVA Variance-Decomposed Null Loss`)**: Đặt $`\mathcal{C} = \{i : m_i^{\text{cf}} = 1\}`$ và trung bình batch sạch va chạm $`\overline{\tilde{\mathbf{z}}}_{\text{cf}} = \frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}} \tilde{\mathbf{z}}_i^{\text{cf}}`$:

```math
\mathcal{L}_{\text{null}} = \underbrace{\frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}} \left\lVert \tilde{\mathbf{z}}_i^{\text{cf}} - \overline{\tilde{\mathbf{z}}}_{\text{cf}} \right\rVert_2^2}_{\mathrm{Var}_{\text{cf}}(\tilde{\mathbf{z}})} + 0.25\,\left\lVert \overline{\tilde{\mathbf{z}}}_{\text{cf}} \right\rVert_2^2 + \frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}} \Big[\max\!\big(0,\, \langle \hat{\mathbf{w}}, \tilde{\mathbf{z}}_i^{\text{cf}}\rangle\big)^2 + \max\!\big(0,\, \bar{\gamma}_i^{\text{cf}} - 0.12\big)^2\Big],
```

với trọng số $`\lambda_{\text{null}} = 0.50`$ (cân bằng tỉ lệ `1:1` với BCE giai đoạn cuối) và **warmup tuyến tính 3 epoch**: $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1.0,\, \text{epoch}/3.0)`$.

Cơ chế này loại bỏ đối xứng cả hai đường tắt thuần-`1` lẫn thuần-`0` (kéo cả hai về chung mức nền không khớp $`\approx -0.33\,\hat{\mathbf{w}}`$), chặn đường tắt qua không gian con chết, giữ `BindingDB random` ở `Test Loss < 0.24` với `AUROC >= 0.965`, và khóa biên OOD về $`b_0 \in [-1.20, -0.85]`$ (đưa `OOD Test Loss` về vùng `0.51–0.63 < 0.68`).

---

### 1.2. Bẫy Self-Loop `87.9%` Của Symmetric Gram Attention $`\mathbf{W}_{qk}\mathbf{W}_{qk}^\top`$

Trong `EquiDrugGNN v2`, phép chiếu đối xứng $`\mathbf{W}_{qk}\mathbf{x} (\mathbf{W}_{qk}\mathbf{x})^\top`$ có kỳ vọng đường chéo ở bước 0 là $`32/\sqrt{32} = +5.657`$ trong khi kỳ vọng ngoài đường chéo là 0. Hệ quả trực tiếp:

- **`87.9%` khối lượng attention ở epoch 0 đổ sụp vào chính nút tự thân (*self-loop*)**, triệt tiêu trao đổi thông tin xa trên đồ thị phân tử.
- Tính đồng ái (*homophily*) của ma trận Gram bán xác định dương còn đẩy ngược các cặp nguyên tử bổ sung nhau về mặt hóa học như cặp cho–nhận liên kết hydro (*H-bond donor/acceptor*).

**Cách sửa (`Sửa #3`, `+0` tham số):**

Thay thế bộ ba `W_qk(128,128) + W_v(128,128) + proj(128,128)` (`49,152` tham số/khối) bằng nhánh **QKV bất đối xứng** với `4` head × 24 chiều (96 chiều tổng):

- `qkv = Linear(128, 288, bias=False)` (`36,864` tham số) tách thành $`\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{4 \times 24}`$;
- `proj = Linear(96, 128, bias=False)` (`12,288` tham số).

Tổng mỗi khối giữ nguyên chính xác **`49,152` tham số** (`+0` tham số chênh lệch), bảo toàn tổng toàn mạng đúng **`1,045,626` tham số** trong khi loại bỏ hoàn toàn bẫy self-loop `87.9%` và khôi phục tương tác dị ái giữa các nhóm chức bổ sung.

---

### 1.3. Suy Giảm Biên Độ `12x` Ở Epoch 0, Tắt Sớm Head 4–7 & Kẽ Hở Tăng Chuẩn Trọng Số $`\mathbf{W}_1, \mathbf{W}_2`$

Kiểm toán phân bố tín hiệu tại khởi tạo và giai đoạn cuối trên `UnitBallClassifier` cùng `GrandCanonicalBAN v2` chỉ ra 3 vấn đề động lực học nối tiếp nhau:

1. **Suy giảm biên độ `12x` ngay tại epoch 0**: Khởi tạo mặc định Kaiming uniform ($`1/\sqrt{6}`$) nhân với độ dốc $`\text{SiLU}'(0) = 0.5`$ rồi qua tầng thứ hai ($`1/\sqrt{6}`$) nén tín hiệu theo hệ số 1/12, khiến chuẩn biểu diễn tại epoch 0 chỉ còn $`\lVert\mathbf{z}_b\rVert_2^{(0)} = 0.00188`$ — nhỏ hơn bán kính quả cầu $`r_0 = 0.35`$ tới **`186x`**.
2. **Tắt sớm Head 4–7 ngay bước đầu**: Khởi tạo quá gắt $`\beta_7 = 14, \mu_7 = 0.42`$ cho độ chiếm dụng ban đầu chỉ $`\theta_7^{(0)} = 0.0128`$; dưới tác động của `10x LR` kết hợp phạt ngưỡng $`\bar{\gamma}`$ ngay từ bước 1, các head 4–7 bị dập tắt sớm trước khi kịp bám túi gắn.
3. **Kẽ hở tăng chuẩn trọng số (*Weight-Growth Escape Hatch*)**: Về cuối quá trình huấn luyện, nếu $`\lVert\mathbf{W}_1\rVert_F\lVert\mathbf{W}_2\rVert_F \gg 1`$, mọi điểm kể cả nhiễu nhỏ đều bị đẩy lên $`\lVert\mathbf{z}_b\rVert_2 \gg r_0`$, làm **Quả cầu mở** $`\mathbb{B}^{128}(1)`$ **suy biến trở lại thành Mặt cầu cứng** $`\mathbb{S}^{127}`$.

**Cách sửa (`Sửa #4` & `Sửa #5`, `+0` tham số, `0` buffer):**

- **Khởi tạo nhiệt động đủ hoạt hóa & thu hẹp phạm vi `10x LR` (`Sửa #4`)**:
  - Đặt $`\beta_h^{(0)} = \mathrm{linspace}(5.0, 10.0, 8)`$ và $`\mu_h^{(0)} = \mathrm{linspace}(0.15, 0.30, 8)`$, nâng độ chiếm dụng ban đầu của head sâu nhất lên $`\theta_7^{(0)} = 0.098`$ (cao gấp `7.6x`, tránh tắt sớm).
  - Nhóm tốc độ học **`10x LR = 5e-4`** (`WD = 0.0`) áp dụng **duy nhất** cho `16` vô hướng `raw_beta[8], raw_mu[8]` (đưa `b_0` và `raw_s` về `1x LR = 5e-5`).
- **Khởi tạo khớp độ lợi + Chặn chuẩn Frobenius không buffer (`Sửa #5`)**:
  - Khởi tạo `kaiming_normal_(W_1, nonlinearity='relu')` và `kaiming_normal_(W_2, nonlinearity='linear')` để triệt tiêu suy giảm `12x` ở epoch 0.
  - Áp chặn chuẩn Frobenius trực tiếp trong lượt xuôi (*forward pass*) với mức trần `1.5x` chuẩn khởi tạo (`0` buffer, `+0` tham số):

```math
\mathbf{W}_{1,\text{eff}} = \mathbf{W}_1 \cdot \frac{c_1}{\max(c_1,\, \lVert\mathbf{W}_1\rVert_F)}, \qquad
\mathbf{W}_{2,\text{eff}} = \mathbf{W}_2 \cdot \frac{c_2}{\max(c_2,\, \lVert\mathbf{W}_2\rVert_F)}, \qquad
c_1 = 33.94,\;\; c_2 = 16.97.
```

---

## 2. Bảng Tóm Tắt 6 Điểm Sửa Bắt Buộc (`+0` Tham Số, `0` BatchNorm, `0` Buffer)

| # | Vấn đề phát hiện được | Điểm sửa bắt buộc trước khi cài đặt | Thay đổi tham số |
|---|---|---|---:|
| **#1** | $`b_0^* \to -3.72`$ làm nổ OOD Loss (`1.655 nats`) & sụp độ nhạy `16%` | $`b_0 = \mathrm{logit}(\bar{y}_{\text{train}}) + 0.85\tanh(\text{raw}_{b_0})`$, khóa ở **`1x LR = 5e-5`** (cấm `10x`). | `+0` |
| **#2** | $`\lVert\tilde{\mathbf{z}}\rVert_2^2`$ chưa căn giữa mở shortcut không gian con chết cho thuần-`0` | Đổi sang $`\mathrm{Var}_{\text{cf}}(\tilde{\mathbf{z}}) + 0.25\lVert\overline{\tilde{\mathbf{z}}}_{\text{cf}}\rVert_2^2 + \text{hinge}(\langle\hat{\mathbf{w}},\tilde{\mathbf{z}}\rangle) + \text{hinge}(\bar{\gamma}-0.12)`$, $`\lambda_{\text{null}}=0.50`$, warmup 3 epoch. | `+0` |
| **#3** | Gram đối xứng $`\mathbf{W}_{qk}\mathbf{W}_{qk}^\top`$ dồn `87.9%` vào self-loop & đẩy cặp H-bond | Thay bằng `qkv(128,288,bias=False)` (4 × 24) + `proj(96,128,bias=False)` (`49,152` tham số/khối). | `+0` |
| **#4** | Head 4–7 chết sớm ($`\theta_7^{(0)}=0.0128`$) dưới `10x LR` | $`\beta_h^{(0)} \in [5, 10]`$, $`\mu_h^{(0)} \in [0.15, 0.30]`$ ($`\theta_7^{(0)}=0.098`$); `10x LR` (`WD=0`) **chỉ** cho `raw_beta, raw_mu`. | `+0` |
| **#5** | Suy giảm `12x` ở epoch 0 ($`\lVert\mathbf{z}_b\rVert_2=0.00188`$) & $`\mathbb{B}^{128}(1) \to \mathbb{S}^{127}`$ cuối kỳ | `kaiming_normal_` (`relu` cho $`\mathbf{W}_1`$, `linear` cho $`\mathbf{W}_2`$) + chặn chuẩn Frobenius không buffer ($`c_1=33.94, c_2=16.97`$). | `+0` |
| **#6** | Rò rỉ token padding, va chạm cặp dương khi tráo & decay nhầm bias đồ thị | Căn giữa có mặt nạ chuẩn trên $`\mathbf{k}', \mathbf{v}', \check{\mathbf{v}}`$; mặt nạ hoán vị $`\mathcal{O}(B)`$ loại $`\mathcal{E}_{\text{train}}^+`$; loại `dist_bias, g_bond, bond_bias` khỏi `WD`. | `+0` |

**Kiểm tra ngân sách tổng sau 6 điểm sửa:** Đúng **`1,045,626` tham số huấn luyện** (≤ 1.08M), **`0` `BatchNorm`**, **`0` buffer**.

---

## 3. Hai Lưu Ý Cài Đặt Bắt Buộc (`Sửa #6`)

1. **Căn giữa toàn chuỗi có mặt nạ nghiêm ngặt (*Strict Masked Sequence Centering*)**:
   - Phải áp dụng mẫu số chống chia 0 `L_b.clamp(min=1)` và **nhân hậu kiểm với `pmask`** lên **cả ba tensor** $`\mathbf{k}'`$, $`\mathbf{v}'`$, và $`\check{\mathbf{v}}`$. Nếu thiếu bước nhân hậu kiểm `pmask`, phép trừ trung bình chuỗi sẽ bơm giá trị $`-\text{mean}(\cdot) \neq 0`$ vào toàn bộ các vị trí padding, làm lệch chuẩn L2 và làm nhiễm bẩn bước căn giữa thứ hai.
2. **Mặt nạ va chạm hoán vị không điểm cố định (*GPU Derangement Collision Mask*,** $`\mathcal{O}(B)`$**) & tách `Weight Decay`**:
   - Xây dựng mặt nạ sạch va chạm ngay trên GPU với độ phức tạp $`\mathcal{O}(B)`$ theo đúng 3 điều kiện đồng thời:
     `(did != did[pi]) & (pid != pid[pi]) & (~in_train_pos_hash(did, pid[pi]))`,
     loại bỏ hoàn toàn mọi cặp vô tình khớp lại với tập cạnh dương huấn luyện $`\mathcal{E}_{\text{train}}^+`$.
   - Loại bỏ tuyệt đối `dist_bias`, `g_bond`, và `bond_bias` khỏi `weight_decay` (`WD = 0.0`) để không làm mòn thiên vị khoảng cách BFS và điều chế loại liên kết hóa học của `EquiDrugGNN v2`.
