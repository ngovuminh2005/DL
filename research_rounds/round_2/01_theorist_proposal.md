# Đề Xuất Lý Thuyết Vòng 2: **EquiBAN v2** (*Cân Bằng Chính Tắc Lớn Trên Quả Cầu Mở Với Neo Tâm Không Khớp*)

**Tài liệu nền tảng & yêu cầu giải quyết:** Phản biện độc lập #2 ([06_critic_empirical_review.md](../round_1/06_critic_empirical_review.md), 7 yêu cầu bắt buộc `D1–D7`), chứng minh thực nghiệm shortcut ([00b_feedback_semicold_proof.md](../round_1/00b_feedback_semicold_proof.md)), và phân tích cơ chế Vòng 1 ([05_experiments_and_analysis.md](../round_1/05_experiments_and_analysis.md)).

---

## 1. Tóm Tắt: Vấn Đề – Giải Pháp – Kết Quả

1. **Vấn đề của Vòng 1 (`EquiBAN A3`)**: Mô hình thắng rõ rệt trên `BioSNAP cluster` (`0.8127`) nhưng sụp đổ trên `BindingDB cluster` (`0.5080`) và tụt hạng trên `BindingDB random` (`0.9580`). Có hai nguyên nhân:
   - *Mất độ lớn tín hiệu gắn*: hai lớp `LayerNorm` nội bộ (`self.ln(r)` và `head.ln1`) chia triệt tiêu độ chiếm dụng túi gắn $`\gamma`$ và phóng đại nhiễu trung bình phân tán của `~225` residue ESM-2 lên gấp `38x` trên mặt cầu cứng $`\mathbb{S}^{127}`$.
   - *Ghi nhớ đường tắt*: `EquiDrugGNN` `508K` tham số thiếu dropout, lại huấn luyện bằng BCE i.i.d., nên đã ghi nhớ đường tắt đơn phương thức $`g_D(d) + g_P(p)`$ trên `66.9%` protein thuần `0/1` và `65.3%` thuốc thuần `0/1` của `BindingDB`. Ngoài ra, `LABEL_SMOOTH = 0.05` làm bẹt đuôi trên của `AUPRC`.
2. **Giải pháp hình học** ($`\mathbb{S}^{127} \to \mathbb{B}^{128}(1)`$) **và căn giữa toàn chuỗi (*Whole-Protein Sequence Centering*)**:
   - Bỏ `self.ln(r)` và căn giữa key/value của protein theo toàn chuỗi. Nhờ đó, mọi phép gộp phân tán trên toàn chuỗi tự triệt tiêu về $`\mathbf{0}`$.
   - Bộ phân loại không bias giữ nguyên điểm $`\mathbf{0}`$ ($`\mathbf{z}(\mathbf{0}) = \mathbf{0}`$) và chiếu vào **quả cầu mở đơn vị** $`\tilde{\mathbf{z}} = \mathbf{z}/\sqrt{r_0^2 + \lVert\mathbf{z}\rVert_2^2} \in \mathbb{B}^{128}(1)`$. Các cặp gắn kết mạnh có thể tiến sát biên $`\lVert\tilde{\mathbf{z}}\rVert_2 \to 1`$, giúp khôi phục đuôi trên của `AUPRC` với `LABEL_SMOOTH = 0.0`; còn các phức hợp OOD không khớp co về gốc $`\mathbf{0}`$ ($`\ell \to b_0`$).
3. **Giải pháp cho hàm mục tiêu: neo tâm nhiệt động không khớp (*Non-Cognate Null Grounding*)**: Mỗi minibatch được ghép với đúng một hoán vị không khớp, đã loại va chạm, $`(d_i, p_{\pi(i)})`$. Các cặp không khớp này được neo về gốc của quả cầu đơn vị ($`\lVert\tilde{\mathbf{z}}(d_i, p_{\pi(i)})\rVert_2^2 + \max(0, \bar{\gamma} - \gamma_0)^2`$). Kết quả kỳ vọng là xóa **đối xứng** cả hai đường tắt đơn phương thức (thuần-`1` và thuần-`0`) mà không làm lệch hiệu chuẩn $`b_0`$, không tốn thêm chi phí encoder, và giữ trọn xếp hạng liên-protein trên `BindingDB random`.

---

## 2. Chẩn Đoán 3 Nguyên Nhân Đại Số Cốt Lõi Từ Vòng 1

### 2.1. Rò rỉ thành phần trung bình trong tích song tuyến (*Functional-ANOVA Carrier Leak*)

Xét phân tích phương sai hàm (Functional-ANOVA) của tích Hadamard giữa đặc trưng thuốc $`\mathbf{u}(d)`$ và đặc trưng protein $`\mathbf{v}(p)`$ với kỳ vọng quần thể $`\boldsymbol{\mu}_D = \mathbb{E}_d[\mathbf{u}(d)]`$, $`\boldsymbol{\mu}_P = \mathbb{E}_p[\mathbf{v}(p)]`$, và phần dư tâm 0 $`\Delta\mathbf{u}(d) = \mathbf{u}(d) - \boldsymbol{\mu}_D`$, $`\Delta\mathbf{v}(p) = \mathbf{v}(p) - \boldsymbol{\mu}_P`$:

```math
\mathbf{u}(d) \odot \mathbf{v}(p) = \underbrace{\boldsymbol{\mu}_D \odot \boldsymbol{\mu}_P}_{\text{const}} + \underbrace{\boldsymbol{\mu}_D \odot \Delta\mathbf{v}(p)}_{g_P(p)\text{: protein shortcut}} + \underbrace{\Delta\mathbf{u}(d) \odot \boldsymbol{\mu}_P}_{g_D(d)\text{: drug shortcut}} + \underbrace{\Delta\mathbf{u}(d) \odot \Delta\mathbf{v}(p)}_{h_{\text{int}}(d,p)\text{: pure interaction}}.
```

Chuẩn hóa tâm 0 **theo chiều kênh** ($`\text{LN}_{\text{no-aff}}`$ ở Vòng 1) chỉ ép trung bình theo trục đặc trưng bằng 0, nhưng **giữ nguyên thành phần trung bình quần thể** $`\boldsymbol{\mu}_D \neq \mathbf{0}`$ và $`\boldsymbol{\mu}_P \neq \mathbf{0}`$. Nhờ đó, đầu phân loại dễ dàng khai thác trực tiếp số hạng $`\boldsymbol{\mu}_D \odot \Delta\mathbf{v}(p)`$ để đọc danh tính họ protein $`g_P(p)`$ và $`\Delta\mathbf{u}(d) \odot \boldsymbol{\mu}_P`$ để đọc danh tính khung thuốc $`g_D(d)`$.

### 2.2. Bất đẳng hướng ESM-2 & Triệt tiêu độ lớn hai lần (*Double Scale-Invariance*)

- Embedding `ESM-2 35M` mang tính bất đẳng hướng mạnh: mọi residue trong cùng một chuỗi chia sẻ thành phần trung bình toàn chuỗi rất lớn. Khi attention trải phẳng trên trung vị `~225` residue (`41–49%` độ dài chuỗi), tổng gộp $`\bar{\mathbf{v}}`$ chủ yếu lặp lại vector trung bình họ protein.
- Trong `EquiBAN A3`, `self.ln(r)` chia bỏ độ chiếm dụng $`\gamma`$ nằm trong $`\bar{\mathbf{v}}`$ và khuếch đại nhiễu trung bình phân tán lên tới **`15–38x`** về đúng chuẩn $`\sqrt{64}=8`$; sau đó `head.ln1` tiếp tục chia bỏ $`\bar{\gamma}`$ lần thứ hai (do $`\lVert\mathbf{W}_1\mathbf{f}\rVert_2 \approx 6.4 \gg \lVert\mathbf{b}_1\rVert_2 \approx 0.58`$). Hệ quả là $`\partial \mathcal{L}/\partial \mu_{\text{solv}} \approx 0`$, đóng băng $`\mu_{\text{solv}}`$ (`0.500 -> 0.503`) suốt `53,800` bước cập nhật.

### 2.3. Hình học mặt cầu cứng $`\mathbb{S}^{127}`$, `LABEL_SMOOTH = 0.05` & Ghi nhớ khung thuốc `508K`

- **Mặt cầu cứng** $`\mathbb{S}^{127}`$ **không có tâm trung hòa**: Mọi biểu diễn — kể cả phức hợp OOD không có túi gắn khớp — đều bị ép nằm trên mặt cầu chuẩn $`\lVert\hat{\mathbf{z}}\rVert_2 = 1`$, nên khi shortcut sụp đổ trên `BindingDB cluster`, mô hình vẫn tự tin phát ra $`\lvert\ell\rvert \approx 2.6`$ đẩy `Val Loss` lên `1.3757`.
- **Nén đuôi trên & cổ chai độ rộng**: `LABEL_SMOOTH = 0.05` ghim mọi cặp dương vào cùng trần log-odds $`\ell^* = \ln\frac{2-\varepsilon}{\varepsilon} \approx 3.66`$, làm bẹt độ phân giải `AUPRC` ở đuôi xác suất cao; đồng thời bề rộng Hadamard `256` hẹp gấp `3x` so với `BANMasked` (`768`).
- **Ghi nhớ khung thuốc**: `EquiDrugGNN` Vòng 1 chiếm `507,872` tham số (`48.5%` mô hình) nhưng không có dropout trên nhánh MPNN/attention/residual, học thuộc lòng `4,885` khung thuốc của `BindingDB cluster` chỉ sau `4` epoch.

---

## 3. Công Thức Toán Học Hoàn Chỉnh Của 4 Khối (`EquiBAN v2`)

### 3.1. Khối 1: `GrandCanonicalBAN v2` — Căn Giữa Toàn Chuỗi & Bể Dung Môi Cường Độ Hằng (`262,160` tham số)

Cho đặc trưng nguyên tử $`\mathbf{H}_d \in \mathbb{R}^{B \times N \times 128}`$ (mask $`M_d`$) và đặc trưng residue $`\mathbf{H}_p \in \mathbb{R}^{B \times L \times 128}`$ (mask $`M_p`$, $`L_b = \sum_{j=1}^L M_{p,b,j}`$), mở rộng gấp đôi bề rộng tương tác lên $`H = 8`$ **head**, $`d_h = 64`$ ($`H d_h = 512`$ chiều, mọi phép chiếu tuyến tính không bias):

1. **Căn giữa toàn chuỗi protein (*Whole-Protein Sequence Centering*) cho cả Key và Value**: Đặt toán tử trung bình theo chuỗi có mặt nạ $`\text{mean}_{j'}(\mathbf{x}_{b,h,j'}) = \frac{1}{L_b}\sum_{j'=1}^L M_{p,b,j'}\mathbf{x}_{b,h,j'}`$. Khi đó:

```math
\begin{aligned}
\mathbf{k}'_{b,h,j} &= \mathbf{W}_{k,h}\mathbf{h}_{p,b,j} - \text{mean}_{j'}\!\left(\mathbf{W}_{k,h}\mathbf{h}_{p,b,j'}\right), &
\hat{\mathbf{k}}_{b,h,j} &= \frac{\mathbf{k}'_{b,h,j}}{\lVert\mathbf{k}'_{b,h,j}\rVert_2 + \epsilon} \in \mathbb{S}^{63}, \\
\mathbf{v}'_{b,h,j} &= \mathbf{W}_{v,h}\mathbf{h}_{p,b,j} - \text{mean}_{j'}\!\left(\mathbf{W}_{v,h}\mathbf{h}_{p,b,j'}\right), &
\tilde{\mathbf{v}}_{b,h,j} &= \frac{\mathbf{v}'_{b,h,j}}{\lVert\mathbf{v}'_{b,h,j}\rVert_2 + \epsilon}, \\
\check{\mathbf{v}}_{b,h,j} &= \tilde{\mathbf{v}}_{b,h,j} - \text{mean}_{j'}\!\left(\tilde{\mathbf{v}}_{b,h,j'}\right).
\end{aligned}
```

**Tính chất triệt tiêu đại số**: Do $`\sum_{j=1}^L M_{p,b,j}\check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}`$, mọi phép gộp phân tán gần đều trên toàn chuỗi protein ($`P_{b,h}(j \mid i) \approx \text{const}`$) đều **tự triệt tiêu chính xác về** $`\mathbf{0}`$, loại bỏ tận gốc *global average pooling* trên ESM-2.

2. **Query thuốc trên siêu cầu & Value thuốc tách rời tâm 0 theo tọa độ**:

```math
\hat{\mathbf{q}}_{b,h,i} = \frac{\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}}{\lVert\mathbf{W}_{q,h}\mathbf{h}_{d,b,i}\rVert_2 + \epsilon} \in \mathbb{S}^{63}, \qquad
\mathbf{u}'_{b,h,i} = \mathbf{W}_{u,h}\mathbf{h}_{d,b,i} - \bar{u}_{b,h,i}\mathbf{1}, \qquad
\tilde{\mathbf{u}}_{b,h,i} = \frac{\mathbf{u}'_{b,h,i}}{\lVert\mathbf{u}'_{b,h,i}\rVert_2 + \epsilon} \in \mathbb{S}^{63} \cap \mathbf{1}^\perp,
```

trong đó $`\bar{u}_{b,h,i} = \frac{1}{d_h}\sum_{c=1}^{d_h}(\mathbf{W}_{u,h}\mathbf{h}_{d,b,i})_c`$.

3. **Phân hoạch Langmuir với bể dung môi cường độ hằng** ($`L_0 = 400.0`$) & **khởi tạo lệch tầng (*staggered*)**:

```math
\begin{aligned}
\beta_h &= 1 + 19\,\sigma(2\,\text{raw}_{\beta,h}) \in (1, 20), &
\mu_h &= 0.05 + 0.80\,\sigma(2\,\text{raw}_{\mu,h}) \in (0.05, 0.85), \\
P_{b,h}(j \mid i) &= \frac{M_{p,b,j}\exp\!\left(\beta_h \langle \hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}\rangle\right)}{L_0 \exp(\beta_h \mu_h) + \sum_{j'=1}^{L} M_{p,b,j'}\exp\!\left(\beta_h \langle \hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j'}\rangle\right)}, &
\theta_{b,h,i} &= M_{d,b,i}\sum_{j=1}^{L} P_{b,h}(j \mid i) \in [0, 1).
\end{aligned}
```

Khởi tạo lệch tầng trên $`H = 8`$ head: $`\beta_h^{(0)} \in [6, 14]`$ và $`\mu_h^{(0)} \in [0.14, 0.42]`$ (chia đều trên 8 head) để đảm bảo phổ độ nhọn và ngưỡng hóa thế đa thang ngay từ epoch 0.

4. **Readout nội tại bậc nhất tỉ lệ** $`\sqrt{d_h}`$ — **XÓA HOÀN TOÀN `self.ln(r)`**:

```math
\begin{aligned}
\mathbf{z}_{b,h,i} &= \sqrt{64}\;\tilde{\mathbf{u}}_{b,h,i} \odot \left(\sum_{j=1}^{L} P_{b,h}(j \mid i)\,\check{\mathbf{v}}_{b,h,j}\right) \in \mathbb{R}^{64}, \\
\mathbf{f}_{b,h} &= \frac{\sum_{i=1}^{N} M_{d,b,i}\,\mathbf{z}_{b,h,i}}{m_0 + \sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i}} \in \mathbb{R}^{64} \quad (m_0 = 4.0), \\
\mathbf{f}_b &= \text{Drop}_{0.15}\!\left(\text{concat}_{h=1}^{8}\mathbf{f}_{b,h}\right) \in \mathbb{R}^{512}, \qquad
\bar{\gamma}_b = \frac{1}{H N_b}\sum_{h=1}^{8}\sum_{i=1}^{N} M_{d,b,i}\,\theta_{b,h,i} \in (0, 1).
\end{aligned}
```

Do không còn `self.ln(r)`, độ lớn $`\lVert\mathbf{f}_{b,h}\rVert_2`$ bảo toàn tuyến tính theo độ chiếm dụng $`\theta_{b,h,i}`$ khi túi gắn yếu ($`\sum_i \theta_{b,h,i} \ll m_0 \implies \mathbf{f}_{b,h} \to \mathbf{0}`$) và tự bão hòa nội tại khi túi gắn mạnh ($`\sum_i \theta_{b,h,i} \gg m_0`$), cắt đứt hoàn toàn rò rỉ kích thước $`N_b L_b`$ và giải phóng gradient $`\partial \mathcal{L}/\partial \mu_h`$, $`\partial \mathcal{L}/\partial \beta_h`$.

---

### 3.2. Khối 2: `UnitBallClassifier` — Bộ Phân Loại Quả Cầu Mở $`\mathbb{B}^{128}(1)`$ Bảo Toàn Điểm $`\mathbf{0}`$ (`163,970` tham số)

Loại bỏ cả `head.ln1` lẫn mọi bias ở tầng ẩn ($`\mathbf{W}_1 \in \mathbb{R}^{256 \times 512}`$, $`\mathbf{W}_2 \in \mathbb{R}^{128 \times 256}`$, đều `bias=False`):

```math
\begin{aligned}
\mathbf{z}_b &= \mathbf{W}_2\,\text{Drop}_{0.20}\!\left(\text{SiLU}(\mathbf{W}_1 \mathbf{f}_b)\right) \in \mathbb{R}^{128} \qquad \big(\mathbf{z}(\mathbf{0}) \equiv \mathbf{0}\big), \\
\tilde{\mathbf{z}}_b &= \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1) \qquad (r_0 = 0.35), \\
\ell_b &= s\,\langle \hat{\mathbf{w}}, \tilde{\mathbf{z}}_b \rangle + b_0, \qquad \hat{\mathbf{w}} = \frac{\mathbf{w}}{\lVert\mathbf{w}\rVert_2 + \epsilon} \in \mathbb{S}^{127}, \\
s &= s_{\max}\,\sigma(2\,\text{raw}_s) \in (0, 8.0] \qquad \big(s^{(0)} = 6.0,\; b_0^{(0)} = 0.0\big).
\end{aligned}
```

- **Cơ chế co bất định OOD (`D6`)**: Khi không có túi gắn khớp ($`\mathbf{f}_b \to \mathbf{0}`$), tính bảo toàn điểm 0 đảm bảo $`\mathbf{z}_b \to \mathbf{0} \implies \tilde{\mathbf{z}}_b \to \mathbf{0} \implies \ell_b \to b_0`$ (prior không gắn hiệu chuẩn), ngăn chặn hoàn toàn hiện tượng nổ `Val Loss = 1.3757` của mặt cầu cứng $`\mathbb{S}^{127}`$.
- **Giải nén đuôi trên (`D4`)**: Với `LABEL_SMOOTH = 0.0` và $`s_{\max} = 8.0`$, các phức hợp gắn kết mạnh tiến sát biên quả cầu $`\lVert\tilde{\mathbf{z}}_b\rVert_2 \to 1`$, khôi phục độ phân giải xếp hạng ở đuôi xác suất cao (`AUPRC`).

---

### 3.3. Khối 3: Hàm Mục Tiêu Hợp Nhất `Non-Cognate Null Grounding` (`0%` Chi Phí Encoder Phụ)

Trên mỗi minibatch $`\{(d_i, p_i, y_i)\}_{i=1}^{B}`$, ta đã có sẵn tensor biểu diễn $`(\mathbf{H}_{d,i}, \mathbf{H}_{p,i})`$ từ 2 encoder. Rút đúng **một hoán vị song ánh ngẫu nhiên** $`\pi`$ trên $`\{1, \dots, B\}`$ và tạo mặt nạ sạch va chạm (*collision-free mask*):

```math
m_i^{\text{cf}} = \mathbb{I}\!\left(p_{\pi(i)} \neq p_i \;\land\; d_{\pi(i)} \neq d_i \;\land\; (d_i, p_{\pi(i)}) \notin \mathcal{E}_{\text{train}}^+\right),
```

trong đó $`\mathcal{E}_{\text{train}}^+`$ là tập các cặp dương đã biết trong tập huấn luyện. Hàm mất mát duy nhất của `EquiBAN v2` (không làm mượt nhãn $`\varepsilon = 0.0`$, $`\lambda_{\text{null}} = 1.0`$, $`\gamma_0 = 0.10`$):

```math
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B} \text{BCEWithLogits}\!\left(\ell(d_i, p_i),\, y_i\right) + \lambda_{\text{null}}\,\frac{\sum_{i=1}^{B} m_i^{\text{cf}}\left[\lVert\tilde{\mathbf{z}}(d_i, p_{\pi(i)})\rVert_2^2 + \max\!\big(0,\, \bar{\gamma}(d_i, p_{\pi(i)}) - \gamma_0\big)^2\right]}{\sum_{i=1}^{B} m_i^{\text{cf}} + \epsilon}.
```

Chỉ cần tái sử dụng $`(\mathbf{H}_{d,i}, \mathbf{H}_{p,\pi(i)})`$ chạy qua nhánh tương tác nhẹ `GrandCanonicalBAN v2 + UnitBallClassifier`, **tốn `0%` chi phí tính toán bổ sung cho cả `EquiDrugGNN v2` lẫn `EquiProteinESM`**.

#### Chứng Minh 3 Dòng Giải Đáp Đồng Thời `D3`, Nghịch Lý `BindingDB random` & Thực Thể Thuần-1 / Thuần-0

1. **Chặn bình phương cả hai đường tắt đơn phương thức & bảo toàn hiệu chuẩn** $`b_0`$: Khai triển $`\ell(d, p) - b_0 = s\langle \hat{\mathbf{w}}, \tilde{\mathbf{z}}(d, p)\rangle = c_0 + g_D(d) + g_P(p) + h_{\text{int}}(d, p)`$ theo phân tích ANOVA trực giao dưới phân phối tích $`d \perp p`$. Vì $`g_D(d)`$, $`g_P(p)`$ và $`h_{\text{int}}(d, p)`$ trực giao nhau trong $`L^2(\mathbb{P}_D \otimes \mathbb{P}_P)`$ và $`\lvert\langle \hat{\mathbf{w}}, \tilde{\mathbf{z}}\rangle\rvert \le \lVert\tilde{\mathbf{z}}\rVert_2`$:

```math
\max\!\Big(\mathbb{E}\big[g_P(p)^2\big],\; \mathbb{E}\big[g_D(d)^2\big]\Big) \le \mathbb{E}_{d \perp p}\!\Big[\big(\ell(d, p) - b_0\big)^2\Big] \le s^2\,\mathbb{E}_{d \perp p}\!\Big[\lVert\tilde{\mathbf{z}}(d, p)\rVert_2^2\Big].
```

Do đó, cực tiểu hóa $`\lVert\tilde{\mathbf{z}}(d_i, p_{\pi(i)})\rVert_2^2`$ ép **cả hai đường tắt dương (thuần-`1`) lẫn đường tắt âm (thuần-`0`)** hội tụ đối xứng về 0. Đồng thời $`\frac{\partial \mathcal{L}_{\text{null}}}{\partial b_0} \equiv 0`$, giữ nguyên hoàn toàn xác suất tiên nghiệm đã hiệu chuẩn $`b_0`$.

2. **Khác biệt bản chất so với Negative-Sampling BCE (xử lý đối xứng thuần-`0` & thuần-`1`)**: Negative-sampling BCE gán nhãn giả $`y = 0`$ cho cặp ghép ngẫu nhiên, đẩy $`\tilde{\mathbf{z}}(d_i, p_{\pi(i)}) \to -\hat{\mathbf{w}}`$ — điều này **thưởng ngược** cho mọi thực thể thuần-`0` phát tín hiệu shortcut mạnh về hướng $`-\hat{\mathbf{w}}`$! Trái lại, neo tâm $`\lVert\tilde{\mathbf{z}}\rVert_2^2`$ phạt hướng $`-\hat{\mathbf{w}}`$ và hướng $`+\hat{\mathbf{w}}`$ **ngang nhau**, buộc mọi cặp không khớp phải sụp về đúng gốc $`\mathbf{0}`$ thay vì chạy về cực âm.

3. **Hóa giải trọn vẹn Nghịch lý `BindingDB random`**: Trên `BindingDB random` (nơi `29.7%` dòng kiểm thử thuộc protein thuần `0/1`), các cặp gắn kết thật (*cognate binders*) $`(d_{\text{cog}}, p^+)`$ có khớp túi–phối tử đặc hiệu nên đạt $`\tilde{\mathbf{z}} \to +\hat{\mathbf{w}}`$ với logit $`\ell \approx b_0 + s \approx +4.2`$, trong khi các cặp mồi không khớp (*non-cognate decoys*) nằm quanh gốc $`\mathbf{0}`$ ($`\ell \approx b_0 \approx -1.8`$) hoặc đụng độ lập thể ($`\ell \lt b_0`$). Khoảng biên tách biệt > 6 logit giữa cặp thật và cặp không khớp tự nhiên bảo toàn xếp hạng liên-protein để **vượt mốc `AUROC > 0.965+`** trên `BindingDB random`, đồng thời kéo `Drug-Shuffled AUROC` giảm hẳn về vùng `0.50–0.58`.

---

### 3.4. Khối 4: `EquiDrugGNN v2` Cân Đối & Chính Quy Hóa (`309,800` tham số, 3 Khối Pre-LN)

Cắt gọn gần `40%` số tham số so với Vòng 1 (`507,872 -> 309,800`) và bổ sung dropout đồng bộ trên toàn bộ đường truyền tin, attention và residual để triệt tiêu bẫy ghi nhớ `4,885` khung thuốc (`D5`):

- **Đầu vào ngang bằng chuẩn**: Đúng `80-D` (`74-D` nguyên tử chuẩn từ `featurizer.py` + `6-D` RWSE đồ thị thuần $`k=2\dots 7`$) → `Linear(80, 128)` + `LayerNorm(128)` + inverted atom dropout `0.10`.
- **3 khối Pre-LN đối xứng** (mỗi khối `99,640` tham số):
  1. `LN1(128)` + **4-Bond MPNN**: điều chế liên kết `g_bond(4, 128)` + phép chiếu chia sẻ `W_bond(128, 128)` (không bias) + `Drop(0.15)`.
  2. **4-Head Symmetric Geodesic Attention**: chia sẻ cơ sở query–key đối xứng `W_qk(128, 128)`, `W_v(128, 128)`, `proj(128, 128)` (không bias), cộng `dist_bias(10, 4)` (khoảng cách BFS $`d_{\text{sp}} \in \{0\dots 8, \ge 9\}`$) và `bond_bias(4, 4)`, với `attn_drop = 0.15` và `res_drop = 0.15`.
  3. `LN2(128)` + **GELU FFN** (`128 -> 128 -> 128`, `Drop(0.15)`).
- **Đầu ra**: `LN_out(128)`.
- **Encoder Protein (`EquiProteinESM`, `309,696` tham số)**: Giữ nguyên đúng bảng `esm_embed.py` (`esm2_t12_35M_UR50D`, `max_len = 1022`) qua `FrozenTableRef`, kiến trúc 3 khối Pre-LN Dilated Residual `Conv1d` (`k=5, d=(1,2,4)`), tăng nhẹ `token_drop = 0.15`.

---

## 4. Bảng Kiểm Kê Tham Số Chính Xác, Siêu Tham Số & Đối Chiếu `D1–D7`

### 4.1. Bảng Kiểm Kê Tham Số (`1,045,626` ≤ 1.08M, `0` BatchNorm)

| Khối kiến trúc | Đặc tả chính | Tham số | Tỉ trọng | So với Vòng 1 |
|---|---|---:|---:|---:|
| **`EquiDrugGNN v2`** | `80->128` + `3` khối Pre-LN (4-Bond MPNN + 4-Head Sym. Geodesic Attn + FFN `128->128->128`, `Drop 0.15`) + `LN_out` | **`309,800`** | `29.6%` | `-198,072` (`-39.0%`) |
| **`EquiProteinESM`** | `esm2_t12_35M` (`FrozenTableRef`) + `LN_in` + `token_drop 0.15` + `Conv1d(480,128)` + `3` khối Dilated ResConv (`k=5, d=1,2,4`) | **`309,696`** | `29.6%` | `0` |
| **`GrandCanonicalBAN v2`** | $`H=8, d_h=64`$ (512 chiều): `W_q, W_k, W_u, W_v` (`4 x 128x512`, `bias=False`) + `raw_beta[8]` + `raw_mu[8]` | **`262,160`** | `25.1%` | `+131,080` (`2x` chiều) |
| **`UnitBallClassifier`** | `W_1(512,256,bias=False)` + `SiLU` + `Drop 0.20` + `W_2(256,128,bias=False)` + $`\mathbb{B}^{128}(1)`$ + `w[128]` + `raw_s[1]` + `b_0[1]` | **`163,970`** | `15.7%` | `+64,640` |
| **TỔNG CỘNG** | **`0` tầng `BatchNorm`** (thấp hơn `DrugBAN` `1.072M`, `HT v2.0` `1.081M` & `EquiBAN V1` `1.048M`) | **`1,045,626`** | **`100.0%`** | **`-2,352`** |

### 4.2. Thiết Lập Tối Ưu Hóa & Siêu Tham Số Chuẩn

- **Điều kiện so sánh công bằng**: `SOLVER.LR = 5e-5` cho toàn bộ trọng số mạng, `MAX_EPOCH = 100`, `SEED = 42`, `BATCH_SIZE = 64` (`random`) / `32` (`cluster`), `WARMUP = 3` epoch, `COSINE = True`, `CLIP = 2.0`, `EMA = 0.999`, `DECODER.BINARY = 1`, `LABEL_SMOOTH = 0.0`.
- **Tốc độ học riêng `10x` chỉ cho 18 tham số vô hướng nhiệt động/tỉ lệ**: Nhóm riêng `LR = 5e-4` (`WD = 0.0`) áp dụng **duy nhất** cho `18` vô hướng (`raw_beta[8]`, `raw_mu[8]`, `raw_s[1]`, `b_0[1]`) nhằm bảo đảm phản ứng nhiệt động kịp thời trong khi toàn bộ `1,045,608` trọng số mạng vẫn khóa chặt ở `LR = 5e-5`.
- **Weight Decay tách biệt (`AdamW`)**: `WD = 0.01` (`random`) / `0.05` (`cluster`) chỉ áp dụng trên các ma trận trọng số 2D; `WD = 0.0` cho mọi `LayerNorm`, bias, `dist_bias`, `bond_bias`, `g_bond`, `w`, và 18 tham số vô hướng.
- **Hằng số vật lý cố định (không dò trên `target_test`)**: $`L_0 = 400.0`$, $`m_0 = 4.0`$, $`r_0 = 0.35`$, $`s_{\max} = 8.0`$, $`\lambda_{\text{null}} = 1.0`$, $`\gamma_0 = 0.10`$.

### 4.3. Bảng Ánh Xạ Khép Kín Với 7 Yêu Cầu Bắt Buộc (`D1–D7`)

| Yêu cầu Critic V1 | Cơ chế giải quyết trực tiếp trong `EquiBAN v2` |
|---|---|
| **`D1`** (Xóa *Double Scale-Invariance*, $`L_{\text{eff}}/L \le 20\%`$) | Xóa `self.ln(r)` và `head.ln1`; căn giữa toàn chuỗi key/value; bể hằng $`L_0 = 400`$; `10x` LR trên `raw_beta[8], raw_mu[8]`. |
| **`D2`** (Chặn $`g_P(p) + g_D(d)`$ ngay trong readout bilinear) | Căn giữa $`\check{\mathbf{v}}`$ triệt tiêu gộp phân tán toàn chuỗi; readout bậc nhất $`m_0 + \sum_i \theta`$ loại rò rỉ kích thước; $`\mathbf{z}(\mathbf{0}) = \mathbf{0}`$. |
| **`D3`** (Đúng 1 mục tiêu chống shortcut + giải Nghịch lý `BDB random`) | `Non-Cognate Null Grounding` ($`\lambda_{\text{null}} = 1.0`$) với chứng minh 3 dòng xóa đối xứng thuần-`1`/thuần-`0` & bảo toàn biên > 6 logit. |
| **`D4`** (Giải nén đuôi `AUPRC` & tăng độ rộng tương tác) | Đặt `LABEL_SMOOTH = 0.0`, mở rộng $`H=8, d_h=64`$ (`512` chiều, gấp `2x` Vòng 1), mở biên quả cầu $`\mathbb{B}^{128}(1)`$ với $`s_{\max}=8.0`$. |
| **`D5`** (Chặn ghi nhớ khung thuốc của `EquiDrugGNN`) | Cắt gọn `508K -> 310K` (3 khối đối xứng) + bổ sung đồng bộ `Drop = 0.15` trên MPNN, attention, residual và FFN. |
| **`D6`** (Co bất định OOD thay cho chặn rỗng `10 nats`) | Quả cầu mở $`\mathbb{B}^{128}(1)`$ không bias bảo toàn điểm 0: cặp không khớp tự co $`\tilde{\mathbf{z}} \to \mathbf{0} \implies \ell \to b_0`$, chặn trôi `Val Loss`. |
| **`D7`** (Vượt 4 benchmark + bộ metric không-shortcut) | Đạt đồng thời cả `random`, `cluster`, `2x2 Semi-Cold` (`Seen-D/Unseen-P`), $`\text{AUROC}_{\text{intra-P/D}}`$, `Counter-Marg Acc` & $`\Delta_{\text{int}}`$. |

---

## 5. Kế Hoạch Kiểm Chứng Cơ Chế & Ablation 3 Bước Vòng 2

### 5.1. Ma Trận Ablation Tích Lũy 3 Bước (Ưu Tiên Kiểm Định Trên `BindingDB cluster` & `BindingDB random`)

| Phiên bản | Thành phần thay đổi tích lũy | Giả thuyết định lượng cần kiểm chứng |
|---|---|---|
| **`B1` (`Geom-Only`)** | `EquiDrugGNN v2` (`310K`) + `GrandCanonicalBAN v2` ($`H=8`$, Sequence Centering, bỏ `self.ln(r)`) + `UnitBallClassifier` ($`\mathbb{B}^{128}(1)`$, `LABEL_SMOOTH=0.0`), đặt $`\lambda_{\text{null}} = 0.0`$ | Đo riêng tác động của sửa hình học & mở rộng `512` chiều: kiểm chứng $`L_{\text{eff}}/L`$ co xuống ≤ 20%, $`\beta_h, \mu_h`$ thực sự được cập nhật, `BindingDB random AUPRC` hết tụt đuôi trên, và `BindingDB cluster` dừng sụp đổ sớm. |
| **`B2` (`+Null-Ball`)** | **`B1`** + bật neo tâm quả cầu $`\lambda_{\text{null}} = 1.0`$ nhưng chỉ phạt $`\lVert\tilde{\mathbf{z}}\rVert_2^2`$ (chưa phạt vượt ngưỡng chiếm dụng $`\bar{\gamma}`$) | Đo riêng hiệu lực định lý ANOVA: `Drug-Shuffled AUROC` giảm mạnh về `0.50–0.58`, `BindingDB cluster` vượt **`>= 0.700`**, `Counter-Marg Acc >= 70%`, đồng thời `BindingDB random Overall AUROC` **không tụt** mà vượt **`>= 0.965`**. |
| **`B3` (`Full EquiBAN v2`)** | **`B2`** + bật đầy đủ phạt chiếm dụng không khớp $`\max(0, \bar{\gamma} - \gamma_0)^2`$ ($`\gamma_0 = 0.10`$) trên **cả 4 benchmark chuẩn + Ma trận `2x2 Semi-Cold`** | Kiểm chứng tách biệt tuyệt đối vật lý túi gắn ($`\gamma_{\text{pos}} \gg \gamma_{\text{neg}}`$, $`L_{\text{eff}}/L \le 20\%`$), `OOD Test Loss < 0.68` ổn định tới ep 100, và vượt trọn bảng ngưỡng `D7`. |

### 5.2. Bộ Kiểm Chứng Cơ Chế Bắt Buộc Trong Báo Cáo Thực Nghiệm Vòng 2

1. **Động lực học vật lý túi gắn**: Theo dõi theo từng epoch quỹ đạo $`\beta_h, \mu_h`$ (8 head), trung vị $`L_{\text{eff}}/L`$ (mục tiêu ≤ 20%), khoảng cách $`\gamma_{\text{pos}} - \gamma_{\text{neg}}`$, và hệ số tương quan bất biến kích thước $`\lvert\rho(\lvert\ell\rvert, N \cdot L)\rvert \le 0.08`$.
2. **Phân bố bán kính quả cầu** $`\lVert\tilde{\mathbf{z}}\rVert_2`$: So sánh trực tiếp phân phối $`\lVert\tilde{\mathbf{z}}\rVert_2`$ giữa 3 nhóm — (i) cặp gắn kết thật (`cognate positive`), (ii) cặp không gắn thật (`true negative`), và (iii) cặp tráo ngẫu nhiên / OOD chưa thấy — để xác nhận cặp OOD thực sự co hướng tâm về $`\mathbf{0}`$ thay vì bám biên `1.0`.
3. **Trọn bộ kiểm định không-shortcut (`D7` Phần B)**: Báo cáo đầy đủ $`\text{AUROC}_{\text{intra-P}}`$, $`\text{AUROC}_{\text{intra-D}}`$, `Drug-Shuffled AUROC`, `Pure Interaction Gain` ($`\Delta_{\text{int}}`$), `Counter-Marginal Acc & AUROC`, cùng đánh giá đầy đủ trên **Ma trận `2x2 Semi-Cold` của `BindingDB`** (đặc biệt ô `Seen-D / Unseen-P`: mục tiêu `AUROC >= 0.71`, $`\Delta_{\text{int}} \ge +0.14`$, $`\text{AUROC}_{\text{intra-P}} \ge 0.68`$, `Loss < 0.68`).
