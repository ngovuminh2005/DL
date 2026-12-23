# Cơ Sở Lý Thuyết Và Đặc Tả Kiến Trúc Của `EquiBAN`

**Định vị nghiên cứu:** Xây dựng từ nguyên lý gốc kiến trúc **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*) nhằm khắc phục trực diện bốn hạn chế thực nghiệm của mô hình **`DrugBAN`** gốc (Bai et al., *Nature Machine Intelligence* 2023) trong cùng ngân sách tham số huấn luyện (`1,045,626` tham số so với `1,071,366` của `DrugBAN`), hoàn toàn không dùng `BatchNorm` (`0` `BatchNorm`, `0` buffer đăng ký) và sử dụng một tốc độ học đồng nhất **`LR = 5e-5`**.

---

## 1. Động Lực Nghiên Cứu: Từ 4 Hạn Chế Của `DrugBAN` Đến Hai Cơ Chế Của `EquiBAN`

### 1.1. Bốn hạn chế cấu trúc của `DrugBAN` gốc

Kiểm tra cơ chế vận hành và đo đạc định lượng trên `DrugBAN` gốc (`1,071,366` tham số, `10` lớp `BatchNorm1d`, `30` buffer thống kê lô) chỉ ra bốn điểm nghẽn chính:

1. **Học thuộc đường tắt đơn phương thức phía protein:** Khi thiếu một trạng thái "không tương tác" làm mốc chuẩn và thiếu cơ chế phạt khi ghép lệch cặp thuốc–protein, mô hình dễ dựa vào tần suất nhãn dương/âm riêng của từng protein thay vì học tương tác hóa học chéo. Thực nghiệm cho thấy khi tráo ngẫu nhiên phân tử thuốc trên `BindingDB Random`, `DrugBAN` vẫn đạt `Drug-Shuf AUROC = 0.7734`, nhưng khi gặp protein mới hoàn toàn (`Unseen-Prot`) thì rơi xuống `0.5601`.
2. **Thiên vị theo độ dài chuỗi và nhiễu vùng đệm trong `BANLayer`:** Ở chế độ mặc định (`softmax = False`), `BANLayer` nhân song tuyến tính các đặc trưng không âm sau `ReLU` rồi cộng tổng trực tiếp trên toàn bộ $`N_b \times L_b`$ cặp nguyên tử–axit amin (bao gồm cả vị trí đệm), khiến độ lớn đặc trưng và biên độ logit phình giả tạo theo kích thước cặp phân tử.
3. **Quá tự tin xác suất và vỡ hiệu chuẩn khi lệch phân phối:** Việc đặt `10` lớp `BatchNorm1d` xuyên suốt GCN (`3`), CNN (`3`), BAN (`1`), MLP (`3`) nối với tầng xuất tuyến tính không giới hạn chuẩn làm logit phình lớn và thống kê lô mất hiệu lực khi dịch chuyển sang cụm phân tử/protein mới (`Test Loss = 0.7241 > ln 2` ngay trên `BioSNAP Random` và `0.9194` trên `Unseen-Prot`).
4. **Thiếu hình học liên kết hóa học và thông tin tiến hóa protein:** Đồ thị phân tử thuốc trong `DrugBAN` chỉ dùng ma trận kề nhị phân (không phân biệt bậc liên kết hay khoảng cách đường đi ngắn nhất trên khung phân tử), trong khi chuỗi protein học từ đầu bằng tích chập `1D` cục bộ nên thiếu thông tin tiến hóa khi gặp họ protein lạ.

### 1.2. Tóm tắt hai cơ chế cốt lõi của `EquiBAN`

- **Cơ chế 1 — Chú ý song tuyến tính có trạng thái dung môi tỷ lệ theo chiều dài chuỗi (`GrandCanonicalBAN`) & đầu phân loại cầu đơn vị mở (`UnitBallClassifier`):** Mỗi nguyên tử thuốc cạnh tranh gắn giữa $`L_b`$ axit amin và một trạng thái dung môi tự do có trọng số tỷ lệ tuyến tính với độ dài protein $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$ để triệt tiêu thiên vị độ dài chuỗi; đồng thời giữ nguyên khóa `K` (bảo toàn dấu ấn họ protein) nhưng trừ trung bình theo chuỗi trên giá trị `V` (xóa sạch chú ý nền dàn đều), rồi chiếu qua cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ không bias nhằm khóa cứng biên độ logit mà không cần `BatchNorm`.
- **Cơ chế 2 — Phạt ghép lệch cặp ngay trong batch (`Non-Cognate Null-Space Regularization`, `+0` tham số):** Tận dụng ngay các đặc trưng đã mã hóa trong batch qua một hoán vị không điểm bất động $`\pi`$ (không chạy lại bộ mã hóa), mô hình ép toàn bộ `127` chiều trực giao với trục phân loại tách đạo hàm về `0` để xóa kênh đường tắt đơn phương thức, đồng thời chỉ đặt rào chắn một phía ở `-0.05` nhằm tránh phạt oan các tương tác dương chưa được thí nghiệm (*Positive-Unlabeled*).

---

## 2. Đặc Tả Kiến Trúc `EquiBAN` Từ Nguyên Lý Gốc

Toàn bộ kiến trúc `EquiBAN` gồm bốn mô-đun liên kết chặt chẽ với tổng cộng **`1,045,626` tham số huấn luyện**, **`0` `BatchNorm`** và **`0` buffer đăng ký**.

### 2.1. Bộ mã hóa phân tử thuốc (`EquiDrugGNN`, `309,800` tham số)

- **Vấn đề & trực giác:** Để phân biệt chính xác dược học nhóm chức mà không dùng nút đệm ảo hay `BatchNorm`, mỗi nguyên tử cần biết đồng thời cấu trúc vòng cục bộ (qua bước đi ngẫu nhiên tự quay lại), loại liên kết hóa học (`đơn`, `đôi`, `ba`, `thơm`) và khoảng cách đường đi ngắn nhất tới các nguyên tử khác trên phân tử.
- **Công thức biểu diễn:** Đặc trưng đầu vào `80` chiều của nguyên tử $`i`$ ghép `74` đặc trưng hóa lý nguyên tử với `6` đặc trưng bước đi ngẫu nhiên (*Random-Walk Structural Encoding*, RWSE) bậc $`k = 2, \dots, 7`$:

```math
\mathbf{x}_i = \Big[\mathbf{x}_i^{\text{atom}},\; \big((\mathbf{D}^{-1}\mathbf{A})^k\big)_{i,i}\Big]_{k=2}^{7} \in \mathbb{R}^{80}
```

Đồ thị thuốc đi kèm `4` ma trận kề theo bậc liên kết $`\mathbf{A}_r \in \{0, 1\}^{N_b \times N_b}`$ ($`r \in \{\text{single}, \text{double}, \text{triple}, \text{aromatic}\}`$) và ma trận khoảng cách đường đi ngắn nhất BFS $`d_{\text{sp}}(i, j) \in \{0, 1, \dots, 8, \ge 9\}`$. Sau tầng chiếu `80 -> 128` và `LayerNorm`, `3` khối Pre-LN (`99,640` tham số/khối, `Dropout = 0.15`) xử lý $`\tilde{\mathbf{H}} = \mathrm{LN}_1(\mathbf{H})`$ qua hai nhánh song song:

1. *Truyền tin `4` loại liên kết dùng chung cơ sở:* Với ma trận kề chuẩn hóa bậc $`\hat{\mathbf{A}}_r = \mathbf{D}_+^{-1/2}\mathbf{A}_r\mathbf{D}_+^{-1/2}`$ ($`\mathbf{D}_+ = \mathrm{diag}(d_i + 1)`$), ma trận chiếu chung không bias $`\mathbf{W}_{\text{bond}} \in \mathbb{R}^{128 \times 128}`$ và cổng kênh theo loại liên kết $`\mathbf{g}_{\text{bond}} \in \mathbb{R}^{4 \times 128}`$:

```math
\mathbf{M}_i = \sum_{r=1}^{4} \mathbf{g}_{\text{bond},r} \odot \left(\sum_{j=1}^{N_b} (\hat{\mathbf{A}}_r)_{i,j}\,\mathbf{W}_{\text{bond}}\tilde{\mathbf{h}}_j\right)
```

2. *Tự chú ý đồ thị có thiên vị khoảng cách trắc địa:* `4` đầu chú ý `24` chiều (`qkv: 128 -> 288`, `proj: 96 -> 128`, không bias) cộng thiên vị khoảng cách $`b_{\text{dist}}^{(h)}(d_{\text{sp}}(i, j))`$ (`Embedding(10, 4)`, khởi tạo `0`) và thiên vị loại liên kết $`\sum_{r=1}^{4} (\mathbf{A}_r)_{i,j}\,b_{\text{bond},r}^{(h)}`$ (khởi tạo `0`), che mặt nạ chặt cho các nút thực $`M_{d,b,j} \in \{0, 1\}`$ tạo đầu ra $`\mathbf{O}`$.

Cập nhật thặng dư $`\mathbf{H} \leftarrow \mathbf{H} + \mathrm{Drop}(\mathbf{M}) + \mathrm{Drop}(\mathbf{O})`$ nối tiếp khối `FFN` Pre-LN (`128 -> 128 -> 128`, `GELU`, `Dropout = 0.15`) và `LayerNorm(128)` nhân mặt nạ nguyên tử thực cho đầu ra $`\mathbf{H}_d \in \mathbb{R}^{B \times N_b \times 128}`$.

### 2.2. Bộ mã hóa chuỗi protein (`EquiProteinESM`, `309,696` tham số)

- **Vấn đề & trực giác:** Để bổ sung ngữ cảnh tiến hóa cho họ protein mới mà không làm phình tham số huấn luyện hay rò rỉ giá trị đệm, mô hình sử dụng đặc trưng tiền huấn luyện đóng băng kết hợp tích chập giãn nở có mặt nạ nghiêm ngặt trước và sau mỗi tầng.
- **Cấu trúc xử lý:** Tra cứu đặc trưng từ bảng đóng băng **`ESM-2 (35M)`** (`480` chiều/axit amin, lưu ngoài danh sách tham số và buffer), chuẩn hóa qua `LayerNorm` có mặt nạ $`\mathbf{M}_p`$, áp dụng *inverted token dropout* (`p = 0.10`), nén qua `Conv1d(480 -> 128, k = 1)`, rồi đưa qua `3` khối Pre-LN `Conv1d(128 -> 128, k = 5)` với hệ số giãn nở $`d \in \{1, 2, 4\}`$ (trường tiếp nhận hiệu dụng `29` axit amin, `GELU`, `Dropout = 0.15`), luôn nhân mặt nạ $`\mathbf{M}_p`$ đặt vị trí đệm về `0` tuyệt đối trước và sau tích chập, kết thúc bằng `LayerNorm(128)` nhân mặt nạ để xuất $`\mathbf{H}_p \in \mathbb{R}^{B \times L_b \times 128}`$.

### 2.3. Cơ chế 1a — Chú ý song tuyến tính có trạng thái dung môi tỷ lệ chiều dài (`GrandCanonicalBAN`, `262,160` tham số)

#### Vấn đề và trực giác thiết kế

Khi một nguyên tử thuốc tương tác với chuỗi protein dài $`L_b`$, phép cộng không chuẩn hóa của `DrugBAN` bị phình biên độ theo $`L_b`$, còn `softmax` chuẩn lại ép tổng xác suất gắn bằng `1` (ngay cả khi thuốc không gắn) và làm pha loãng tín hiệu theo $`1 / L_b`$. Bằng cách đưa thêm một **trạng thái dung môi không gắn** có trọng số tỷ lệ tuyến tính với chiều dài thực của chuỗi $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, thừa số $`L_b`$ ở tử và mẫu tự động triệt tiêu. Đồng thời, ta giữ nguyên khóa `K` để nhận diện họ protein nhưng trừ trung bình chuỗi trên giá trị `V` để mọi chú ý dàn đều không đặc hiệu tự tích phân về $`\mathbf{0}`$.

#### Công thức toán học

Với `H = 8` đầu chú ý ($`d_h = 64`$, tổng chiều `512`), bốn ma trận chiếu không bias $`\mathbf{W}_q, \mathbf{W}_u, \mathbf{W}_k, \mathbf{W}_v \in \mathbb{R}^{512 \times 128}`$ đi kèm toán tử trừ trung bình kênh và chuẩn hóa đơn vị $`\mathcal{S}(\mathbf{x}) = (\mathbf{x} - \bar{x}\mathbf{1}) / (\lVert\mathbf{x} - \bar{x}\mathbf{1}\rVert_2 + \varepsilon)`$ ($`\varepsilon = 10^{-6}`$) đưa cả bốn nhánh $`\hat{\mathbf{q}}_{b,h,i}, \tilde{\mathbf{u}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}, \tilde{\mathbf{v}}_{b,h,j}`$ lên mặt cầu đơn vị $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$.

Khóa $`\hat{\mathbf{k}}_{b,h,j}`$ không trừ trung bình theo chuỗi; riêng giá trị $`\check{\mathbf{v}}_{b,h,j}`$ được trừ trung bình có mặt nạ theo chiều dài chuỗi thực $`L_b`$ (`2` lượt tính ở `fp32`, sai số tổng dư dưới `1e-7`):

```math
\check{\mathbf{v}}_{b,h,j} = \left(\tilde{\mathbf{v}}_{b,h,j} - \frac{1}{L_b}\sum_{j'=1}^{L_b} \tilde{\mathbf{v}}_{b,h,j'}\right) M_{p,b,j}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}
```

Điểm tương tác cặp $`a_{b,h,i,j} = \beta_h \langle\hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}\rangle`$ cạnh tranh với trạng thái dung môi $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, trong đó hệ số độ sắc chú ý $`\beta_h`$ và ngưỡng dung môi $`\mu_h`$ được tham số hóa bị chặn:

```math
\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h) \in (1, 20), \qquad \beta_h^{(0)} = \mathrm{linspace}(6.0, 12.0, 8)
```

```math
\mu_h = 0.65\,\sigma(4\tilde{\mu}_h) \in (0, 0.65), \qquad \mu_h^{(0)} = \mathrm{linspace}(0.08, 0.15, 8)
```

Phân bố xác suất gắn $`P_{b,h}(j \mid i)`$ và tổng xác suất gắn của từng nguyên tử $`\theta_{b,h,i}`$ (tính ổn định qua `logsumexp`) là:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(a_{b,h,i,j})}{L_b\exp(\beta_h \mu_h) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(a_{b,h,i,j'})}, \qquad \theta_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h}(j \mid i) \in (0, 1)
```

với xác suất gắn trung bình theo đầu $`\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\theta_{b,h,i}`$ và toàn mô hình $`\bar{\gamma}_b = \frac{1}{H}\sum_{h=1}^{H} \gamma_{b,h}`$. Bước gộp đặc trưng bậc nhất chuẩn hóa theo tổng xác suất gắn được định nghĩa bởi:

```math
\mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N_b} M_{d,b,i}\,\sqrt{64}\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(P_{b,h}\check{\mathbf{v}}_{b,h}\right)_i}{4.0 + \sum_{i=1}^{N_b} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \mathrm{Drop}_{0.15}\!\Big(\mathrm{concat}_{h=1}^{8}(\mathbf{f}_{b,h})\Big) \in \mathbb{R}^{512}
```

#### Tính chất đảm bảo — Bất biến độ dài chuỗi tại Epoch 0

Tại điểm khởi tạo, hai vectơ độc lập $`\hat{\mathbf{q}}, \hat{\mathbf{k}} \in \mathbb{S}^{63} \cap \mathbf{1}^\perp`$ có tích vô hướng $`s = \langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle`$ với $`\mathbb{E}[s] = 0`$ và $`\mathrm{Var}(s) = 1/63`$, cho $`\mathbb{E}[\exp(\beta_h s)] \approx \exp(\beta_h^2 / 126)`$. Tổng trọng số gắn trên $`L_b`$ axit amin xấp xỉ $`L_b \exp(\beta_h^2 / 126)`$, làm $`L_b`$ triệt tiêu hoàn toàn giữa tử và mẫu:

```math
\gamma_h^{(0)} \approx \frac{L_b\exp(\beta_h^2 / 126)}{L_b\exp(\beta_h \mu_h^{(0)}) + L_b\exp(\beta_h^2 / 126)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003
```

Nhờ đó, xác suất gắn khởi điểm hoàn toàn độc lập với độ dài chuỗi protein $`L_b \in [32, 1022]`$.

### 2.4. Cơ chế 1b — Đầu phân loại cầu đơn vị mở (`UnitBallClassifier`, `163,970` tham số)

- **Vấn đề & trực giác:** Đầu MLP có bias và không giới hạn chuẩn trọng số dễ phóng đại nhiễu OOD thành logit cực lớn. Thay vào đó, một mạng hai tầng không bias có chặn chuẩn Frobenius tiếp nối phép chiếu vào cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ sẽ vừa bảo toàn điểm gốc ($`\mathbf{0} \mapsto \mathbf{0}`$), vừa khóa cứng biên độ logit tối đa.
- **Công thức toán học:** Với `fc1: 512 -> 256` ($`c_1 = 1.5\sqrt{512} \approx 33.94`$) và `fc2: 256 -> 128` ($`c_2 = 1.5\sqrt{128} \approx 16.97`$) không bias, cùng bán kính chuyển tiếp $`r_0 = 0.50`$:

```math
\mathbf{W}_{k,\text{eff}} = \mathbf{W}_k \cdot \min\!\left(1,\; \frac{c_k}{\lVert\mathbf{W}_k\rVert_F}\right), \qquad \mathbf{z}_b = \mathbf{W}_{2,\text{eff}}\,\mathrm{Drop}_{0.20}\!\big(\mathrm{SiLU}(\mathbf{W}_{1,\text{eff}}\mathbf{f}_b)\big) \in \mathbb{R}^{128}
```

```math
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1), \qquad \ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle
```

với $`\hat{\mathbf{w}} = \mathbf{w} / (\lVert\mathbf{w}\rVert_2 + 10^{-6})`$, $`s = 8.0\,\sigma(2\tilde{s}) \in (0, 8.0)`$ ($`s^{(0)} = 6.0`$), và $`b_0 = b_{\text{prior}} + 0.85\tanh(\tilde{b}_0)`$ neo quanh $`b_{\text{prior}} = \mathrm{logit}(\bar{y}_{\text{train}})`$.
- **Tính chất đảm bảo:** Mọi đầu vào đều thỏa mãn chặn cứng $`\lvert\ell_b - b_0\rvert \lt s \lt 8.0`$, và khi thiếu tín hiệu tương tác ($`\mathbf{f}_b \to \mathbf{0}`$) thì $`\ell_b \to b_0`$ êm ái (độ dốc tại gốc $`s^{(0)} / r_0 = 12.0`$).

---

## 3. Cơ Chế 2 — Phạt Ghép Lệch Cặp Ngay Trong Batch (`Non-Cognate Null-Space Regularization`, `+0` Tham Số)

- **Vấn đề & trực giác:** Hàm `BCE` trên các cặp quan sát không ngăn được mô hình cất giấu thông tin nhận dạng protein vào không gian đặc trưng để đoán theo tần suất nhãn biên. Bằng cách tráo cặp thuốc $`i`$ với protein $`\pi(i)`$ ngay trong cùng batch qua một hoán vị vòng không điểm bất động $`\pi`$ (tận dụng lại các tensor chiếu đã tính sẵn, không chạy lại encoder), ta tạo được các cặp ghép lệch đại diện cho trạng thái không tương tác. Thay vì gán cứng nhãn `0` (dễ phạt oan các cặp dương chưa được thí nghiệm ngoài đời), mô hình chỉ xóa sạch `127` chiều trực giao với trục phân loại và đặt rào chắn một phía ở `-0.05` dọc theo trục phân loại.
- **Công thức toán học:** Lọc các cặp ghép lệch hợp lệ chỉ dựa trên tập dương huấn luyện $`\mathcal{E}_{\text{train}}^+`$ (không đụng tới tập `val`/`test`):

```math
\mathcal{C} = \Big\{i \in \{1, \dots, B\} :\; d_i \neq d_{\pi(i)} \;\wedge\; p_i \neq p_{\pi(i)} \;\wedge\; (d_i, p_{\pi(i)}) \notin \mathcal{E}_{\text{train}}^+\Big\}
```

Chiếu vectơ cầu của cặp ghép lệch $`\mathbf{u}_{\text{cf},i} \in \mathbb{B}^{128}(1)`$ lên trục phân loại đã tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}} = \mathrm{normalize}(\mathrm{stopgrad}(\mathbf{w}))`$:

```math
c_{\text{cf},i} = \langle\mathbf{u}_{\text{cf},i}, \hat{\mathbf{w}}_{\text{det}}\rangle, \qquad \mathbf{u}_{\text{cf},\perp,i} = \mathbf{u}_{\text{cf},i} - c_{\text{cf},i}\,\hat{\mathbf{w}}_{\text{det}}
```

Hàm mục tiêu tổng quát với lịch tăng ấm $`\lambda_{\text{null}}(t) = 0.50 \cdot \min(1, t / 3)`$ trong `3` epoch đầu (`label smoothing = 0.0`):

```math
\mathcal{L} = \mathcal{L}_{\text{BCE}}(\ell, y) + \lambda_{\text{null}}(t)\,\frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \mathrm{ReLU}(c_{\text{cf},i} + 0.05)^2 + \mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big)
```

Lưu ý: Hệ số trên bản lề xác suất gắn $`\mathrm{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2`$ sẽ được kiểm toán độ cân bằng gradient trong bước thẩm định toán học tiếp theo.

---

## 4. Kiểm Kê Tham Số, Giao Thức Công Bằng Và Bộ Đánh Giá Kháng Đường Tắt

### 4.1. Đối chiếu tham số và cấu trúc với `DrugBAN` gốc

| Mô-đun | `DrugBAN` gốc (Bai et al., 2023) | `EquiBAN` (Đề xuất) | Ghi chú cấu trúc |
|---|---:|---:|---|
| Bộ mã hóa thuốc | `109,440` (`MolecularGCN`, `3` BN) | `309,800` (`EquiDrugGNN`, `0` BN) | `74` atom + `6` RWSE, `3` khối 4-bond MPNN + tự chú ý khoảng cách |
| Bộ mã hóa protein | `299,392` (`ProteinCNN`, `3` BN) | `309,696` (`EquiProteinESM`, `0` BN) | `ESM-2 (35M)` đóng băng (`0` buffer) + `3` khối Pre-LN dilated `Conv1d` |
| Tương tác song tuyến tính | `200,197` (`BANLayer`, `1` BN) | `262,160` (`GrandCanonicalBAN`, `0` BN) | `H = 8`, $`d_h = 64`$, tách vai trò `(K, V)`, trạng thái dung môi $`L_b \exp(\beta_h \mu_h)`$ |
| Đầu phân loại | `462,337` (`MLPDecoder`, `3` BN) | `163,970` (`UnitBallClassifier`, `0` BN) | MLP không bias chặn chuẩn Frobenius + cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ ($`r_0 = 0.50`$) |
| **Tổng tham số huấn luyện** | **`1,071,366`** (`~1.07M`) | **`1,045,626`** (`~1.05M`) | **Nhẹ hơn `DrugBAN` gốc `-2.4%` tham số huấn luyện** |
| **Lớp `BatchNorm` / Buffer** | **`10` `BatchNorm` / `30` buffers** | **`0` `BatchNorm` / `0` buffers** | **Loại bỏ hoàn toàn sự phụ thuộc thống kê lô khi dịch chuyển OOD** |

### 4.2. Giao thức huấn luyện và bộ đánh giá kháng đường tắt

- **Giao thức huấn luyện:** Cùng tệp dữ liệu `BioSNAP` và `BindingDB` (`Random` & `Cluster`), `100` epoch, `seed = 42`, tốc độ học đồng nhất **`LR = 5e-5`** cho mọi tham số với `AdamW` `2` nhóm (`DECAY`: `1,038,336` tham số, `WD = 0.01` trên `Random` / `0.05` trên `Cluster`; `NO_DECAY`: `7,290` tham số gồm `dist_bias`, `g_bond`, `bond_bias` và mọi tensor `ndim < 2`, `WD = 0.0`), warmup tuyến tính `3` epoch + cosine, `Grad Clip = 2.0`.
- **Bộ chỉ số đánh giá kháng đường tắt:** Bổ sung `Drug-Shuf AUROC` ($`\downarrow`$), `Pure Interaction Gain` ($`\Delta_{\text{int}} = \mathrm{AUROC}_{\text{obs}} - \max(\mathrm{Drug\text{-}Shuf}, \mathrm{Prot\text{-}Shuf})`$, $`\uparrow`$), `Intra-Protein AUROC` ($`\uparrow`$), `Intra-Drug AUROC` ($`\uparrow`$), `Counter-Marginal Acc` ($`\uparrow`$) và đánh giá ngoại suy tách thực thể `2×2 Semi-Cold` (`Unseen-Prot`, `Unseen-Drug`).
