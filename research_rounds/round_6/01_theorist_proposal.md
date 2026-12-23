# EquiBAN: Mạng Chú Ý Song Tuyến Tính Cân Bằng Đại Chính Tắc Với Neo Phản Thực Bất Đối Xứng Cho Dự Báo Tương Tác Thuốc–Đích

**Định vị nghiên cứu:** Cơ sở lý thuyết và đặc tả kiến trúc trọn vẹn từ nguyên lý gốc cho **`EquiBAN`** (*Grand-Canonical Equilibrium Bilinear Attention Network*), thiết kế để giải quyết triệt để các hạn chế cấu trúc của nền tảng **`DrugBAN`** (Bai et al., *Nature Machine Intelligence* 2023) trong cùng ngân sách tham số (`1,045,626` tham số $`\approx 1.05\text{M}`$, nhỏ hơn `DrugBAN` gốc `1.07M`), với **`0` `BatchNorm`**, **`0` buffer đăng ký**, và tốc độ học cơ sở đồng nhất **`LR = 5e-5`**.

---

## 1. Động Lực & Tóm Tắt Ba Câu

### 1.1. Tóm tắt cốt lõi (Problem $`\to`$ Pillar 1 $`\to`$ Pillar 2)

1. **Vấn đề từ `DrugBAN` gốc:** `DrugBAN` cộng dồn không chuẩn hóa năng lượng song tuyến tính góc phần tư dương trên toàn bộ $`N_b \times L_b`$ cặp nguyên tử–axit amin rồi đưa qua `10` lớp `BatchNorm` và đầu tuyến tính không bị chặn — gây thiên vị quảng tính theo độ dài chuỗi, làm nổ `Test Loss`/`ECE` dưới dịch chuyển phân phối, và dễ học thuộc đường tắt đơn phương thức phía protein (`Drug-Shuf AUROC = 0.773` trên `BindingDB`, sụp đổ về `0.560` trên `Unseen-Protein`).
2. **Trụ cột 1 — Cân bằng Đại chính tắc Bất đối xứng & Đầu phân loại Cầu mở (`GrandCanonicalBAN` + `UnitBallClassifier`):** Mỗi nguyên tử thuốc truy vấn các khóa axit amin không căn giữa theo chuỗi trên mặt cầu đơn vị đối trọng với bể dung môi quảng tính bất biến độ dài $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, trong khi chỉ gộp các giá trị axit amin đã căn giữa theo chiều dài chuỗi ($`\sum_j \check{\mathbf{v}}_j \equiv \mathbf{0}`$) qua đầu phân loại cầu đơn vị mở $`\mathbb{B}^{128}(1)`$ bảo toàn điểm gốc ($`r_0 = 0.50`$) — vừa giữ trọn dấu ấn nhận diện họ/túi gắn protein, vừa triệt tiêu tuyệt đối chú ý nền không đặc hiệu và chặn bất định OOD.
3. **Trụ cột 2 — Neo Không gian Phản thực Bất đối xứng (`Asymmetric Non-Cognate Null Grounding`):** Tái sử dụng trực tiếp đặc trưng trong batch qua một hoán vị không điểm bất động $`\pi`$ (không tốn thêm lượt chạy encoder), mô hình ép về `0` toàn bộ `127` chiều nhiễu đường tắt trực giao $`\lVert\mathbf{u}_{\text{cf},\perp}\rVert_2^2`$ và chỉ chặn điểm dương tính giả ($`c_{\text{cf}} > -0.05`$) cùng độ chiếm túi dư thừa ($`\bar{\gamma}_{\text{cf}} > 0.25`$) theo trục phân loại tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$ — loại bỏ đường tắt đơn phương thức mà không phạt đụng độ lập thể âm hợp lệ hay bóp nghẹt túi gắn thật.

### 1.2. Bốn hạn chế cấu trúc của `DrugBAN` gốc

Phân tích cơ chế trên nền tảng `DrugBAN` gốc chỉ ra `4` điểm gãy gắn liền trực tiếp với thiết kế kiến trúc:

1. **Thiên vị độ dài quảng tính và nhiễu đệm trong `BANLayer`:** Ở cấu hình mặc định (`softmax = False`), `DrugBAN` nhân song tuyến tính các đặc trưng không âm (sau `ReLU`) rồi cộng thẳng trên toàn bộ $`N_b \times L_b`$ cặp nguyên tử–axit amin (bao gồm cả nút ảo và phần đệm chuỗi). Biên độ biểu diễn vì thế tăng theo diện tích $`N_b \times L_b`$ thay vì cô đọng quanh vùng túi gắn cục bộ.
2. **Quá tự tin xác suất và vỡ hiệu chuẩn OOD (`10` lớp `BatchNorm` + MLP không bị chặn):** `DrugBAN` đặt `10` lớp `BatchNorm1d` xuyên suốt GCN (`3`), CNN (`3`), BAN (`1`), và MLP (`3`), kết thúc bằng tầng tuyến tính không giới hạn chuẩn. Khi phân bố cụm thuốc hoặc protein dịch chuyển (`cluster` / `Unseen-Protein`), thống kê lô (`running mean/var`) mất hiệu lực và logit phình cực đoan, khiến `Test Loss` và `ECE` tăng vọt.
3. **Học thuộc đường tắt đơn phương thức phía protein:** Do không có trạng thái không tương tác làm điểm neo (trạng thái dung môi tự do) cũng như không có ràng buộc phản thực khi ghép lệch cặp, mô hình dễ khai thác tỷ lệ nhãn biên của từng protein thay vì học tương tác hóa học chéo thực sự.
4. **Hạn chế về hình học hóa học và ngữ cảnh tiến hóa:** Đồ thị thuốc dùng ma trận kề nhị phân không phân biệt bậc liên kết hóa học hay khoảng cách trắc địa, trong khi chuỗi protein học từ đầu bằng tích chập cục bộ thuần túy nên thiếu thông tin cấu trúc bậc ba/tiến hóa khi gặp họ protein mới.

---

## 2. Kiến Trúc Trọn Vẹn `EquiBAN` Từ Nguyên Lý Gốc

Toàn bộ kiến trúc `EquiBAN` có chính xác **`1,045,626` tham số huấn luyện** ($`\approx 1.05\text{M}`$), **`0` `BatchNorm`**, và **`0` buffer đăng ký**, gồm `4` khối liên kết chặt chẽ: `EquiDrugGNN`, `EquiProteinESM`, `GrandCanonicalBAN`, và `UnitBallClassifier`.

### 2.1. Bộ mã hóa Phân tử thuốc (`EquiDrugGNN`, `309,800` tham số)

Để nắm bắt đồng thời hóa học liên kết cục bộ và hình học vòng/khung toàn cục mà không dùng nút ảo hay `BatchNorm`:

- **Đầu vào đồ thị thuần (`80` chiều/nguyên tử):** Ghép nối `74` đặc trưng hóa lý nguyên tử với `6` đặc trưng mã hóa vị trí bước ngẫu nhiên (*Random-Walk Structural Encoding*, RWSE):

```math
\mathbf{x}_i = \Big[\mathbf{x}_i^{\text{atom}},\; \big((\mathbf{D}^{-1}\mathbf{A})^k\big)_{i,i}\Big]_{k=2}^{7} \in \mathbb{R}^{80}
```

cùng `4` ma trận kề phân loại liên kết $`\mathbf{A}_r \in \{0,1\}^{N_b \times N_b}`$ ($`r \in \{\text{single}, \text{double}, \text{triple}, \text{aromatic}\}`$) và ma trận khoảng cách trắc địa đường đi ngắn nhất BFS $`d_{\text{sp}}(i,j) \in \{0, 1, \dots, 8, \ge 9\}`$.
- **Chiếu đầu vào và `3` khối Pre-LN song song (`EquiBlock`, `99,640` tham số/khối, `Dropout = 0.15`):** Sau tầng chiếu tuyến tính `80 -> 128` và `LayerNorm`, mỗi khối xử lý $`\tilde{\mathbf{H}} = \operatorname{LN}_1(\mathbf{H})`$ qua hai nhánh song song cộng thặng dư:
  1. *Truyền tin 4 loại liên kết chia sẻ cơ sở (Shared-Basis 4-Bond MPNN):* Dùng ma trận kề chuẩn hóa bậc $`\hat{\mathbf{A}}_r = \mathbf{D}_+^{-1/2}\mathbf{A}_r\mathbf{D}_+^{-1/2}`$ với $`\mathbf{D}_+ = \operatorname{diag}(d_i + 1)`$, một ma trận chiếu chung không bias $`\mathbf{W}_{\text{bond}} \in \mathbb{R}^{128 \times 128}`$ và cổng kênh đặc trưng từng loại liên kết $`\mathbf{g}_{\text{bond}} \in \mathbb{R}^{4 \times 128}`$:

```math
\mathbf{M}_i = \sum_{r=1}^{4} \mathbf{g}_{\text{bond},r} \odot \left(\sum_{j=1}^{N_b} (\hat{\mathbf{A}}_r)_{i,j}\,\mathbf{W}_{\text{bond}}\tilde{\mathbf{h}}_j\right).
```

  2. *Tự chú ý đồ thị thiên vị khoảng cách trắc địa (Geodesic Self-Attention):* `4` đầu $`\times`$ `24` chiều (`qkv: 128 -> 288`, `proj: 96 -> 128`, không bias) với điểm chú ý cộng thiên vị khoảng cách đường đi ngắn nhất $`b_{\text{dist}}^{(h)}(d_{\text{sp}}(i,j))`$ (`Embedding(10, 4)`, khởi tạo `0`) và thiên vị loại liên kết $`\sum_{r=1}^{4} (\mathbf{A}_r)_{i,j}\,b_{\text{bond},r}^{(h)}`$ (khởi tạo `0`), có mặt nạ đệm chuẩn xác cho các nút thực $`M_{d,b,j} \in \{0,1\}`$.
  3. *Khối FFN Pre-LN:* $`\mathbf{H} \leftarrow \mathbf{H} + \operatorname{Drop}(\mathbf{M}) + \operatorname{Drop}(\mathbf{O})`$, tiếp nối bởi $`\mathbf{H} \leftarrow \mathbf{H} + \operatorname{FFN}(\operatorname{LN}_2(\mathbf{H}))`$ (`128 -> 128`, `GELU`, `Dropout 0.15`, `128 -> 128`, `Dropout 0.15`).
- **Đầu ra:** `LayerNorm(128)` nhân mặt nạ nguyên tử thực cho $`\mathbf{H}_d \in \mathbb{R}^{B \times N_b \times 128}`$.

### 2.2. Bộ mã hóa Protein (`EquiProteinESM`, `309,696` tham số)

Để giữ vững thông tin tiến hóa và cấu trúc bậc ba khi gặp protein mới mà không làm phình bộ tham số hay rò rỉ vùng đệm:

- **Biểu diễn tiền huấn luyện đóng băng:** Tra cứu trực tiếp từ bảng nhúng đóng băng `ESM-2 (35M)` (`480` chiều/axit amin), lưu ngoài danh sách tham số và buffer của mô hình (`0` buffer đăng ký).
- **Chuẩn hóa & chiếu nén:** $`\mathbf{E}_p = \operatorname{LN}_{\text{in}}(\mathbf{E}_{\text{ESM}}) \odot \mathbf{M}_p`$, áp dụng *inverted token dropout* (`p = 0.10` khi huấn luyện), rồi chiếu qua `Conv1d(480 -> 128, k = 1)` có mặt nạ độ dài thực $`L_b`$.
- **`3` khối tích chập giãn nở Pre-LN có mặt nạ nghiêm ngặt:** Mỗi khối gồm `LayerNorm(128)` $`\to`$ nhân mặt nạ $`\mathbf{M}_p`$ (đặt tuyệt đối mọi vị trí đệm về `0` trước tích chập) $`\to`$ `Conv1d(128 -> 128, k = 5)` với hệ số giãn nở $`d \in \{1, 2, 4\}`$ (trường tiếp nhận hiệu dụng `29` axit amin) $`\to`$ `GELU` $`\to`$ `Dropout(0.15)` $`\to`$ cộng thặng dư và nhân lại mặt nạ $`\mathbf{M}_p`$.
- **Đầu ra:** `LayerNorm(128)` nhân mặt nạ độ dài thực cho $`\mathbf{H}_p \in \mathbb{R}^{B \times L_b \times 128}`$.

### 2.3. Trụ cột 1a — Chú ý Song tuyến tính Đại chính tắc Bất đối xứng (`GrandCanonicalBAN`, `262,160` tham số)

Lấy cảm hứng từ cơ học thống kê tập hợp đại chính tắc (*Grand-Canonical Ensemble*), mỗi nguyên tử thuốc $`i`$ hoặc gắn vào một axit amin $`j`$ trên protein, hoặc ở trạng thái tự do trong **bể dung môi** (*solvent reservoir*).

1. **Chiếu mặt cầu căn giữa kênh** ($`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$): Với `H = 8` đầu chú ý ($`d_h = 64`$, tổng chiều `512`), ta dùng bốn ma trận chiếu không bias $`\mathbf{W}_q, \mathbf{W}_u, \mathbf{W}_k, \mathbf{W}_v \in \mathbb{R}^{512 \times 128}`$. Định nghĩa toán tử căn giữa theo kênh và chuẩn hóa đơn vị $`\mathcal{S}(\mathbf{x}) = \frac{\mathbf{x} - \bar{x}\mathbf{1}}{\lVert\mathbf{x} - \bar{x}\mathbf{1}\rVert_2 + \varepsilon}`$ ($`\varepsilon = 10^{-6}`$), đưa toàn bộ các vectơ $`\hat{\mathbf{q}}_{b,h,i}, \tilde{\mathbf{u}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}, \tilde{\mathbf{v}}_{b,h,j}`$ lên mặt cầu đơn vị $`63`$ chiều hữu hiệu $`\mathbb{S}^{63} \cap \mathbf{1}^\perp`$ (mặt nạ đệm bằng $`\mathbf{0}`$).

2. **Hình học bất đối xứng Key–Value (bảo toàn định vị túi gắn, triệt tiêu đường tắt nền):**
   - **Khóa** $`\hat{\mathbf{k}}_{b,h,j}`$ **không căn giữa theo chiều dài chuỗi:** Giữ trọn dấu ấn toàn cục đặc trưng cho nếp gấp và siêu họ protein, giúp nguyên tử thuốc phân biệt nhanh họ protein tương thích với họ protein xa lạ.
   - **Giá trị** $`\check{\mathbf{v}}_{b,h,j}`$ **căn giữa nghiêm ngặt theo chiều dài chuỗi thực** $`L_b`$ (tính `2` lượt ở `fp32` để sai số tổng $`< 10^{-7}`$):

```math
\check{\mathbf{v}}_{b,h,j} = \left(\tilde{\mathbf{v}}_{b,h,j} - \frac{1}{L_b}\sum_{j'=1}^{L_b} \tilde{\mathbf{v}}_{b,h,j'}\right) M_{p,b,j}, \qquad \sum_{j=1}^{L_b} \check{\mathbf{v}}_{b,h,j} \equiv \mathbf{0}.
```

Do tổng các giá trị trên toàn chuỗi protein bằng đúng $`\mathbf{0}`$, bất kỳ phân bố chú ý dàn đều không đặc hiệu nào ($`P_{b,h}(j \mid i) \propto M_{p,b,j}`$) đều tự động triệt tiêu thành vectơ $`\mathbf{0}`$ tuyệt đối: $`\sum_{j=1}^{L_b} P_{b,h}(j \mid i)\check{\mathbf{v}}_{b,h,j} = \mathbf{0}`$. Mọi tín hiệu sống sót qua bước gộp bắt buộc phải xuất phát từ sự tập trung chọn lọc vào các axit amin dị biệt của túi gắn.

3. **Bể dung môi quảng tính bất biến độ dài:** Năng lượng tương tác cặp trên mặt cầu là $`a_{b,h,i,j} = \beta_h \langle\hat{\mathbf{q}}_{b,h,i}, \hat{\mathbf{k}}_{b,h,j}\rangle`$, cạnh tranh với bể dung môi quảng tính có hàm phân hoạch $`Z_{\text{solv},b,h} = L_b \exp(\beta_h \mu_h)`$, trong đó nghịch đảo nhiệt độ $`\beta_h`$ và thế hóa học $`\mu_h`$ được tham số hóa bị chặn:

```math
\beta_h = 1.0 + 19.0\,\sigma(4\tilde{\beta}_h) \in (1, 20), \qquad \beta_h^{(0)} = \operatorname{linspace}(6.0, 12.0, 8),
```

```math
\mu_h = 0.65\,\sigma(4\tilde{\mu}_h) \in (0, 0.65), \qquad \mu_h^{(0)} = \operatorname{linspace}(0.08, 0.15, 8).
```

Phân bố xác suất gắn $`P_{b,h}(j \mid i)`$ và độ chiếm túi $`\theta_{b,h,i}`$ (tính ổn định số học bằng `logsumexp`) cho bởi:

```math
P_{b,h}(j \mid i) = \frac{M_{p,b,j}\exp(a_{b,h,i,j})}{L_b\exp(\beta_h \mu_h) + \sum_{j'=1}^{L_b} M_{p,b,j'}\exp(a_{b,h,i,j'})}, \qquad \theta_{b,h,i} = \sum_{j=1}^{L_b} P_{b,h}(j \mid i) \in (0, 1),
```

với độ chiếm túi trung bình theo đầu $`\gamma_{b,h} = \frac{1}{N_b}\sum_{i=1}^{N_b} M_{d,b,i}\theta_{b,h,i}`$ và trung bình toàn mô hình $`\bar{\gamma}_b = \frac{1}{H}\sum_{h=1}^{H} \gamma_{b,h}`$.

   **Chứng minh ngắn — Bất biến độ dài tuyệt đối tại Epoch 0:** Tại điểm khởi tạo, các vectơ độc lập $`\hat{\mathbf{q}}, \hat{\mathbf{k}} \in \mathbb{S}^{63} \cap \mathbf{1}^\perp`$ có tích vô hướng $`s = \langle\hat{\mathbf{q}}, \hat{\mathbf{k}}\rangle`$ với $`\mathbb{E}[s] = 0`$ và $`\operatorname{Var}(s) = 1/63`$, nên hàm sinh mô-men xấp xỉ $`\mathbb{E}[\exp(\beta_h s)] \approx \exp(\beta_h^2 / 126)`$. Do đó tổng trạng thái gắn trên $`L_b`$ axit amin là $`\sum_{j=1}^{L_b} \exp(\beta_h s_{ij}) \approx L_b \exp(\beta_h^2 / 126)`$, khiến thừa số $`L_b`$ giữa tử số và bể dung môi triệt tiêu chính xác:

```math
\gamma_h^{(0)} \approx \frac{L_b\exp(\beta_h^2 / 126)}{L_b\exp(\beta_h \mu_h^{(0)}) + L_b\exp(\beta_h^2 / 126)} = \sigma\!\left(\frac{\beta_h^2}{126} - \beta_h \mu_h^{(0)}\right) \in [0.3414,\; 0.4516], \qquad \bar{\gamma}^{(0)} = 0.4003.
```

Độ chiếm túi khởi điểm hoàn toàn bất biến với mọi chiều dài protein $`L_b \in [32, 1022]`$, loại bỏ tận gốc thiên vị độ dài ngay từ bước huấn luyện đầu tiên.

4. **Tích hợp bậc nhất chuẩn hóa theo độ chiếm:**

```math
\mathbf{f}_{b,h} = \frac{\sum_{i=1}^{N_b} M_{d,b,i}\,\sqrt{64}\,\tilde{\mathbf{u}}_{b,h,i} \odot \left(P_{b,h}\check{\mathbf{v}}_{b,h}\right)_i}{4.0 + \sum_{i=1}^{N_b} M_{d,b,i}\,\theta_{b,h,i}}, \qquad \mathbf{f}_b = \operatorname{Drop}_{0.15}\!\Big(\operatorname{concat}_{h=1}^{8}(\mathbf{f}_{b,h})\Big) \in \mathbb{R}^{512}.
```

Thừa số $`\sqrt{64} = 8.0`$ bù đúng cho phép nhân Hadamard hai vectơ đơn vị trong $`\mathbb{R}^{64}`$ (bảo toàn biên độ bậc `1`), còn mẫu số $`4.0 + \sum_i \theta_{b,h,i}`$ vừa chuẩn hóa bất biến theo kích thước phân tử $`N_b`$ khi gắn mạnh, vừa bảo toàn giới hạn $`\mathbf{f}_{b,h} \to \mathbf{0}`$ khi thuốc ở trong bể dung môi ($`\theta_{b,h,i} \to 0`$) — hoàn toàn không cần `BatchNorm` hay `LayerNorm` sau bước tổng hợp.

### 2.4. Trụ cột 1b — Đầu phân loại Cầu đơn vị Mở (`UnitBallClassifier`, `163,970` tham số)

Để đảm bảo vừa có biên phân tách sắc nét trên tập khớp thật, vừa tự động giảm độ tự tin khi gặp cặp lạ OOD:

- **MLP không bias chặn chuẩn Frobenius (bảo toàn điểm gốc):** Hai tầng tuyến tính không bias `fc1: 512 -> 256` ($`c_1 = 1.5\sqrt{512} \approx 33.94`$, khởi tạo `kaiming_normal_` cho `relu`) và `fc2: 256 -> 128` ($`c_2 = 1.5\sqrt{128} \approx 16.97`$, khởi tạo `kaiming_normal_` cho `linear`), áp dụng chặn chuẩn Frobenius tức thời (không buffer):

```math
\mathbf{W}_{k,\text{eff}} = \mathbf{W}_k \cdot \min\!\left(1,\; \frac{c_k}{\lVert\mathbf{W}_k\rVert_F}\right), \qquad \mathbf{z}_b = \mathbf{W}_{2,\text{eff}}\,\operatorname{Drop}_{0.20}\!\big(\operatorname{SiLU}(\mathbf{W}_{1,\text{eff}}\mathbf{f}_b)\big) \in \mathbb{R}^{128}.
```

Do không có bias và $`\operatorname{SiLU}(0) = 0`$, ánh xạ thỏa mãn chính xác $`\mathbf{f}_b = \mathbf{0} \implies \mathbf{z}_b = \mathbf{0}`$.

- **Ánh xạ vào cầu đơn vị mở** $`\mathbb{B}^{128}(1)`$ **và logit bị chặn:** Với bán kính chuyển tiếp $`r_0 = 0.50`$:

```math
\mathbf{u}_b = \frac{\mathbf{z}_b}{\sqrt{r_0^2 + \lVert\mathbf{z}_b\rVert_2^2}} \in \mathbb{B}^{128}(1), \qquad \ell_b = b_0 + s\,\langle\hat{\mathbf{w}}, \mathbf{u}_b\rangle,
```

trong đó $`\hat{\mathbf{w}} = \mathbf{w} / (\lVert\mathbf{w}\rVert_2 + 10^{-6})`$, biên độ logit $`s = 8.0\,\sigma(2\tilde{s}) \in (0, 8.0)`$ ($`s^{(0)} = 6.0`$), và độ lệch nền $`b_0 = b_{\text{prior}} + 0.85\tanh(\tilde{b}_0)`$ neo quanh tiên nghiệm huấn luyện $`b_{\text{prior}} = \operatorname{logit}(\bar{y}_{\text{train}})`$ (lưu dạng `float`, `0` buffer).

- **Hai tính chất bảo chứng hiệu chuẩn & OOD:**
  1. *Chặn tuyệt đối độ tự tin:* Mọi cặp đầu vào đều thỏa $`\lvert\ell_b - b_0\rvert < s < 8.0`$, ngăn hoàn toàn hiện tượng nổ logit làm hỏng `NLL`/`ECE`.
  2. *Tự hồi quy về tiên nghiệm khi thiếu tương tác đặc hiệu:* Khi cặp thuốc–đích bị đẩy ra bể dung môi ($`\theta \to 0`$) hoặc chú ý khuếch tán nền ($`\sum_j P_{ij}\check{\mathbf{v}}_j \to \mathbf{0}`$), ta có $`\mathbf{f}_b \to \mathbf{0} \implies \mathbf{z}_b \to \mathbf{0} \implies \mathbf{u}_b \to \mathbf{0} \implies \ell_b \to b_0`$. Với $`r_0 = 0.50`$, tỉ số Bước 0 $`\lVert\mathbf{z}^{(0)}\rVert_2 / r_0 \approx 0.40`$ nằm trong miền tuyến tính êm quanh gốc (độ dốc tại gốc $`s^{(0)} / r_0 = 12.0`$), không khuếch đại nhiễu nhỏ trên mẫu OOD nhưng vẫn cho phép cặp tương tác thật đạt chuẩn cầu $`\lVert\mathbf{u}\rVert_2 \approx 0.981`$.

---

## 3. Trụ Cột 2 — Hàm Mục Tiêu Neo Phản Thực Bất Đối Xứng (`Asymmetric Non-Cognate Null Grounding`)

Một mình hàm `BCE` trên các cặp quan sát không đủ để buộc mô hình từ bỏ đường tắt đơn phương thức (nhất là khi nhiều protein có tỷ lệ nhãn dương/âm rất lệch). `EquiBAN` bổ sung một cơ chế phản thực nội batch hoàn toàn miễn phí về chi phí encoder:

- **Tạo cặp không tương tác không va chạm nội batch:** Trên mỗi lô kích thước $`B`$, sinh một hoán vị ngẫu nhiên đơn chu trình không điểm bất động $`\pi`$ trên $`\{1, \dots, B\}`$ và tái sử dụng ngay các tensor đã chiếu $`(\hat{\mathbf{q}}, \tilde{\mathbf{u}})`$ của thuốc $`i`$ ghép với $`(\hat{\mathbf{k}}_{\pi(i)}, \check{\mathbf{v}}_{\pi(i)})`$ của protein $`\pi(i)`$ qua `GrandCanonicalBAN` (không cần chạy lại `EquiDrugGNN` hay `EquiProteinESM`). Tập chỉ số phản thực hợp lệ được lọc va chạm chặt theo tập dương huấn luyện $`\mathcal{E}_{\text{train}}^+`$ (tuyệt đối không dùng thông tin tập `val`/`test`):

```math
\mathcal{C} = \Big\{i \in \{1, \dots, B\} :\; d_i \neq d_{\pi(i)} \;\wedge\; p_i \neq p_{\pi(i)} \;\wedge\; (d_i, p_{\pi(i)}) \notin \mathcal{E}_{\text{train}}^+\Big\}.
```

- **Phân rã trực giao tách đạo hàm và hàm mục tiêu tổng:** Gọi $`\mathbf{u}_{\text{cf},i} \in \mathbb{B}^{128}(1)`$ và $`\bar{\gamma}_{\text{cf},i}`$ lần lượt là vectơ cầu mở và độ chiếm túi trung bình của cặp phản thực $`(d_i, p_{\pi(i)})`$. Dùng trục phân loại đã tách khỏi đồ thị đạo hàm $`\hat{\mathbf{w}}_{\text{det}} = \operatorname{normalize}(\operatorname{stopgrad}(\mathbf{w}))`$, phân rã:

```math
c_{\text{cf},i} = \langle\mathbf{u}_{\text{cf},i}, \hat{\mathbf{w}}_{\text{det}}\rangle, \qquad \mathbf{u}_{\text{cf},\perp,i} = \mathbf{u}_{\text{cf},i} - c_{\text{cf},i}\,\hat{\mathbf{w}}_{\text{det}}.
```

Hàm mất mát huấn luyện kết hợp `BCE` chuẩn (`LABEL_SMOOTH = 0.0`) và neo phản thực bất đối xứng:

```math
\mathcal{L} = \mathcal{L}_{\text{BCE}}(\ell, y) + \lambda_{\text{null}}(t)\,\frac{1}{\lvert\mathcal{C}\rvert}\sum_{i \in \mathcal{C}}\Big(\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2 + \operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2 + \operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2\Big),
```

với $`\lambda_{\text{null}}(t) = 0.50 \cdot \min\!\left(1,\; \frac{t}{3}\right)`$ (tăng ấm tuyến tính trong `3` epoch đầu).

- **Ba tác dụng hình học–vật lý trực giác:**
  1. **Triệt tiêu `127` chiều nhiễu shortcut trực giao** ($`\lVert\mathbf{u}_{\text{cf},\perp,i}\rVert_2^2`$): Mọi tín hiệu đơn phương thức (nhận dạng riêng thuốc hoặc riêng protein) khi ghép ngẫu nhiên bị kéo về `0` trên toàn bộ không gian con trực giao $`\hat{\mathbf{w}}^\perp`$, trong khi `stopgrad` bảo đảm hàm phạt phản thực không bao giờ xoay lệch trục phân loại $`\mathbf{w}`$.
  2. **Chặn dương tính giả bất đối xứng** ($`\operatorname{ReLU}(c_{\text{cf},i} + 0.05)^2`$): Chỉ xử phạt cặp ngẫu nhiên khi hình chiếu dọc trục vượt quá $`-0.05`$ về phía dương tính giả, nhưng **không** phạt ngược các đụng độ lập thể âm hợp lệ ($`c_{\text{cf},i} \le -0.05`$), nhờ đó bảo toàn hình học tách lớp của các mẫu âm thực sự.
  3. **Đẩy cặp không tương tác về bể dung môi** ($`\operatorname{ReLU}(\bar{\gamma}_{\text{cf},i} - 0.25)^2`$): Ràng buộc một phía giữ độ chiếm túi của cặp ghép ngẫu nhiên ở mức $`\bar{\gamma}_{\text{cf}} \le 0.25`$, buộc bộ chú ý đại chính tắc chỉ mở túi gắn khi có tương thích hóa học thực thụ thay vì duy trì độ chiếm đồng loạt trên mọi cặp.

---

## 4. Kiểm Kê Tham Số, Siêu Tham Số & Giao Thức Công Bằng So Với `DrugBAN` Gốc

### 4.1. Bảng kiểm kê tham số & cấu trúc (`EquiBAN` vs `DrugBAN` gốc)

| Mô-đun | `DrugBAN` gốc (Bai et al., 2023) | `EquiBAN` (đề xuất) | Ghi chú cấu trúc |
|---|---:|---:|---|
| Bộ mã hóa thuốc | `109,440` (`MolecularGCN`, `3` BN) | `309,800` (`EquiDrugGNN`, `0` BN) | `74` atom + `6` RWSE, `3` khối 4-bond MPNN + geodesic attention |
| Bộ mã hóa protein | `299,392` (`ProteinCNN`, `3` BN) | `309,696` (`EquiProteinESM`, `0` BN) | `ESM-2 (35M)` đóng băng (`0` buffer) + `3` Pre-LN dilated Conv1d |
| Tương tác song tuyến | `200,197` (`BANLayer`, `1` BN) | `262,160` (`GrandCanonicalBAN`, `0` BN) | `H=8`, $`d_h=64`$, bất đối xứng `(K, V)`, bể dung môi $`L_b e^{\beta_h \mu_h}`$ |
| Đầu phân loại | `462,337` (`MLPDecoder`, `3` BN) | `163,970` (`UnitBallClassifier`, `0` BN) | MLP không bias chặn chuẩn Frobenius + cầu mở $`\mathbb{B}^{128}(1)`$ ($`r_0=0.50`$) |
| **Tổng tham số huấn luyện** | **`1,071,366`** ($`\approx 1.07\text{M}`$) | **`1,045,626`** ($`\approx 1.05\text{M}`$) | **`EquiBAN` nhẹ hơn `DrugBAN` gốc `-2.4%` tham số** |
| **Số lớp `BatchNorm` / Buffer** | **`10` `BatchNorm` / `30` buffers** | **`0` `BatchNorm` / `0` buffers** | **Loại bỏ hoàn toàn phụ thuộc thống kê lô khi dịch chuyển OOD** |

### 4.2. Siêu tham số & giao thức so sánh công bằng `100%` với `DrugBAN`

| Hạng mục | `DrugBAN` gốc | `EquiBAN` | Tính công bằng |
|---|---|---|---|
| Tập dữ liệu & phân chia | `BioSNAP`, `BindingDB` (`random` & `cluster`) | Giống hệt `100%` | Cùng tệp dữ liệu, không dùng nhãn ngoài |
| Hạt giống & số epoch | `SEED = 42`, `100` epoch, `Batch = 64` | `SEED = 42`, `100` epoch, `Batch = 64` | Giống hệt `100%` |
| Tốc độ học cơ sở | `LR = 5e-5` | **`LR = 5e-5` đồng nhất mọi tham số** | Không dùng nhóm `LR` ngoại lệ |
| Tối ưu hóa & nhóm tham số | `Adam` | `AdamW` chính xác **`2` nhóm**: `DECAY` (`1,038,336` tham số, `WD = 0.01` trên `random` / `0.05` trên `cluster`) và `NO_DECAY` (`7,290` tham số gồm `dist_bias`, `g_bond`, `bond_bias` + mọi tham số `ndim < 2`, `WD = 0.0`) | Phân tách decay chuẩn Transformer |
| Lịch học & ổn định hóa | Cố định | `Warmup` tuyến tính `3` epoch + `Cosine`, `Grad Clip = 2.0`, `EMA = 0.999` | Tiêu chuẩn hóa Pre-LN |
| Hàm mất mát | `BCE` (`LABEL_SMOOTH = 0.0`) | `BCE` (`LABEL_SMOOTH = 0.0`) + $`\lambda_{\text{null}} = 0.50`$ (warmup `3` epoch) | Không rò rỉ dữ liệu `val`/`test` |

### 4.3. Bộ đánh giá Không-Shortcut bổ trợ (*Shortcut-Free Evaluation Suite*)

Bên cạnh bộ chỉ số chuẩn của `DrugBAN` (`AUROC`, `AUPRC`, `Accuracy`, `F1`, `Sensitivity`, `Specificity`, `Test Loss`, `ECE`, `Brier`), mọi thực nghiệm đối chiếu `EquiBAN` với `DrugBAN` được kiểm định thêm bằng `4` phép đo chẩn đoán tương tác thực:

| Chỉ số chẩn đoán | Định nghĩa ngắn | Ý nghĩa kiểm chứng cơ chế |
|---|---|---|
| **`Intra-Prot AUROC`** | Trung bình `AUROC` xếp hạng thuốc nội bộ trên từng protein có cả nhãn `0` và `1` | Loại bỏ `100%` thiên vị biên theo protein; đo trực tiếp khả năng nhận diện phối tử gắn thật |
| **`Drug-Shuf AUROC`** | `AUROC` khi hoán vị ngẫu nhiên phân tử thuốc giữa các cặp trong tập kiểm tra (`3` hạt giống) | Đo mức độ rò rỉ đường tắt đơn phương thức phía protein (mô hình sạch tiến sát `0.50`) |
| **`PureIntGain`** ($`\Delta_{\text{int}}`$) | $`\text{AUROC}_{\text{obs}} - \max(\text{Drug-Shuf},\; \text{Prot-Shuf})`$ | Cô lập đúng phần hiệu năng dự báo sinh ra từ tương tác song tuyến tính chéo |
| **Ma trận `2×2 Semi-Cold`** | Tách kết quả trên `4` vùng: `Both-Seen`, `Unseen-Drug`, `Unseen-Protein`, `Both-Unseen` | Kiểm chứng trực tiếp sự chống chịu khi gặp phân tử thuốc hoặc họ protein hoàn toàn mới |
