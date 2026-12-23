# Phản Biện Độc Lập #2 — Hậu Kiểm Thực Nghiệm & Lý Thuyết Vòng 1 (`EquiBAN A3`)

**Tài liệu đối chiếu:** [05_experiments_and_analysis.md](05_experiments_and_analysis.md), [03_theorist_distilled_spec.md](03_theorist_distilled_spec.md), [00b_feedback_semicold_proof.md](00b_feedback_semicold_proof.md) và mã nguồn cài đặt `equiban.py`.

## Kết Luận: **TỪ CHỐI — REJECT VÒNG 1 (Bắt Buộc Thiết Kế Lại Có Hướng Dẫn Cho Vòng 2)**

`EquiBAN A3` chỉ thắng **1/4 benchmark chuẩn** (`BioSNAP cluster`: `AUROC 0.8127`, `AUPRC 0.8226`, `Acc 0.7552`, `Test Loss 0.6897`), đồng thời thất bại ở cả ba tiêu chí cốt lõi còn lại của một kiến trúc đột phá chuẩn Q1:

1. **Tụt hạng rõ rệt trên `BindingDB random`**: `AUROC` giảm từ `0.9631` xuống **`0.9580`** (`-0.0051`), `AUPRC` giảm `0.9519 -> 0.9455` (`-0.0064`, rơi tiếp còn `0.9358` ở ep 100), `Acc` giảm `0.9093 -> 0.9009`, và `Counter-Marg Acc` tụt từ `66.82%` xuống **`61.11%`** (dù `Test Loss 0.2702` và $`\text{ECE}_{15} = 0.0394`$ giảm tốt).
2. **Sụp đổ nghiêm trọng trên `BindingDB cluster`**: Chỉ chạm đỉnh yếu `0.6002` (`AUPRC 0.5355`, `Loss 0.7446`) tại **epoch 4**, rồi giảm hẳn về vùng ngẫu nhiên **`0.5080`** (`AUPRC 0.4616`, **`Val Loss 1.3757`** ở ep 47 — dừng sớm), thua nặng ngay cả nền shortcut tương đồng ESM của `HaTinh v2.0` (`0.6664` @ ep 10 → `0.6033`, vốn đã có `Drug-Shuf = 0.6294` và `Intra-Prot = 0.5384`).
3. **Tụt năng lực tương tác nội-protein & hiệu chuẩn vẫn trôi mạnh**:
   - Trên cả 3 tập đo được, $`\text{AUROC}_{\text{intra-P}}`$ của `EquiBAN A3` đều **kém `HaTinh v2.0`**: `0.8390` vs `0.8511` (`BioSNAP random`, kèm `Counter-Marg Acc 60.73%` vs `63.86%`), `0.8701` vs `0.8853` (`BindingDB random`), và `0.6978` vs `0.7276` (`BioSNAP cluster`).
   - Ngưỡng quyết định tối ưu `thred_optim` bị lệch cực đoan sang hai đầu (**`0.7497`** trên `BioSNAP random`, **`0.1567`** trên `BioSNAP cluster`), và ngay trên benchmark thắng duy nhất là `BioSNAP cluster`, hiệu chuẩn vẫn trôi mạnh về cuối huấn luyện: từ `Test Loss 0.6897` / `ECE 0.1602` (ep 24) phình lên **`Test Loss 0.9094`** / **`ECE 0.2325`** tại ep 100 (`AUROC` tụt `0.8127 -> 0.7915`).

---

## 1. Năm Nguyên Nhân Cơ Chế & Toán Học Sâu

### Nguyên nhân 1 — Lỗi Triệt Tiêu Độ Lớn Hai Lần (*Double Scale-Invariance*) Đóng Băng $`\mu_{\text{solv}}, \tau`$ & Khuếch Đại Nhiễu Nền

Thực nghiệm ở [05_experiments_and_analysis.md](05_experiments_and_analysis.md) cho rằng $`\mu_{\text{solv}}`$ đứng yên (`0.500 -> 0.503`) chủ yếu do `LR = 5e-5`. Kiểm tra giải tích trên `equiban.py` cho thấy nguyên nhân thật nằm sâu hơn ở **cấu trúc hai lần chuẩn hóa triệt tiêu liên tiếp độ lớn** $`\gamma`$:

- **Triệt tiêu lần 1 (trong `GrandCanonicalBAN`)**: Với $`\mathbf{r}_{b,h} = \sum_i M_{d,b,i}(\tilde{\mathbf{u}}_{b,h,i} \odot \bar{\mathbf{v}}_{b,h,i})`$, phép chiếu `self.ln(r)` (`nn.LayerNorm(64, elementwise_affine=False)`) không chỉ **chia mất thừa số độ chiếm dụng** $`\gamma`$ **nằm sẵn trong** $`\bar{\mathbf{v}} = P\tilde{\mathbf{v}}`$, mà còn **phóng đại nhiễu nền phân tán** tích lũy từ `~225` residue không liên quan lên gấp **`15–38x`** về đúng chuẩn cầu cố định $`\lVert\text{LN}(\mathbf{r}_{b,h})\rVert_2 = \sqrt{64} = 8`$.
- **Triệt tiêu lần 2 (trong `HypersphericalClassifier`)**: Dù đặc tả Vòng 1 nhân bù $`\mathbf{f}_{b,h} = \gamma_{b,h}\cdot \text{LN}(\mathbf{r}_{b,h})`$ và thiết kế Nâng Cực Dung Môi $`\text{LN}_1(\mathbf{W}_1 \mathbf{f} + \mathbf{b}_1)`$, thực tế đo chuẩn cho thấy $`\lVert\mathbf{W}_1 \mathbf{f}\rVert_2 \approx 6.4 \gg \lVert\mathbf{b}_1\rVert_2 \approx 0.58`$. Khi thành phần tuyến tính áp đảo bias hơn 11×:

```math
\text{LN}_1(\mathbf{W}_1 \mathbf{f} + \mathbf{b}_1) = \text{LN}_1\!\big(\bar{\gamma}\,\mathbf{W}_1 \tilde{\mathbf{f}} + \mathbf{b}_1\big) \approx \text{LN}_1(\mathbf{W}_1 \tilde{\mathbf{f}}) + \mathcal{O}\!\left(\frac{\lVert\mathbf{b}_1\rVert_2}{\bar{\gamma}\lVert\mathbf{W}_1 \tilde{\mathbf{f}}\rVert_2}\right),
```

`LN1` tiếp tục **xóa sạch độ lớn trung bình** $`\bar{\gamma}`$ **lần thứ hai**, vô hiệu hóa Nâng Cực Dung Môi.
- **Hệ quả trực tiếp**: Đạo hàm $`\partial \mathcal{L} / \partial \mu_{\text{solv}}`$ bị triệt tiêu mạnh, đẩy $`\mu_{\text{solv}}`$ vào **vùng chết gradient** (chỉ dịch chuyển `0.500 -> 0.503` sau trọn `53,800` bước cập nhật), kéo theo $`\tau`$ nhích rất chậm (`8.00 -> 8.59..8.84`). Attention vì thế không bao giờ co về túi gắn đặc hiệu mà trải phẳng trên trung vị **`L_eff ≈ 200–238` residue (`41–49%` toàn chuỗi protein)** — biến `GrandCanonicalBAN` thành một bộ *global average pooling* trên ESM-2, trực tiếp nuôi dưỡng shortcut nhận diện họ protein.

### Nguyên nhân 2 — Bẫy Ghi Nhớ Khung Thuốc Của `EquiDrugGNN` (`508K` Tham Số, `0` Dropout) Trên `BindingDB cluster`

- Tập `source_train` của `BindingDB cluster` có mức phân cực nhãn biên khắc nghiệt: **`66.9%` protein thuần `0/1`** và **`65.3%` thuốc thuần `0/1`** (trên `4,885` khung thuốc huấn luyện).
- `EquiDrugGNN` ngốn **`507,872` tham số** (`48.5%` tổng ngân sách toàn mô hình) nhưng đặt **`0` dropout** trên toàn bộ nhánh attention liên kết, truyền tin MPNN và đường tắt residual (chỉ có dropout `0.10` bên trong FFN).
- Dưới BCE i.i.d., khối GNN quá dung lượng này chỉ cần **4 epoch** để thuộc lòng danh tính `4,885` khung thuốc nguồn và phát ra tín hiệu đường tắt biên ±3 theo khung thuốc. Khi sang cụm thuốc–protein chưa từng thấy ở tập kiểm thử, tín hiệu ghi nhớ này phóng nhiễu ngẫu nhiên ±3 đè bẹp hoàn toàn ngay cả tín hiệu tương đồng ESM (`0.629`) của `HaTinh v2.0`, kéo `AUROC` giảm hẳn về **`0.5080`** và `Val Loss` nổ lên **`1.3757`**.

### Nguyên nhân 3 — Nén Đuôi Trên Bởi `LABEL_SMOOTH = 0.05` & Thu Hẹp `3x` Chiều Hadamard Trên `BindingDB random`

- **Cắt trần đuôi trên (`top-tail compression`)**: Làm mượt nhãn đồng đều $`\varepsilon = 0.05`$ đẩy mọi cặp dương về cùng mục tiêu log-odds hữu hạn:

```math
\ell^* = \ln\frac{2 - \varepsilon}{\varepsilon} \approx +3.66 \quad (\text{and } -3.66 \text{ for negatives}).
```

Cả các cặp *shortcut dễ đoán* lẫn các cặp *gắn kết ái lực dưới-nanomolar* đều bị ép tụ vào cùng một chỏm siêu cầu $`\ell \approx \pm 3.66`$, triệt tiêu độ phân giải xếp hạng ở đuôi xác suất cao — giải thích chính xác vì sao **`AUPRC` suy giảm `-0.0082` sau epoch 31** (rơi về `0.9358` ở ep 100) dù `Test Loss` vẫn thấp (`0.2702`).
- **Nghẽn cổ chai độ rộng tương tác**: Chiều Hadamard trong `GrandCanonicalBAN` chỉ là **`256`** ($`H d_h = 4 \times 64`$), hẹp gấp **`3x`** so với **`768`** ($`k \cdot h_{\text{dim}} = 3 \times 256`$) của `BANMasked`. Kết hợp với việc `EquiDrugGNN` không dropout overfit sớm (đỉnh ở ep 36), `EquiBAN A3` hụt trần biểu diễn trên tập giàu dữ liệu `BindingDB random` (`0.9631 -> 0.9580`).

### Nguyên nhân 4 — Mệnh Đề 2(b) (`s_max = 10`, Tức `10 nats`) Vô Nghĩa Trên OOD

- Mệnh đề 2(b) trong [03_theorist_distilled_spec.md](03_theorist_distilled_spec.md) chỉ đảm bảo chặn trên từng mẫu $`\ln(1 + e^{s_{\max} + \lvert b_0\rvert}) \approx \mathbf{10.0\text{ nats}}`$ — quá lỏng để có ý nghĩa thực tế.
- Khi shortcut sụp đổ trên OOD (`AUROC ≈ 0.50`) nhưng mô hình vẫn tự tin phát ra $`\lvert\ell\rvert \approx 2.6`$, kỳ vọng BCE trên một phép đoán ngẫu nhiên lập tức đạt:

```math
\mathbb{E}[\text{BCE}] \approx \frac{1}{2}\ln(1 + e^{-2.6}) + \frac{1}{2}\ln(1 + e^{+2.6}) \approx \mathbf{1.37\text{ nats}},
```

khớp gần như tuyệt đối với `Val Loss = 1.3757` đo được trên `BindingDB cluster`. Hiệu chuẩn OOD đích thực không thể dựa vào trần $`s_{\max} = 10`$, mà phải buộc mô hình **co logit về prior không gắn** ($`\ell \to b_0`$) mỗi khi không tìm thấy túi gắn khớp vật lý.

### Nguyên nhân 5 — Nghịch Lý `BindingDB random` (Chìa Khóa Thiết Kế Sống Còn Cho Vòng 2)

Đây là bẫy toán học dễ làm hỏng mọi đề xuất chống shortcut ngây thơ ở Vòng 2:

- Trên `BindingDB random`, có tới **`29.7%` số dòng kiểm thử** thuộc về các **protein thuần `0/1`** (toàn bộ cặp quan sát đều mang nhãn `1` hoặc đều mang nhãn `0`).
- Vì thế, nếu Theorist Vòng 2 dùng giải pháp ngây thơ như **trừ trung bình theo protein (*per-protein centering*)** hoặc **gỡ bỏ thành phần biên/prior của protein tại lúc kiểm thử**, mọi thông tin xếp hạng liên-protein (*between-protein ranking*) trên nhóm `29.7%` này sẽ bị xóa sạch, kéo tụt **`BindingDB random Overall AUROC` từ `0.9631` xuống còn `~0.88`**!
- **Lời giải vật lý cho nghịch lý**: Một mô hình tương tác vật lý đích thực **không cần** cộng đường tắt đơn phương thức $`g_P(p)`$ để đạt `Overall AUROC > 0.964`! Nếu mô hình học đúng độ khớp túi gắn–phối tử, nó sẽ:
  1. Chấm điểm **cao (`~ +4`)** cho các **cặp khớp thật (*cognate pairs*)** — vốn chiếm đa số ở các protein thuần `1` — nên **tự nhiên bảo toàn và vượt trần xếp hạng liên-protein `> 0.964+`** trên `BindingDB random`;
  2. Chấm điểm **thấp (`< 0`)** cho mọi **phối tử không khớp (*non-cognate / mismatched ligands*)**, kể cả khi ghép với protein thuần `1`! Khi đó, lúc tráo ngẫu nhiên thuốc (`Drug-Shuffled`), mọi cặp khớp bị phá vỡ nên `Drug-Shuffled AUROC` giảm hẳn về **`~0.50`** (đẩy $`\Delta_{\text{int}}`$ lên cực đại), `BindingDB cluster` vượt **`> 0.70`**, và ô `Seen-D / Unseen-P` bứt xa mốc **`0.67`**;
  3. Xử lý đối xứng **cả hai cực thực thể thuần `1` lẫn thuần `0`** (không để thực thể thuần `0` hay thuần `1` tạo đường tắt một chiều).

---

## 2. Bảy Yêu Cầu Bắt Buộc (`D1–D7`) & Nguyên Tắc Chống Thiết Kế Chắp Vá Cho Theorist Vòng 2

### Ràng Buộc Chống Thiết Kế Chắp Vá (Vi Phạm Bất Kỳ Điều Nào ⇒ REJECT Ngay Lập Tức)

- **KHÔNG** dùng bộ phân biệt đối kháng GRL / *domain discriminator* (bất ổn định, chắp vá).
- **KHÔNG** tạo tổ hợp 4–5 hàm mất mát với nhiều hệ số $`\lambda_k`$ tinh chỉnh thủ công.
- **KHÔNG** dùng tra cứu ID thực thể xuyên dẫn (*transductive entity ID lookup*) hay dò siêu tham số trên `target_test`.
- **Giữ nguyên điều kiện so sánh công bằng**: tổng tham số huấn luyện **≤ 1.08M**, **`0` tầng `BatchNorm`**, `SOLVER.LR = 5e-5`, `SEED = 42`, đúng `74-D` nguyên tử chuẩn và đúng `1` tầng `ESM-2 35M` (`max_len = 1022`).

### Danh Mục 7 Yêu Cầu Bắt Buộc (`D1–D7`)

- **`D1` — Xóa triệt để Lỗi Triệt Tiêu Độ Lớn Hai Lần & giải phóng túi gắn thưa**: Loại bỏ khuếch đại nhiễu `15–38x` của `self.ln(r)` và bước xóa $`\bar{\gamma}`$ lần hai ở `LN1`; thiết kế lại tham số hóa / luồng gradient cho $`\mu_{\text{solv}}, \tau`$ để trung vị $`L_{\text{eff}} \ll 20\%`$ **chiều dài protein** và độ chiếm dụng tách biệt mạnh ($`\gamma_{\text{pos}} \gg \gamma_{\text{neg}}`$).
- **`D2` — Chặn đường tắt cộng tính** $`g_P(p) + g_D(d)`$ **ngay trong readout bilinear**: Đảm bảo kiến trúc tương tác không thể đẩy tín hiệu đơn phương thức $`g_P(p)`$ hoặc $`g_D(d)`$ đi thẳng sang logit khi thiếu bằng chứng tương tác cặp đặc hiệu.
- **`D3` — ĐÚNG MỘT mục tiêu chống shortcut gọn sạch có chứng minh toán học**: Giải đồng thời hai bài toán — (i) chặn sụp đổ trên `cluster` có **cả thực thể thuần `1` lẫn thuần `0`**, và (ii) hóa giải **Nghịch lý `BindingDB random`** (phải kèm chứng minh chặt chẽ vì sao không kéo tụt `Overall AUROC` xuống `~0.88`, đồng thời hạ `Drug-Shuffled` về `~0.50`).
- **`D4` — Giải nén đuôi trên `BindingDB random` & khôi phục sức biểu đạt bilinear**: Bỏ cơ chế ép trần ngây thơ `LABEL_SMOOTH = 0.05` gây bẹt đuôi `AUPRC`; khôi phục độ rộng/đa-khe (*multi-slot*) của tương tác bilinear kèm dropout hợp lý trong trần ≤ 1.08M tham số.
- **`D5` — Tái cân bằng & chính quy hóa `EquiDrugGNN`**: Cắt giảm phần phình `508K` tham số và bổ sung dropout trên attention liên kết, truyền tin (message) và đường residual để chặn triệt để việc ghi nhớ `4,885` khung thuốc chỉ sau 4 epoch.
- **`D6` — Thay Mệnh đề 2(b) rỗng bằng cơ chế co bất định OOD đích thực**: Chứng minh và cài đặt cơ chế co logit liên tục về prior không gắn ($`\ell \to b_0`$) khi không tìm thấy túi gắn khớp, chặn trôi hiệu chuẩn ep 100 và giữ **`OOD Test Loss < 0.68`** (thay cho ngưỡng rỗng `10 nats`).
- **`D7` — Vượt trọn bộ ngưỡng nghiệm thu trên cả 4 benchmark chuẩn VÀ toàn bộ bộ metric không-shortcut** (chi tiết tại Bảng 1 bên dưới).

---

## 3. Bảng 1 — Ngưỡng Đạt Chuẩn Bắt Buộc (`D7`) Cho Vòng 2

### Phần A — 4 Benchmark Chuẩn (`seed = 42`, `LR = 5e-5`, ≤ 1.08M tham số, `0` BatchNorm)

| Benchmark | Mốc tham chiếu mạnh nhất (`HT v2.0` / `EquiBAN V1`) | Ngưỡng AUROC Vòng 2 | Ngưỡng AUPRC Vòng 2 | Ngưỡng Acc Vòng 2 | Ngưỡng Test Loss / $`\text{ECE}_{15}`$ | Ổn định Ep-100 |
|---|---|---:|---:|---:|---|---|
| **BioSNAP random** | `0.9288` / `0.9293` / `0.8671` / `Loss 0.3977` | **≥ 0.932** | **≥ 0.933** | **≥ 0.870** | **`Loss < 0.38`**, `ECE < 0.07` | `Loss < 0.42`, `thred_optim` ∈ [0.40, 0.60] |
| **BindingDB random** | `0.9631` / `0.9519` / `0.9093` / `Loss 0.2702` | **≥ 0.965** *(phá trần `0.9631`)* | **≥ 0.954** | **≥ 0.912** | **`Loss < 0.26`**, `ECE < 0.04` | Không tụt `AUPRC` đuôi trên (`< 0.003`) |
| **BioSNAP cluster** | `0.8127` / `0.8226` / `0.7552` / `Loss 0.6897` | **≥ 0.820** | **≥ 0.828** | **≥ 0.760** | **`Loss < 0.62`**, `ECE < 0.12` | **`Ep100 Loss < 0.68`**, chặn trôi `0.9094` |
| **BindingDB cluster** | `0.6664` *(shortcut)* / `0.6002 -> 0.5080` *(V1)* | **≥ 0.700** *(thật, không shortcut)* | **≥ 0.630** | **≥ 0.630** | **`Loss < 0.68`**, `ECE < 0.14` | Không sụp đổ sau ep 4 (`Ep100 AUROC >= 0.67`) |

### Phần B — Bộ Metric Không-Shortcut & Cơ Chế Vật Lý Bắt Buộc

| Nhóm kiểm định | Chỉ số bắt buộc | Hiện trạng (`HT v2.0` / `EquiBAN V1`) | Ngưỡng Đạt Chuẩn Vòng 2 |
|---|---|---|---|
| **Khử shortcut nội-thực thể** | $`\text{AUROC}_{\text{intra-P}}`$ *(BioSNAP / BDB rand / BioSNAP clust / BDB clust)* | `0.839` / `0.870` / `0.698` / `0.538` *(HT)* | **≥ 0.865 / ≥ 0.895 / ≥ 0.750 / ≥ 0.650** |
| **Khử shortcut nội-thuốc** | $`\text{AUROC}_{\text{intra-D}}`$ *(cả 4 benchmark)* | Chưa đạt chuẩn chống ghi nhớ khung thuốc | Báo cáo đầy đủ & **vượt `HT v2.0` trên cả 4 tập** |
| **Tương tác cặp thuần** | `Drug-Shuffled AUROC` & **Pure Int. Gain** ($`\Delta_{\text{int}}`$) | `Drug-Shuf ~ 0.78–0.80` (`BDB rand`), `0.629` (`BDB clust`) | `Drug-Shuf` hạ sâu về vùng **`0.50–0.58`**, $`\Delta_{\text{int}}`$ **tăng mạnh ở mọi split** (`BDB clust` ≥ +0.12) |
| **Mẫu ngược biên protein** | **Counter-Marginal `AUROC` & `Acc`** (`BioSNAP` / `BDB rand`) | `Acc_CM`: `60.7%` / `61.1%` *(V1)* vs `63.9%` / `66.8%` *(HT)* | **`Acc_CM` ≥ 70%** trên cả `BioSNAP rand` & `BDB rand` *(kèm báo cáo `AUROC_CM`)* |
| **Ma trận `2×2 Semi-Cold`** | Ô **`Seen-D / Unseen-P`** trên `BindingDB` (`(P1, D) -> (P2, D)`) | `HT v2.0`: `AUROC 0.6664` (`Drug-Shuf 0.6271`, $`\Delta_{\text{int}} = +0.0393`$) | **`AUROC >= 0.71`**, $`\Delta_{\text{int}} \ge +0.14`$, $`\text{AUROC}_{\text{intra-P}} \ge 0.68`$, `Loss < 0.68` |
| **Vật lý túi gắn & bất biến** | Trung vị $`L_{\text{eff}} / L`$, $`\gamma_{\text{pos}} - \gamma_{\text{neg}}`$, $`\lvert\rho(\lvert\text{logit}\rvert, N\cdot L)\rvert`$ | $`L_{\text{eff}}/L \approx 42\text{--}49\%`$, $`\Delta\gamma \approx 0.02\text{--}0.07`$ | $`L_{\text{eff}}/L \le 20\%`$, $`\gamma_{\text{pos}} \gg \gamma_{\text{neg}}`$, giữ $`\lvert\rho\rvert \le 0.08`$ |
