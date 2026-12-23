# Phản Biện Độc Lập #4 — Hậu Kiểm Thực Nghiệm & Lý Thuyết Vòng 2 (`EquiBAN v2`)

**Tài liệu đối chiếu:** [04_experiments_and_analysis.md](04_experiments_and_analysis.md), [01_theorist_proposal.md](01_theorist_proposal.md), [02_critic_theory_review.md](02_critic_theory_review.md), [../round_1/05_experiments_and_analysis.md](../round_1/05_experiments_and_analysis.md) và mã nguồn cài đặt `equiban_v2.py`.

## Kết Luận: **SỬA CHỮA LỚN — MAJOR REVISION (HỢP NHẤT VÒNG 1 + VÒNG 2 THÀNH VÒNG 3)**

Vòng 2 (`EquiBAN v2`) không thất bại toàn diện như Vòng 1. Mô hình **chứng minh được 2 kết quả nổi bật đạt chuẩn Q1**, nhưng lại suy giảm trên **3/4 benchmark còn lại** do bốn lỗi cơ chế–toán học có thể khoanh vùng chính xác.

Nhiệm vụ của Vòng 3 là hợp nhất ba phần vào một kiến trúc tối giản duy nhất (`EquiBAN v3`): **đỉnh `BioSNAP` của Vòng 1**, **đỉnh `BindingDB random` cùng `Non-Cognate Null Grounding` của Vòng 2**, và **cách khắc phục sụp đổ `BindingDB cluster`**.

### Hai Kết Quả Nổi Bật Của Vòng 2 Đã Được Kiểm Chứng

1. **Hóa giải trọn vẹn Nghịch lý `BindingDB random` (vượt toàn diện mọi baseline & `0` overfit đến Ep 100)**:
   - Tại `Best Ep 56`: `AUROC = 0.9646`, `AUPRC = 0.9582`, `Acc = 0.9098`, `Test Loss = 0.2737`. Đến `Ep 100` tiếp tục tăng đạt **`AUROC = 0.9659`**, **`AUPRC = 0.9601`**, **`p=0.5 Acc = 0.9122`**, **`Test Loss = 0.2737`** (`CollapseGap = -0.0013`).
   - Cải thiện đến từ tương tác thật: cắt mạnh **`Drug-Shuf` `-0.1268`** (`0.7780 -> 0.6512`, và `0.6316` ở Ep 100), đẩy thặng dư tương tác thuần **`Pure Int. Gain`** ($`\Delta_{\text{int}}`$) **tăng `+69.4%`** (`+0.1850 -> +0.3134`, và `+0.3343` ở Ep 100), thiết lập mốc SOTA mới **`Intra-Prot AUROC = 0.8905`**.
2. **Chứng minh nhân quả của `Non-Cognate Null Grounding`** ($`\mathcal{L}_{\text{null}}`$) **trên `BioSNAP random` (`B1`** $`\lambda_{\text{null}}=0`$ **vs `Full v2`** $`\lambda_{\text{null}}=0.50`$):
   - Giảm **`-39.8%` Test Loss** (`0.6939 -> 0.4178`) và **`-40.3%`** $`\text{ECE}_{15}`$ (`0.1352 -> 0.0808`), kéo chuẩn phản thực `CF` $`\lVert\tilde{\mathbf{z}}\rVert_2`$ từ `0.859 -> 0.397`.
   - Tăng đồng thời **`AUPRC` `+0.0063`**, **`Pure Int. Gain` `+0.0165`** (`+0.2607`, cao nhất mọi mô hình) và **`CM-AUROC` `+0.0438`**.

### Thất Bại Rõ Ràng Trên 3/4 Benchmark Còn Lại

- **`BioSNAP random`**: `AUROC` tụt từ `0.9281` (V1) / `0.9288` (`HT v2.0`) xuống **`0.9184`** (`-0.010`); ngay cả `B1` ($`\lambda_{\text{null}} = 0`$) cũng tụt về `0.9196`, chứng tỏ nguyên nhân nằm trong kiến trúc `GrandCanonicalBAN v2`, không phải do $`\mathcal{L}_{\text{null}}`$.
- **`BioSNAP cluster`**: Không giữ được mức tốt nhất của Vòng 1 (`0.8127`), giảm xuống **`0.7737`** (`-0.039`, `Ep 100 = 0.7358 / Loss 0.8851`).
- **`BindingDB cluster`**: Dừng đỉnh yếu ở Ep 1 (`0.6316`, thuần đường tắt biên với `Drug-Shuf = 0.6289`, $`\Delta_{\text{int}} = +0.0028`$, `Intra-Prot = 0.4515`) rồi sụp về **`0.5113` / `Test Loss = 1.3839`** tại Ep 100.

---

## 1. Bốn Nguyên Nhân Cơ Chế & Toán Học Sâu

### Nguyên nhân 1 — Nhầm Lẫn Trung Bình Quần Thể $`\mathbb{E}_p[\mathbf{v}(p)]`$ Với Trung Bình Nội Chuỗi $`\frac{1}{L_b}\sum_j \mathbf{v}_{p,j}`$ (`Bug 2.1 + 2.3`)

- Lý thuyết Vòng 2 nhắm tới việc khử thiên lệch quần thể protein $`\mathbb{E}_p[\mathbf{v}(p)]`$, nhưng cài đặt `sequence-centering` (`k_c`, `v_c`, `v_check`) lại trừ **trung bình nội chuỗi** của từng protein đơn lẻ:

```math
\check{\mathbf{v}}_{p,j} = \mathbf{v}_{p,j} - \frac{1}{L_b}\sum_{m=1}^{L_b} \mathbf{v}_{p,m}.
```

- **Xóa bản sắc cấu trúc ESM-2**: Phép trừ nội chuỗi cắt đứt hoàn toàn thông tin nếp gấp và siêu họ toàn cục mà ESM-2 mã hóa trên chuỗi protein, làm giảm mạnh kết quả trên `BioSNAP cluster` (`0.8127 -> 0.7737`) và kéo tụt `BioSNAP random` (`0.9281 -> 0.9184`, được xác nhận khi `B1` tắt $`\mathcal{L}_{\text{null}}`$ vẫn tụt về `0.9196`).
- **Làm trắng trên mặt cầu** $`\mathbb{S}^{63}`$ & **làm nổ** $`L_{\text{eff}}`$ **lên `70–96%`**: Chuẩn hóa $`L_2`$ các khóa đã căn giữa ($`\hat{\mathbf{k}}`$) trải phẳng đẳng hướng toàn bộ `~450` residue lên mặt cầu $`\mathbb{S}^{63}`$. Khi lấy trung bình 8 × 30 phân bố chú ý nguyên tử–đầu không phối hợp nhau, độ trải túi gắn hữu hiệu $`L_{\text{eff}}/L`$ phình lên **`70–96%`** (tệ hơn hẳn mức `42–49%` của Vòng 1), khiến tổng có trọng số trên $`\check{\mathbf{v}}_{p,j}`$ tự triệt tiêu về nhiễu nền!

### Nguyên nhân 2 — `l_gam` + `10x LR` Trên $`\mu`$ Đẩy $`Z_{\text{solv}} \to 66,400`$, Triệt Tiêu $`\gamma_{\text{pos}} \approx \gamma_{\text{neg}} \approx 0.08`$ (`Bug 2.2`)

- Kết hợp thành phần phạt `l_gam` với tốc độ học **`10x LR`** trên tham số $`\mu_h`$ tạo hiệu ứng một chiều, liên tục đẩy $`\mu \to 0.35`$ và $`\beta \to 15.1`$.
- Hệ quả là hàm phân hoạch dung môi phình cực đại:

```math
Z_{\text{solv}} = L_0\,e^{\beta\mu} \approx 400\,e^{5.11} \approx \mathbf{66,400},
```

ép cả hai nhánh về sát đáy dưới `0.12`: $`\gamma_{\text{pos}} = 0.0886`$ **vs** $`\gamma_{\text{neg}} = 0.0852`$ trên `BindingDB random`, và **`0.0711` vs `0.0704`** trên `BindingDB cluster` (Ep 100). Độ chiếm dụng mất hoàn toàn năng lực phân tách cặp gắn–không gắn.

### Nguyên nhân 3 — Bộ Khuếch Đại Nhiễu Tại Gốc Quả Cầu $`s/r_0 = 21.6\times`$ (`Cơ chế 3.4`)

- Trong `UnitBallClassifier`, bán kính làm mượt nhỏ ($`r_0 = 0.35`$) kết hợp hệ số thang $`s = 7.562`$ tạo ra độ dốc cực lớn quanh điểm gốc $`\mathbf{z} = \mathbf{0}`$:

```math
\left.\frac{\partial (\text{logit})}{\partial \lVert\mathbf{z}\rVert_2}\right\rvert_{\mathbf{z}=\mathbf{0}} \sim \frac{s}{r_0} = \frac{7.562}{0.35} = \mathbf{21.61\times}.
```

- Khi sang OOD (`BindingDB cluster`), dù chuẩn đặc trưng đã co rất nhỏ ($`\lVert\mathbf{z}\rVert_2 = 0.135`$), độ dốc 21.6× lập tức khuếch đại nhiễu nhỏ này thành **`RMS_logit = 3.122`**, đẩy `Test Loss` lên tới **`1.3839`** và phá hỏng cam kết hiệu chuẩn OOD.

### Nguyên nhân 4 — Giải Mã Trọn Vẹn Sụp Đổ `BindingDB cluster` (`0.50–0.51`) Trên Mọi Biến Thể `EquiBAN` (`Cơ chế 3.1–3.3`)

- **Bác bỏ giả thuyết quá dung lượng GNN thuốc**: `B2 Core (DrugGCNLN)` cũng sụp nặng ngang ngửa về **`0.5150`**, chứng minh `EquiDrugGNNv2` không phải nguyên nhân chính.
- **`EquiProteinESM` phá hủy đa tạp ESM-2 đóng băng chỉ sau 4 epoch**: Khối `EquiProteinESM` (`309K` Conv1d tự do, không có neo dư tới biểu diễn ESM-2 đóng băng) nhanh chóng bẻ cong đa tạp mượt xuyên họ `50-NN` của ESM-2 đóng băng (**`AUROC = 0.6292`**) thành các mã định danh nguồn cục bộ kiểu `1-NN` phản tương quan (**`AUROC = 0.4441`**) chỉ trong 4 epoch.
- **Kẽ hở ghi nhớ đồng-cụm thưa (*sparse block-diagonal co-cluster memorization*) lách qua** $`\mathcal{L}_{\text{null}}`$: Tập huấn luyện `BindingDB cluster` có mật độ cạnh quan sát cực thưa (**`0.162%`**) và **`66.9%` protein thuần `0/1`** (chỉ có `407` protein hỗn hợp). Vì hoán vị không điểm cố định (*derangement*) ngẫu nhiên hiếm khi rơi vào cùng một khối thử nghiệm hẹp, mô hình dễ dàng lách qua $`\mathcal{L}_{\text{null}}`$ (`tr_bce -> 0.053`, `tr_null -> 0.068`), trong khi nhánh định tuyến tách rời $`\mathbf{q}\mathbf{k}^\top`$ học định tuyến băm (*hash routing*) thay vì độ khớp pharmacophore–motif có ràng buộc vật lý.

---

## 2. Năm Yêu Cầu Bắt Buộc Cho Theorist Vòng 3 (`R3-1` đến `R3-5`)

**Điều kiện so sánh công bằng giữ nguyên**: tổng tham số huấn luyện **≤ 1.08M**, **`0` tầng `BatchNorm`**, **`0` buffer**, `LR = 5e-5`, `seed = 42`.

- **`R3-1` [Xóa Bỏ `Sequence-Centering` + Neo Dư ESM-2 Đóng Băng]**:
  - Xóa hoàn toàn `k_c`, `v_c`, `v_check` khỏi tầng tương tác.
  - Bổ sung **Neo Dư ESM-2 Đóng Băng (*Frozen-ESM Residual Anchor*)** trong `EquiProteinESM`:

```math
\mathbf{H}_p = \mathrm{LN}_{\text{out}}\!\Big(\mathbf{W}_{\text{anchor}}\mathrm{LN}_{\text{in}}(\mathbf{E}_{\text{ESM}}) + \alpha\,\mathrm{DilatedResCNN}(\mathbf{E}_{\text{ESM}})\Big),
```

với $`\alpha`$ khởi tạo nhỏ và dropout `0.20` trên nhánh dư CNN, để việc tinh chỉnh túi gắn cục bộ luôn bảo toàn đa tạp mượt xuyên họ `50-NN` của ESM-2 đóng băng thay vì bị uốn thành ID `1-NN` (`0.444`).

- **`R3-2` [Chú Ý Năng Lượng Song Tuyến Gắn Kết + Cổng Túi Gắn Chia Sẻ Phía Protein + Bể Dung Môi Mở Rộng Theo Chiều Dài]**:
  - Khôi phục bể dung môi mở rộng theo chiều dài chuỗi $`Z_{\text{solv}} = L_b\,e^{\mu_h}`$; **XÓA BỎ hoàn toàn `l_gam` và `10x LR` trên** $`\mu`$.
  - Gắn chặt năng lượng định tuyến vào chính không gian con tương thích song tuyến pharmacophore–motif (loại bỏ định tuyến băm tách rời $`\mathbf{q}\mathbf{k}^\top`$), đồng thời bổ sung **cổng thiên hướng túi gắn phía protein** $`g_{\text{site}}(p)_j`$ dùng chung cho mọi nguyên tử phối tử để toàn bộ phối tử cùng hội tụ vào một túi gắn nhất quán `10–20%` chiều dài chuỗi ($`L_{\text{eff}}/L \le 25\%`$).

- **`R3-3` [Đầu Quả Cầu Đơn Vị Có Cổng Độ Chiếm Dụng & Độ Dốc Gốc Bị Chặn** $`s/r_0 \le 6.0`$]:
  - Đặt $`r_0 \ge 1.0`$ sao cho độ dốc tại gốc bị chặn chặt $`s/r_0 \le 6.0`$, đồng thời cổng hóa trực tiếp bán kính quả cầu theo độ chiếm dụng gắn trung bình $`\bar{\gamma}`$:

```math
\tilde{\mathbf{z}} = \bar{\gamma}\,\frac{\mathbf{z}}{\sqrt{r_0^2 + \lVert\mathbf{z}\rVert_2^2}},
```

giữ `LABEL_SMOOTH = 0.0` và $`b_0`$ bị chặn quanh prior. Thiết kế này tự nhiên đảm bảo $`\gamma_{\text{pos}} \gg \gamma_{\text{neg}}`$ (không cần mẹo `l_gam`) và co bất định OOD êm (**`OOD Loss < 0.68`**), trong khi bảo toàn đỉnh **`BindingDB random >= 0.965 / 0.960`**.

- **`R3-4` [Phá Ghi Nhớ `1-NN` Thực Thể Thuần & Đồng-Cụm Qua Cân Bằng Độ Thuần + Tương Phản Cùng-Thực-Thể + Neo Tâm Không Khớp]**:
  - Giữ lại **`EquiDrugGNNv2`** (`309.8K`, chú ý trắc địa bất đối xứng 4 × 24, dropout `0.15`) và **`Non-Cognate Null Grounding`** (đã bỏ `l_gam`).
  - Khép kẽ hở `66.9%` thực thể thuần `0/1` bằng hai cơ chế sạch, không thay đổi suy luận lúc kiểm thử:
    1. **Tái trọng số độ thuần thực thể trong BCE (*Entity-Purity Reweighting*)**: giảm trọng số các thực thể thuần `0/1` so với thực thể hỗn hợp chỉ dựa trên thống kê tập `train`.
    2. **Ghép cặp tương phản cùng-thực-thể trái nhãn trong batch (*Same-Entity Opposite-Label Contrastive Pairing*)**: so sánh $`(d^+, p)`$ với $`(d^-, p)`$ và $`(d, p^+)`$ với $`(d, p^-)`$ trên các thực thể hỗn hợp — triệt tiêu đồng nhất các thành phần đường tắt biên $`g_P(p)`$ và $`g_D(d)`$ ngay trong gradient.

- **`R3-5` [Ngưỡng Nghiệm Thu Toàn Diện Trên 4/4 Benchmark & Cơ Chế Nhiệt Động]** (chi tiết tại Bảng 1).

---

## 3. Bảng 1 — Ngưỡng Nghiệm Thu Bắt Buộc (`R3-5`) Cho Vòng 3 (`EquiBAN v3`)

| Benchmark / Kiểm định | Mốc tốt nhất hiện có (`HT v2.0` / `R1` / `R2`) | AUROC | AUPRC | Acc / `Intra-P` | Test Loss | Không-shortcut & Ổn định Ep 100 |
|---|---|---:|---:|---|---:|---|
| **BindingDB random** | R2: `0.9659 / 0.9601 / Loss 0.2737` | **≥ 0.965** | **≥ 0.958** | `Intra-P` **≥ 0.895** | **< 0.28** | `Drug-Shuf` ≤ 0.66, $`\Delta_{\text{int}} \ge +0.30`$ |
| **BioSNAP random** | R1/HT: `0.9288 / 0.9293 / Acc 0.8671` | **≥ 0.930** | **≥ 0.931** | `Acc` **≥ 0.868** | **< 0.40** | $`\Delta_{\text{int}} \ge +0.25`$ |
| **BioSNAP cluster** | R1: `0.8127 / 0.8226 / Acc 0.7552` | **≥ 0.815** | **≥ 0.825** | `Acc` **≥ 0.755** | **< 0.66** | `Ep100 AUROC` **≥ 0.795** |
| **BindingDB cluster** | HT *(short.)*: `0.6652 / 0.5939`; R2: `0.5113` *(ep100)* | **≥ 0.685+** | **≥ 0.615+** | `Intra-P` **≥ 0.58+** | **< 0.68** | $`\Delta_{\text{int}} \ge +0.08\text{+}`$, **không sụp đổ Ep100** (`AUROC >= 0.66`, `Loss < 0.72`) |
| **Kiểm định nhiệt động** | R2: $`L_{\text{eff}}/L = 71\text{--}91\%`$, $`\Delta\gamma \approx 0.003`$ | — | — | — | — | $`L_{\text{eff}}/L \le 25\%`$ VÀ $`\gamma_{\text{pos}} - \gamma_{\text{neg}} \ge +0.05`$ |
