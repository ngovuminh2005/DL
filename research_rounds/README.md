# Theo Dõi Các Vòng Nghiên Cứu (Research Rounds)

**Mục tiêu**: Nâng cấp `DrugBAN` (Bai et al., *Nature Machine Intelligence* 2023) và các phiên bản `HaTinh` (v1.0–v2.0) thành một phương pháp **đạt chuẩn Q1, lý thuyết sắc nét, tối giản, không chắp vá**, vượt trội rõ rệt cả `DrugBAN` lẫn `HaTinh v2.0` trên **toàn bộ các chỉ số** (`AUROC`, `AUPRC`, `Accuracy`, `F1`, `Sensitivity`, `Specificity`, `Precision`, `Test Loss`) tại `seed=42`, kèm phân tích cơ chế rõ ràng.

## Mốc Tham Chiếu (`seed=42`, từ `README.md` & `REPORT.md`)

| Benchmark | DrugBAN (tái lập / bài báo) | HaTinh v2.0 (`seed=42`) | Mục tiêu cần vượt |
|---|---|---|---|
| **BioSNAP random** | AUROC 0.9091, AUPRC 0.9126, Acc 0.8389, Loss 0.7399 | AUROC 0.9288, AUPRC 0.9272, Acc 0.8667, Loss 0.6264 | Vượt cả hai trên mọi chỉ số |
| **BindingDB random** | AUROC 0.9631, AUPRC 0.9517, Acc 0.9065 | AUROC 0.9631, AUPRC 0.9519, Acc 0.9093, Loss 0.3437 | Phá trần 0.9631 & vượt mọi chỉ số |
| **BioSNAP cluster** | Non-DA: 0.6369 / 0.6330 / 0.5766 / Loss 0.7069 (DA bài báo: 0.684) | AUROC 0.7895, AUPRC 0.7920, Acc 0.7089, Loss 1.1385 | Vượt AUROC/AUPRC/Acc VÀ giảm mạnh Loss $\ll 0.70$ |
| **BindingDB cluster** | Non-DA bài báo: 0.575±0.025 (DA bài báo: 0.604) | AUROC 0.6664 (ep 10 → 0.6033), AUPRC 0.5947, Acc 0.5835, Loss 0.7975 | Chặn sụp đổ ep 10, vượt mọi chỉ số |

## Nhật Ký Các Vòng Nghiên Cứu

- **Vòng 1 (`round_1/`)**:
  - [00_shortcut_and_behavior_interim.md](round_1/00_shortcut_and_behavior_interim.md) — **Báo cáo tạm thời: Kiểm định Shortcut `feedback.png`, Audit 7 Checkpoint gốc (`DrugBAN` & `HaTinh v2.0` + hình `drugban_ht_shortcut_audit.png`), và Hành vi `EquiBAN A3`**
  - [00b_feedback_semicold_proof.md](round_1/00b_feedback_semicold_proof.md) — **Chứng minh Thực nghiệm `feedback.png`: Ngưỡng trần Shortcut Đơn phương thức (`Probe A`) & Ma trận 2×2 Semi-Cold trên `BindingDB` (`Probe B` + hình `feedback_shortcut_audit.png`) và Bộ 4 Metric Không-Shortcut cho Vòng 2**
  - [01_theorist_proposal.md](round_1/01_theorist_proposal.md) — Đề xuất lý thuyết ban đầu (`ThermoBAN`, bản lưu trữ)
  - [01_theorist_proposal_v2_equiban.md](round_1/01_theorist_proposal_v2_equiban.md) — Đề xuất lý thuyết tinh gọn (`EquiBAN`, bản lưu trữ)
  - [02_critic_theory_review.md](round_1/02_critic_theory_review.md) — **Phản biện độc lập #1 (`ThermoBAN`): SỬA CHỮA LỚN (MAJOR REVISION)**
  - [02b_critic_equiban_review.md](round_1/02b_critic_equiban_review.md) — **Phản biện bổ sung #1 (`EquiBAN`): CHẤP THUẬN CÓ ĐIỀU KIỆN (CONDITIONAL GO)** (5 sửa lỗi then chốt: bồn dung môi hằng $L_0 e^{\beta\mu}$, readout bậc nhất với $\sqrt{d}$, Nâng Cực Dung Môi trước `LayerNorm`, `LR=5e-5`, $\le 1.08\text{M}$ tham số)
  - [03_theorist_distilled_spec.md](round_1/03_theorist_distilled_spec.md) — **Đặc tả chốt Vòng 1 (`EquiBAN`, `1.048M` tham số, `LR=5e-5`, `0` BatchNorm, `1` hàm mất mát)**
  - [04_claude_impl_notes.md](round_1/04_claude_impl_notes.md) — **Ghi chú cài đặt & kiểm thử đạt chuẩn (`1,047,978` tham số, `0` BatchNorm)**
  - [05_experiments_and_analysis.md](round_1/05_experiments_and_analysis.md) — **Báo cáo Kết quả Thực nghiệm & Phân tích Cơ chế Vòng 1 (`EquiBAN A3` trên cả 4 benchmark + hình `round1_full_diagnostics.png`)**: đột phá `BioSNAP cluster` (`AUROC 0.8127`, `AUPRC 0.8226`, `Acc 0.7552`, `Loss 0.6897`), giảm `21–45%` Test Loss & `ECE` trên miền `random`, đồng thời chốt rõ 3 nút thắt gốc (`BindingDB cluster` shortcut collapse, đóng băng $\mu_{\text{solv}}/\tau$, overfit `EquiDrugGNN`) cho Fresh Critic #2 & Vòng 2.
  - [06_critic_empirical_review.md](round_1/06_critic_empirical_review.md) — **Phản Biện Độc Lập #2 — Hậu Kiểm Thực Nghiệm & Lý Thuyết Vòng 1: TỪ CHỐI (`REJECT`) & Bộ 7 Yêu Cầu Bắt Buộc (`D1–D7`) Cho Vòng 2**: mổ xẻ 5 nguyên nhân cơ chế/toán học sâu (*Double Scale-Invariance* khóa $\mu_{\text{solv}}/\tau$, `EquiDrugGNN` `508K` không dropout ghi nhớ `4,885` khung thuốc, nén đuôi trên `LABEL_SMOOTH=0.05` + chiều Hadamard `256` vs `768`, Mệnh đề 2(b) `10 nats` vô nghĩa trên OOD, và **Nghịch lý `BindingDB random`**) kèm kỷ luật chống AI slop và bảng ngưỡng nghiệm thu `D7` trên 4 benchmark + bộ metric không-shortcut.
- **Vòng 2 (`round_2/`)**:
  - [01_theorist_proposal.md](round_2/01_theorist_proposal.md) — **Đề Xuất Lý Thuyết Vòng 2 (`EquiBAN v2`: Quả Cầu Mở $\mathbb{B}^{128}(1)$ + Neo Tâm Không Khớp `Non-Cognate Null Grounding`, `1,045,626` tham số $\le 1.08\text{M}$, `0` BatchNorm)**: giải quyết trọn bộ `D1–D7` bằng `GrandCanonicalBAN v2` ($H=8$, căn giữa toàn chuỗi protein, bỏ `self.ln(r)`, bồn dung môi hằng $L_0=400$), `UnitBallClassifier` không bias bảo toàn điểm $\mathbf{0}$ ($r_0=0.35$, `LABEL_SMOOTH=0.0`), hàm mục tiêu `Non-Cognate Null Grounding` ($\lambda_{\text{null}}=1.0$, `0%` chi phí encoder phụ) kèm chứng minh 3 dòng hóa giải đồng thời Nghịch lý `BindingDB random` & thực thể thuần-`1`/thuần-`0`, và `EquiDrugGNN v2` cân đối `309,800` tham số.
