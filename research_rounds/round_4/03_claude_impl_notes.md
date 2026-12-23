# Ghi Chú Cài Đặt & Kiểm Thử Vòng 4 (`EquiBAN v4`)

Cài đặt `EquiBAN v4` bám sát đặc tả lý thuyết [01_theorist_proposal.md](01_theorist_proposal.md) và thực thi trọn vẹn **5 điểm sửa bắt buộc (`+0` tham số)** từ Phản biện Độc lập #7 ([02_critic_theory_review.md](02_critic_theory_review.md)). Toàn bộ mã nguồn baseline và các vòng trước (**`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`, `equiban.py`, `equiban_v2.py`, `equiban_v3.py`**) được **giữ nguyên**; chỉ bổ sung tối thiểu vào `configs.py` và `main.py`.

---

## 1. Các Tệp Tạo Mới & Cập Nhật

- **Tạo mới**:
  - `equiban_v4.py`: cài đặt đầy đủ `soft_ball`, `EquiDrugGNNv4`, `EquiProteinESMv4`, `EquiPocketBANv4`, `EquiCalibratedHeadv4`, `EquiBANv4`, `build_optimizer_v4`, và `EquiBANv4Trainer` (kế thừa hạ tầng `EquiBANv3Trainer`, bổ sung làm mượt nhãn bảo toàn prior, mất mát không khớp $`\mathcal{L}_{\text{null}}^{(4)}`$ dạng tổng sai lệch–phương sai chính xác, bộ chẩn đoán theo epoch `_probe`, và kiểm định hoán vị đơn phương thức `3` seed `_perm_probe` gắn trực tiếp trong `_final_metrics`).
  - **2 tệp cấu hình YAML**:
    - `configs/EquiBAN_v4.yaml` (`random`: `BATCH_SIZE=64`, `WD=0.01`, `LABEL_SMOOTH=0.01`, `DA.TASK=false`, `DA.USE=false`).
    - `configs/EquiBAN_v4_cluster.yaml` (`cluster`: `BATCH_SIZE=32`, `WD=0.05`, `LABEL_SMOOTH=0.05`, `DA.TASK=true`, `DA.USE=false`).
    - Cả hai cấu hình khóa chung `LR=5e-5`, `EMA=0.999`, `WARMUP=3`, `CLIP=2.0`, `PURITY_WEIGHT=true`, `CONTRA_LAMBDA=0.25`, `NULL_LAMBDA=0.50`, `TOKEN_DROP=0.10`, `OUT_DROP=0.15`, `DEC_DROP=0.20`, `R0=0.60`, `S_MAX=7.5`, `S_INIT=5.5`, `WGAM_LO=2.0`, `WGAM_HI=4.0`, `WGAM_INIT=2.5`, `SITE_TAU=3.0`, `CONV_CAP=18.0`, `ALPHA_INIT=0.70`.
- **Cập nhật tối thiểu**:
  - `configs.py`: thêm nhánh khóa riêng cho `EquiBAN_v4` (`R0`, `S_INIT`, `WGAM_LO`, `WGAM_HI`, `WGAM_INIT`, `CONV_CAP`, `ALPHA_INIT`); các phương pháp trước bỏ qua hoàn toàn.
  - `main.py`: nối nhánh `cfg.METHOD == "EquiBAN_v4"` (tái sử dụng dataset/collate của `EquiBAN_v2` và `ContrastPairedSampler` của `EquiBAN_v3`, truyền `train_pos_rate` vào `set_prior` & `EquiBANv4Trainer`, gắn `build_optimizer_v4`).

---

## 2. Ngân Sách Tham Số & Nhóm Optimizer (`0` BatchNorm, `0` Buffer)

| Mô-đun (`EquiBANv4`) | Số tham số | Tỉ trọng | Ghi chú kiến trúc |
|---|---:|---:|---|
| `EquiDrugGNNv4` | `309,928` | `29.52%` | `EquiDrugGNNv2` (`309,800`) + nhánh tắt pharmacophore `0-hop` `raw_g_loc` (`128`, $`g_{\text{loc}}^{(0)}=0.25`$, `WD=0`) |
| `EquiProteinESMv4` | `309,696` | `29.50%` | `FrozenTableRef` cho bảng ESM-2 & `_anc0_ref`; dropout toàn residue `[B, L, 1]`; `w_anc` trực giao chuẩn hóa hàng không bias (`WD=0`); 3 khối Pre-LN Dilated Conv1d `(1, 2, 4)` chặn Frobenius `c_conv=18.0`; $`\alpha^{(0)}=0.70`$ |
| `EquiPocketBANv4` | `266,321` | `25.37%` | 4 chiếu bất đối xứng không bias `W_q, W_k, W_u, W_v`; Chiếu Cầu Mềm $`\mathcal{B}_{64}`$; đo lường túi $`\pi^{\text{site}}`$ dùng chung (`site_tau=3.0`); căn giữa chuỗi hai lượt trên `v_check`; bể Langmuir $`\log Z_{\text{solv},h}=\beta_h\mu_h`$ |
| `EquiCalibratedHeadv4` | `163,971` | `15.62%` | MLP không bias `512->256->128` chặn Frobenius ($`c_1=33.94, c_2=16.97`$); quả cầu mở `r_0=0.60`; logit năng lượng tự do dạng cộng $`b_0 + w_\gamma(\bar{\gamma} - 0.36) + s c`$ |
| **Tổng cộng** | **`1,049,916`** | **`100.00%`** | **≤ 1.08M, `0` `BatchNorm`, `0` registered buffer** |

Phân chia đúng **2 nhóm `AdamW`** trong `build_optimizer_v4` tại tốc độ học đồng nhất **`1x LR = 5e-5`**:

| Nhóm Optimizer | Số tham số | Số tensor | LR | Weight Decay | Thành phần |
|---|---:|---:|---:|---:|---|
| Nhóm 1 (ma trận trọng số) | `981,024` | `27` | `5e-5` | `WD` (`0.01` / `0.05`) | Ma trận trọng số `ndim >= 2` (trừ nhóm `NO_DECAY_KEYS_V4`) |
| Nhóm 2 (không suy giảm chuẩn) | `68,892` | `56` | `5e-5` | `0.0` | `LayerNorm`, bias, `dist_bias`, `g_bond`, `bond_bias`, **`w_anc`** (`61,440`), **`raw_g_loc`** (`128`), `raw_alpha`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_w_gam`, `raw_b0` |
| **Tổng cộng** | **`1,049,916`** | **`83`** | — | — | Khớp chính xác 981,024 + 68,892 = 1,049,916 |

---

## 3. Xác Nhận Thực Thi Trọn Vẹn 5 Điểm Sửa Bắt Buộc Từ Phản Biện #7

| # | Điểm sửa bắt buộc (Phản Biện Độc Lập #7) | Xác nhận triển khai trong `equiban_v4.py` |
|---|---|---|
| **#1** | Tham số hóa $`\mu_h = 0.48\,\sigma(8\,\text{raw}_{\mu,h}) \in (0, 0.48)`$ tại $`\mu_h^{(0)} = \mathrm{linspace}(0.05, 0.09, 8)`$ | `EquiPocketBANv4.__init__` & `mu`: dùng `_inv_sigmoid_k(mu0 / 0.48, 8.0)` và `0.48 * sigmoid(8.0 * raw_mu)`, gỡ tê liệt đuôi sigmoid và giữ trần cứng `0.48`. |
| **#2** | Khóa `site_tau = 3.0`, khởi tạo $`\mathcal{N}(0, 1/\sqrt{128})`$ trên `W_q, W_k, W_u, W_v`, chỉ căn giữa chuỗi trên `v_check` | `EquiPocketBANv4.__init__` & `project`: đặt `site_tau=3.0`, khởi tạo chuẩn $`\mathcal{N}(0, 1/\sqrt{128})`$, chiếu cầu mềm `soft_ball(..., c=64.0)`, và áp **căn giữa chuỗi hai lượt (*double-pass*)** trên `v_check` đưa sai số dư `fp32` xuống `2.5e-6`. |
| **#3** | Khóa `r_0 = 0.60` trong đầu ra quả cầu mở & logit cộng $`b_0 + w_\gamma(\bar{\gamma} - 0.36) + s c`$ | `EquiCalibratedHeadv4.forward`: `u = z / sqrt(0.60^2 + norm(z)^2)`, $`w_\gamma \in (2.0, 4.0)`$ ($`w_\gamma^{(0)}=2.5`$), $`s \in (0, 7.5)`$ ($`s^{(0)}=5.5`$), `GAMMA_REF = 0.36`. |
| **#4** | Tổng sai lệch–phương sai chính xác $`\ell_u = \mathbb{E}_{\mathcal{C}}[\lVert\mathbf{u}_{\text{cf}}\rVert_2^2]`$ + khôi phục `(did != did[pi])` trong `m_cf` | `EquiBANv4Trainer._null_loss_v4`: tính `l_u = u_c.pow(2).sum(dim=-1).mean()`, `m_cf` kiểm đủ `(did != did[pi]) & (pid != pid[pi]) & (~isin(train_pos_keys))`, kết hợp làm mượt nhãn bảo toàn prior `y_t = (1 - eps) * y + eps * train_pos_rate`. |
| **#5** | `c_conv = 18.0` + `kaiming_normal_('relu')`/`zeros_`; dropout toàn residue `[B, L, 1]`; `FrozenTableRef` lazy-device cho `esm_drift_cos`; tích hợp `_perm_probe` `3` seed | `EquiProteinESMv4` & `EquiBANv4Trainer._perm_probe`: đủ `conv_cap=18.0`, khởi tạo Kaiming tường minh, mặt nạ rơi `[B, L, 1]` bù nghịch đảo, `_anc0_ref = FrozenTableRef(...)` tự đồng bộ thiết bị trong `esm_drift_cos()`, và `_perm_probe` hoán vị đồng bộ `(k[pi], vc[pi], log_pi[pi], pmask[pi])` tự động ghi vào `_final_metrics`. |

---

## 4. Kiểm Định Vật Lý Bước 0 (Batch Thật `BindingDB`) & Smoke Test 1 Epoch

| Hạng mục kiểm định | Kết quả đo được | Mốc lý thuyết / Đánh giá |
|---|---|---|
| Chuẩn Chiếu Cầu Mềm (`soft_ball`, batch thật) | `q = 0.700`, `u = 0.699`, `k = 0.693` | Khớp sát mốc giải tích `0.7043` |
| Sai số căn giữa chuỗi hai lượt trên `v_check` | $`\lvert\sum_j \check{\mathbf{v}}_j\rvert = 2.5\times 10^{-6}`$ | Đạt — triệt tiêu rò rỉ nền protein tới mức `fp32` |
| Độ chiếm dụng Bước 0 $`\bar{\gamma}^{(0)}`$ (batch thật `BindingDB`) | Trung bình **`0.359`** (dải `[0.331, 0.385]`) | Khớp chính xác tâm $`\gamma_{\text{ref}} = 0.36`$ |
| Độ chiếm dụng tổng hợp theo head $`\gamma_h^{(0)}`$ | Dải `[0.284, 0.431]` (trung bình **`0.362`**) | Đạt — 8/8 head nằm gọn trong vùng nhạy tuyến tính |
| Chuẩn Frobenius 3 tầng Dilated Conv1d khởi tạo | `15.96`, `15.99`, `15.97` | Đạt — nằm dưới trần `c_conv = 18.0` (`~16.0` Kaiming) |
| Các tham số hình học & bảo toàn neo ESM Bước 0 | `alpha = 0.70`, `g_loc = 0.25`, `w_gam = 2.5`, `s = 5.5`, `r_0 = 0.60`, `esm_drift_cos = 1.0000` | Đạt — khớp đúng đặc tả Vòng 4 |
| Smoke test 1 epoch end-to-end (`BindingDB cluster`) | `AUROC = 0.618`, `0` `NaN`/`Inf`; `metrics_extended.json` ghi đủ `best_drug_shuf_auroc`, `best_pure_int_gain`, `best_esm_drift_cos`, `best_L_eff_frac`, `best_pi_eff_frac` | Đạt — sẵn sàng cho loạt huấn luyện Vòng 4 |
