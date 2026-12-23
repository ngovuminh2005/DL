# Ghi Chú Cài Đặt & Kiểm Thử Vòng 5 (`EquiBAN v5` — Phiên Bản Cuối)

Cài đặt `EquiBAN v5` bám sát đặc tả cuối cùng [01_theorist_proposal.md](01_theorist_proposal.md) và thực thi đầy đủ **6 yêu cầu cài đặt bắt buộc** từ Phản biện Độc lập #9 ([02_critic_theory_review.md](02_critic_theory_review.md)). Toàn bộ mã nguồn baseline và các vòng trước (`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`, `equiban.py`, `equiban_v2.py`, `equiban_v3.py`, `equiban_v4.py`) được **giữ nguyên**; chỉ mở rộng tối thiểu `configs.py` và `main.py`.

---

## 1. Các Tệp Tạo Mới & Cập Nhật

- **Tạo mới**:
  - `equiban_v5.py`: cài đặt trọn bộ `frob_cap`, `capped_linear`, `_lin_cap`, `_seq_center2`, `EquiDrugGNNv5`, `EquiProteinESMv5`, `EquiPocketBANv5`, `EquiCalibratedHeadv5`, `EquiBANv5`, `build_purity_tables_v5`, `build_optimizer_v5`, và `EquiBANv5Trainer` (kế thừa hạ tầng `EquiBANv4Trainer`, nâng cấp trọng số độ thuần sàn `0.40`, đối sánh lề hữu hạn khớp gradient $`\mathcal{L}_{\text{con}}^{(5)}`$, làm mượt nhãn bảo toàn prior, và phạt phản thực bất đối xứng tách đạo hàm $`\mathcal{L}_{\text{null}}^{(5)}`$).
  - **2 tệp cấu hình YAML**:
    - `configs/EquiBAN_v5.yaml` (`random`: `BATCH_SIZE=64`, `WD=0.01`, `LABEL_SMOOTH=0.01`, `DA.TASK=false`, `DA.USE=false`).
    - `configs/EquiBAN_v5_cluster.yaml` (`cluster`: `BATCH_SIZE=32`, `WD=0.05`, `LABEL_SMOOTH=0.05`, `DA.TASK=true`, `DA.USE=false`).
    - Cả hai tệp khai báo tường minh toàn bộ siêu tham số Vòng 5: `LR=5e-5`, `EMA=0.996`, `WARMUP=3`, `CLIP=2.0`, `PURITY_WEIGHT=true`, `PURITY_FLOOR=0.40`, `CONTRA_LAMBDA=0.15`, `CONTRA_MARGIN=2.0`, `NULL_LAMBDA=0.35`, `TOKEN_DROP=0.10`, `OUT_DROP=0.15`, `DEC_DROP=0.20`, `R0=0.60`, `S_MAX=7.5`, `S_INIT=5.5`, `WGAM_LO=2.0`, `WGAM_HI=4.0`, `WGAM_INIT=2.5`, `SITE_TAU=2.5`, `CONV_CAP=16.80`, `ALPHA_INIT=0.35`, `ALPHA_MAX=0.55`, `GAMMA_REF=0.33`.
- **Cập nhật tối thiểu**:
  - `configs.py`: thêm `3` khóa riêng cho `EquiBAN_v5` (`GAMMA_REF=0.33`, `PURITY_FLOOR=0.40`, `CONTRA_MARGIN=2.0`); các vòng `v1`–`v4` bỏ qua hoàn toàn.
  - `main.py`: nối nhánh `is_v5 = (cfg.METHOD == 'EquiBAN_v5')`, tái sử dụng dataset/collate `v2` và kích hoạt `ContrastPairedSampler` cho `is_v5`, gắn `build_optimizer_v5`, `build_purity_tables_v5(..., floor=cfg.EQUIBAN.PURITY_FLOOR)`, và `EquiBANv5Trainer`.

---

## 2. Ngân Sách Tham Số & Nhóm Optimizer (`0` BatchNorm, `0` Buffer)

| Mô-đun (`EquiBANv5`) | Số tham số | Tỉ trọng | Ghi chú kiến trúc |
|---|---:|---:|---|
| `EquiDrugGNNv5` | `309,928` | `29.51%` | Kế thừa `EquiDrugGNNv2` (`309,800`), chặn chuẩn Frobenius mọi lớp tuyến tính (`8.1650` / `12.2474`) + neo `0-hop` tiền chuẩn hóa `ln_no_aff` với `raw_g_loc` (`128`, $`\alpha_d \in (0, 0.75)`$, $`\alpha_d^{(0)}=0.45`$, `WD=0`) |
| `EquiProteinESMv5` | `309,696` | `29.49%` | Kế thừa `EquiProteinESMv4` (`FrozenTableRef`, dropout toàn residue `[B, L, 1]`, `w_anc` trực giao chuẩn hóa hàng `WD=0`, 3 tầng Pre-LN Dilated Conv1d chặn `conv_cap=16.80`) + neo dư tiền chuẩn hóa `ln_no_aff` với $`\alpha \in (0, 0.55)`$, $`\alpha^{(0)}=0.35`$ |
| `EquiPocketBANv5` | `266,616` | `25.39%` | 4 chiếu không bias `W_q, W_k, W_u, W_v` chặn $`C_{\text{ban}}=28.2843`$; cầu mềm `soft_ball(c=8.0)`; căn giữa chuỗi 2 lượt `fp32` cho cả `k_check` và `v_check`; đo lường túi theo head `site_fc1(128->32)` + `site_ln(32)` + `site_fc2(32->8)` (`site_tau=2.5`, `WD=0`); bể Langmuir $`\beta_h\mu_h`$ |
| `EquiCalibratedHeadv5` | `163,971` | `15.61%` | Kế thừa `EquiCalibratedHeadv4` (MLP không bias chặn Frobenius `fc1`/`fc2`, quả cầu mở `r_0=0.60`, $`s^{(0)}=5.5`$, $`w_\gamma^{(0)}=2.5`$), đồng bộ `GAMMA_REF=0.33` dạng float thuần (`0` buffer) |
| **Tổng cộng** | **`1,050,211`** | **`100.00%`** | **≤ 1.08M (dư `29,789`), `0` `BatchNorm`, `0` registered buffer** |

Phân chia chính xác **2 nhóm `AdamW`** trong `build_optimizer_v5` tại tốc độ học đồng nhất **`1x LR = 5e-5`**:

| Nhóm Optimizer | Số tham số | Số tensor | LR | Weight Decay | Thành phần |
|---|---:|---:|---:|---:|---|
| Nhóm 1 (ma trận trọng số) | `976,896` | `25` | `5e-5` | `WD` (`0.01` / `0.05`) | Mọi ma trận `ndim >= 2` không thuộc `NO_DECAY_KEYS_V5` |
| Nhóm 2 (không suy giảm chuẩn) | `73,315` | `60` | `5e-5` | `0.0` | `LayerNorm`, bias, `dist_bias`, `g_bond`, `bond_bias`, **`w_anc`** (`61,440`), **`site_fc1.weight`** (`4,096`), **`site_fc2.weight`** (`256`), **`raw_g_loc`** (`128`), **`raw_alpha`** (`128`), `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_w_gam`, `raw_b0` |
| **Tổng cộng** | **`1,050,211`** | **`85`** | — | — | Khớp chính xác 976,896 + 73,315 = 1,050,211 |

---

## 3. Xác Nhận Thực Thi Đủ 6 Yêu Cầu Cài Đặt Bắt Buộc (Phản Biện Độc Lập #9)

| # | Yêu cầu bắt buộc (Phản biện #9) | Xác nhận triển khai trong mã nguồn |
|---|---|---|
| **1** | `EquiDrugGNNv5` kế thừa trực tiếp `EquiDrugGNNv2`, chặn Frobenius `inp` + đủ 5 lớp tuyến tính trong mỗi `EquiBlockV2`, giữ đủ `ffn[2]` & `ffn[4]`, có `@property g_loc -> alpha_d` | `equiban_v5.py`: `class EquiDrugGNNv5(EquiDrugGNNv2)` dùng `capped_linear` cho `inp`, `W_bond`, `qkv`, `proj`, `ffn[0]`, `ffn[3]`; giữ nguyên `blk.ffn[2](blk.ffn[1](...))` và `blk.ffn[4](...)`; khai báo `@property def g_loc(self): return self.alpha_d`. |
| **2** | Tính `last_pi_eff_frac` tường minh trên tensor 3 chiều `[B, H, L]` | `EquiPocketBANv5.interact`: tính `ent_pi = -torch.where(pmask[:, None, :], pi_p * log_pi, 0).sum(-1)` và `self.last_pi_eff_frac = (ent_pi.exp() / L_b[:, None]).mean(dim=-1)`. |
| **3** | Đồng bộ sàn độ thuần `0.40` ở cả bảng tra cứu lẫn `_weights` của trainer | `build_purity_tables_v5(..., floor=0.40)` và `EquiBANv5Trainer._weights` cùng dùng `PURITY_FLOOR=0.40` (`0.40 + 0.60 * sqrt(...)`), bảo toàn chính xác $`\mathbb{E}[w \mid y=1] = \mathbb{E}[w \mid y=0] = 1.0000`$. |
| **4** | Khóa `c_ban=28.28427125`, `soft_ball(c=8.0)`, căn giữa 2 lượt `fp32` cho cả `k_check`/`v_check`, và hoán vị đồng bộ `(k[pi], vc[pi], log_pi[pi], pmask[pi])` | `EquiPocketBANv5.project` áp `frob_cap(..., self.c_ban)`, `soft_ball(..., 8.0)`, và `_seq_center2` cho cả `k_tilde`/`v_tilde`; `_null_loss_v5` và `_perm_probe` kế thừa đều hoán vị đồng bộ `(k[pi], vc[pi], log_pi[pi], pmask[pi])`. |
| **5** | Kích hoạt `ContrastPairedSampler` cho `is_v5` trong `main.py` | `main.py`: điều kiện mở rộng thành `if (is_v3 or is_v4 or is_v5) and cfg.EQUIBAN.CONTRA_LAMBDA > 0.0 and not cfg.DA.USE:`. |
| **6** | Khai báo tường minh toàn bộ 8 siêu tham số v5 trong các tệp YAML | `configs/EquiBAN_v5.yaml` & `configs/EquiBAN_v5_cluster.yaml` đều ghi tường minh `EMA`, `SITE_TAU`, `CONV_CAP`, `ALPHA_MAX`, `ALPHA_INIT`, `CONTRA_LAMBDA`, `NULL_LAMBDA`, `GAMMA_REF` (cùng `PURITY_FLOOR`, `CONTRA_MARGIN`). |

---

## 4. Kiểm Định Vật Lý Bước 0 (Batch Thật `BindingDB`) & Smoke Test 1 Epoch

| Hạng mục kiểm định | Kết quả đo được | Mốc lý thuyết / Đánh giá |
|---|---|---|
| Chuẩn Frobenius khởi tạo vs Trần chặn (4 nhóm lớp) | `6.5 < 8.165` (`Drug d_out=128`), `9.8 < 12.247` (`Drug qkv`), `16.0 < 16.80` (`Prot Conv1d`), `22.6 < 28.284` (`BAN W_q/k/u/v`) | **0 cắt cụt Bước 0** — mọi lớp nằm gọn dưới trần Frobenius |
| Chuẩn cầu mềm `soft_ball(c=8.0)` & tác động căn giữa chuỗi | $`\lVert\tilde{\mathbf{q}}\rVert_2 = \lVert\tilde{\mathbf{u}}\rVert_2 = \mathbf{0.94}`$; $`\lVert\check{\mathbf{k}}\rVert_2 = \mathbf{0.70}`$ (giảm từ `0.94` trước căn giữa) | Xác nhận **loại bỏ trực tiếp thành phần nền chung ESM-2** dọc chuỗi |
| Sai số dư căn giữa 2 lượt `fp32` (`k_check` / `v_check`) | `2.6e-6` / `2.9e-6` | Đạt — triệt tiêu trung bình nội chuỗi tới mức chính xác `fp32` |
| Độ chiếm dụng Langmuir Bước 0 (batch thật vs tổng hợp) | Batch thật $`\bar{\gamma}^{(0)} = \mathbf{0.321}`$; tổng hợp $`\gamma_h^{(0)} \in [\mathbf{0.296}, \mathbf{0.442}]`$ (TB **`0.377`**) | Khớp sát `GAMMA_REF = 0.33`; 8/8 head hoạt động tuyến tính |
| Hình học neo kép & tham số đầu ra Bước 0 | `anchor_cos = 0.944`, `esm_drift_cos = 1.0000`, `alpha = 0.35`, `alpha_d = 0.45`, `w_gam = 2.5`, `s = 5.5`, `r_0 = 0.60` | Đạt — khớp đúng đặc tả Vòng 5 |
| Bảo toàn prior trọng số độ thuần (`PURITY_FLOOR = 0.40`) | $`\mathbb{E}[w \mid y=1] = \mathbf{1.0000}`$, $`\mathbb{E}[w \mid y=0] = \mathbf{1.0000}`$ | Đạt — không làm lệch cân bằng lớp huấn luyện |
| Độc lập đạo hàm $`\mathcal{L}_{\text{null}}^{(5)}`$ & tính hữu hạn gradient | Gradient của $`\mathcal{L}_{\text{null}}^{(5)}`$ lên `head.w` bằng **`None` (`0` tuyệt đối)**; 100% tham số có gradient hữu hạn dưới cả `3` thành phần mất mát | Đạt — xác nhận tách đạo hàm $`\hat{\mathbf{w}}_{\text{det}}`$ chính xác |
| Smoke test 1 epoch end-to-end (`BindingDB cluster`) | `AUROC = 0.595`, `0` `NaN`/`Inf`; `metrics_extended.json` xác nhận đủ `n_params=1050211`, `best_drug_shuf_auroc`, `best_pure_int_gain`, `best_pi_eff_frac`, `best_L_eff_frac`, `best_esm_drift_cos` | Đạt — sẵn sàng cho loạt chạy thực nghiệm chính thức Vòng 5 |
