# Ghi Chú Cài Đặt & Kiểm Thử Vòng 3 (`EquiBAN v3`)

Cài đặt `EquiBAN v3` bám sát đặc tả lý thuyết [01_theorist_proposal.md](01_theorist_proposal.md) và thực thi trọn vẹn **6 điểm sửa bắt buộc** từ Phản biện Độc lập #5 ([02_critic_theory_review.md](02_critic_theory_review.md)). Toàn bộ mã nguồn baseline và các vòng trước (**`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`, `equiban.py`, `equiban_v2.py`**) được **giữ nguyên**; chỉ cập nhật tối thiểu `configs.py` và `main.py`.

---

## 1. Các Tệp Tạo Mới & Cập Nhật

- **Tạo mới**:
  - `equiban_v3.py`: cài đặt đầy đủ `EquiProteinESMv3`, `TiedPocketBANv3`, `OccupancyGatedUnitBallHead`, `EquiBANv3`, bộ trọng số độ thuần bảo toàn prior (`compute_purity_weights`, `build_purity_tables`), bộ lấy mẫu đối sánh `ContrastPairedSampler`, `build_optimizer_v3`, và `EquiBANv3Trainer` (tích hợp purity-weighted BCE + same-entity contrast + $`\mathcal{L}_{\text{null}}^{(3)}`$ với warmup 3 epoch + xuất `metrics_extended.json` & `test_diagnostics.npz`).
  - **4 tệp cấu hình YAML**:
    - `configs/EquiBAN_v3.yaml` (`random`, $`B=64`$, `WD=0.01`) & `configs/EquiBAN_v3_cluster.yaml` (`cluster`, $`B=32`$, `WD=0.05`, `DA.TASK=true`, `DA.USE=false`): cấu hình đầy đủ (`PURITY_WEIGHT=true`, `CONTRA_LAMBDA=0.25`, `NULL_LAMBDA=0.50`, `LABEL_SMOOTH=0.0`, `LR=5e-5`).
    - `configs/EquiBAN_v3_v3a.yaml` & `configs/EquiBAN_v3_v3a_cluster.yaml`: biến thể ablation **V3-A** (tắt trọng số độ thuần & mất mát đối sánh: `PURITY_WEIGHT=false`, `CONTRA_LAMBDA=0.0`, giữ nguyên `NULL_LAMBDA=0.50` và dùng DataLoader xáo trộn tiêu chuẩn).
- **Cập nhật tối thiểu**:
  - `configs.py`: bổ sung nhóm khóa `_C.EQUIBAN.*` riêng cho `EquiBAN_v3` (`PROT_DROP`, `ALPHA_MAX`, `SITE_TAU`, `OUT_DROP`, `PURITY_WEIGHT`, `CONTRA_LAMBDA`, `CONTRA_TEMP`, `PAIR_FRAC`, `NULL_LAMBDA`, `NULL_GAM_VAR_W`); không ảnh hưởng các phương pháp cũ.
  - `main.py`: nối nhánh `cfg.METHOD == "EquiBAN_v3"` (tái sử dụng dataset/collate của `EquiBAN_v2`, gắn `ContrastPairedSampler` khi `CONTRA_LAMBDA > 0` và `not DA.USE`, thiết lập `set_prior`, `build_purity_tables`, `build_optimizer_v3`, và `EquiBANv3Trainer`).

---

## 2. Ngân Sách Tham Số & Nhóm Optimizer (`0` BatchNorm, `0` Buffer)

| Mô-đun (`EquiBANv3`) | Số tham số | Tỉ trọng | Ghi chú kiến trúc |
|---|---:|---:|---|
| `EquiDrugGNNv2` | `309,800` | `33.70%` | Tái sử dụng từ `equiban_v2.py` (3 khối Pre-LN: 4-bond MPNN + chú ý trắc địa 4 × 24) |
| `EquiProteinESMv3` | `309,696` | `33.69%` | Bảng ESM-2 đóng băng qua `FrozenTableRef`; `W_anc` không bias + khởi tạo trực giao; 3 khối residual giãn nở `(1, 2, 4)` |
| `TiedPocketBANv3` | `135,761` | `14.77%` | Đo lường túi gắn $`\pi^{\text{site}}`$ dùng chung ($`\tau_{\text{site}}=3.0`$); dạng song tuyến bất định `a_bilin`; bể Langmuir $`\mu_h \in (-0.5, 5.0)`$ |
| `OccupancyGatedUnitBallHead` | `163,971` | `17.84%` | MLP không bias `512->256->128` (chặn Frobenius $`c_1=33.94, c_2=16.97`$); quả cầu mở $`r_0=1.0`$; cổng gắn dương trơn $`g_\varepsilon`$ |
| **Tổng cộng** | **`919,228`** | **`100.00%`** | **≤ 1.08M, `0` `BatchNorm`, `0` registered buffer** |

Phân chia đúng **2 nhóm `AdamW`** trong `build_optimizer_v3` ở tốc độ học đồng nhất **`1x LR = 5e-5`**:

| Nhóm Optimizer | Số tham số | Số tensor | LR | Weight Decay | Thành phần |
|---|---:|---:|---:|---:|---|
| Nhóm 1 (ma trận trọng số) | `911,392` | `26` | `5e-5` | `WD` (`0.01` / `0.05`) | Các ma trận trọng số `ndim >= 2` (trừ nhóm ngoại lệ) |
| Nhóm 2 (không suy giảm chuẩn) | `7,836` | `55` | `5e-5` | `0.0` | `LayerNorm`, bias, `dist_bias`, `g_bond`, `bond_bias`, **`a_bilin`**, `raw_alpha`, `raw_beta`, `raw_mu`, `w`, `raw_s`, `raw_b0`, `raw_w_gam` |
| **Tổng cộng** | **`919,228`** | **`81`** | — | — | Khớp chính xác 911,392 + 7,836 = 919,228 |

---

## 3. Xác Nhận Thực Thi Trọn Vẹn 6 Điểm Sửa Bắt Buộc Từ Phản Biện #5

| # | Điểm sửa bắt buộc (Phản Biện Độc Lập #5) | Xác nhận trong `equiban_v3.py` |
|---|---|---|
| **#1** | Cổng gắn dương bất đối xứng trơn $`g_\varepsilon(\bar{\gamma}_b, c_b)`$ ($`\varepsilon=0.05`$), $`w_\gamma \in (0.5, 2.5)`$ ($`w_\gamma^{(0)}=1.5`$), tâm `0.48` | `OccupancyGatedUnitBallHead.forward`: tính $`\mathbf{u}_b`$ không qua cổng ($`r_0=1.0`$), $`c_b=\langle\hat{\mathbf{w}},\mathbf{u}_b\rangle`$, $`g_\varepsilon`$ và $`\ell_b = b_0 + w_\gamma(\bar{\gamma}_b - 0.48) + s\,g_\varepsilon`$. |
| **#2** | Áp $`\mathcal{L}_{\text{null}}^{(3)}`$ trực tiếp trên $`\mathbf{u}_{\text{cf}}`$ không qua cổng + $`+2.0\mathrm{Var}_{\mathcal{C}}(\bar{\gamma}_{\text{cf}})`$ | `EquiBANv3Trainer._null_loss`: dùng trực tiếp `u_cf`, `c_cf` từ `head()` và cộng `NULL_GAM_VAR_W * g_c.var(unbiased=False)` (`2.0`). |
| **#3** | Khởi tạo $`\mathbf{a}_h^{(0)}=(+\mathbf{1}_{32}, -\mathbf{1}_{32})`$ (`WD=0`), mở biên $`\mu_h \in (-0.5, 5.0)`$ ($`\mu_h^{(0)} \in [0.30, 0.90]`$), nâng $`\tau_{\text{site}}=3.0`$ | `TiedPocketBANv3.__init__` & `NO_DECAY_KEYS_V3`: thiết lập chính xác `a[:, 32:] = -1.0`, `a_bilin` vào nhóm no-decay, `MU_LO=-0.5, MU_HI=5.0`, `site_tau=3.0`. |
| **#4** | Căn giữa theo `dim=-1`, che mặt nạ sau phép cộng log-space, trả `(q_hat, u_hat, v_hat, log_pi)` và hoán vị đồng bộ `(v[pi], log_pi[pi], pmask[pi])` | `TiedPocketBANv3.project` & `interact`, `EquiBANv3Trainer._null_loss`: thực hiện chính xác post-sum masking và tráo đồng bộ cả `v[pi]`, `log_pi[pi]`, `pmask[pi]`. |
| **#5** | `W_anc` không bias (`-128` tham số) + khởi tạo trực giao `nn.init.orthogonal_` | `EquiProteinESMv3.__init__`: `Conv1d(480, 128, 1, bias=False)` + `orthogonal_`, `alpha(0)=0.20`, `ln_no_aff` cho cả hai nhánh neo và dư. |
| **#6** | Rải đều cặp trên $`K`$ batch (`ContrastPairedSampler`), `(w_b * bce_b).mean()` không tái chuẩn hóa theo batch, chuẩn hóa $`\mathcal{L}_{\text{contra}}`$ theo neo dương $`i^+`$ | `ContrastPairedSampler.__iter__`, `EquiBANv3Trainer._contrast_loss`, `train_epoch`: phân bổ đều $`M_{\text{avail}}`$ cặp qua đủ $`K`$ batch, quét toàn phần qua broadcast GPU `(pid, did, y)` và chia theo `cnt[valid]`. |

---

## 4. Kết Quả Kiểm Định Vật Lý Epoch 0, Sampler & Smoke Test

| Hạng mục kiểm định | Kết quả đo được | Đánh giá |
|---|---|---|
| Độ chiếm dụng tổng hợp $`\gamma_h^{(0)}`$ | [0.466, 0.496] (batch ESM thật: trung bình `0.37–0.44`, theo head `0.28–0.53`) | Đạt — 8/8 head hoạt động bình thường ở vùng tuyến tính |
| Bất biến độ dài chuỗi protein | $`\lvert\gamma(L=100) - \gamma(L=800)\rvert = 0.0017`$ | Đạt — triệt tiêu chính xác phụ thuộc $`L_b`$ |
| Đơn điệu đạo hàm theo $`\bar{\gamma}`$ | $`\min \partial\ell/\partial\bar{\gamma} = 1.354 \gt 0`$ | Đạt — không đảo dấu gradient mẫu âm |
| Logit âm ở vùng không gắn | $`\ell_{\text{neg}}(\bar{\gamma}=0.15, c=-0.6) = -4.47`$ | Đạt — phá vỡ hoàn toàn trần cũ `-1.42` |
| Chặn dương giả (*spurious positive*) | $`\ell_{\text{spurious}}(\bar{\gamma}=0.05, c=+0.85) = -0.75 \lt 0`$ | Đạt — bác bỏ tín hiệu mạnh không có độ chiếm dụng |
| Bảo toàn đa tạp neo ESM-2 | $`\alpha^{(0)} = 0.2000`$, cosin neo (`anchor_cos`) = 0.980 | Đạt — vượt xa ngưỡng hình học `0.857` |
| `ContrastPairedSampler` (`BindingDB cluster`, `14,928` dòng) | `4,077` cặp rời nhau khả dụng; dùng `1,864` cặp (`8/8` mỗi batch trên `233` batch tại $`B=64`$, độ lệch `spread = 0`), mỗi dòng duyệt ≤ 1 lần/epoch | Đạt — không cạn cặp cuối epoch, không lặp mẫu |
| Bảo toàn prior của trọng số độ thuần | $`\lvert\mathbb{E}[w] - 1\rvert = 0`$, $`\lvert\mathbb{E}[w y] - \mathbb{E}[y]\rvert = 5.6\times 10^{-17}`$ | Đạt — chính xác tới sai số dấu phẩy động `float64` |
| Smoke test 1 epoch (`BindingDB cluster`) | Hoàn thành end-to-end (`AUROC 0.621`, `0` `NaN`/`Inf`), xuất đầy đủ `metrics_extended.json` & `test_diagnostics.npz` | Đạt — sẵn sàng cho loạt thực nghiệm Vòng 3 |
