# Ghi Chú Cài Đặt & Kiểm Thử Vòng 2 (`EquiBAN v2`)

Cài đặt bám sát đặc tả lý thuyết [01_theorist_proposal.md](01_theorist_proposal.md) cùng trọn bộ 6 điểm chỉnh sửa `+0` tham số từ [02_critic_theory_review.md](02_critic_theory_review.md), **giữ nguyên hoàn toàn các tệp baseline gốc (`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`) và toàn bộ mã Vòng 1 (`equiban.py`)**.

## 1. Các Tệp Tạo Mới & Cập Nhật

- **Tạo mới**:
  - `equiban_v2.py`: `EquiV2DrugBatch`, `EquiV2DTIDataset` (`smiles_map` tất định & `build_train_pos_keys` chỉ trên tập train positive), `equiban_v2_collate`, `EquiBlockV2` (`qkv(128->288)` bất đối xứng $4\times 24$ + `proj(96->128)`), `EquiDrugGNNv2`, `GrandCanonicalBANv2` ($H=8$, $L_0=400$, $m_0=4$, căn giữa protein có mặt nạ, bỏ `LayerNorm` đầu ra), `UnitBallClassifier` (không bias bảo toàn $\mathbf{z}(\mathbf{0})=\mathbf{0}$, chặn chuẩn Frobenius không buffer $c_1=33.94, c_2=16.97$, $r_0=0.35$, $b_0$ chặn quanh $\operatorname{logit}(\bar{y}_{\text{train}})$), `EquiBANv2`, `build_optimizer_v2`, `random_derangement`, và `EquiBANv2Trainer` (tích hợp Non-Cognate Null Grounding với warmup 3 epoch + probe hoán vị trực tiếp trên GPU).
  - 6 tệp cấu hình YAML:
    - `configs/EquiBAN_v2.yaml` & `configs/EquiBAN_v2_cluster.yaml`: cấu hình đầy đủ (`LAMBDA_NULL=0.5`, `GAMMA0=0.12`, `LABEL_SMOOTH=0.0`, `WD=0.01/0.05`).
    - `configs/EquiBAN_v2_no_null.yaml` & `configs/EquiBAN_v2_no_null_cluster.yaml`: ablation B1 tắt Null Grounding (`LAMBDA_NULL=0.0`).
    - `configs/EquiBAN_v2_core.yaml` & `configs/EquiBAN_v2_core_cluster.yaml`: ablation B2 thay encoder thuốc bằng `DrugGCNLN` (`DRUG_ARCH="gcn_ln"`).
- **Cập nhật tối thiểu**:
  - `configs.py`: bổ sung `_C.EQUIBAN.LAMBDA_NULL` và `_C.EQUIBAN.GAMMA0`, giữ nguyên mặc định cho `DrugBAN`, `HaTinh`, và `EquiBAN`.
  - `main.py`: nối nhánh `cfg.METHOD == "EquiBAN_v2"` (gắn `set_prior` từ tỷ lệ nhãn dương tập train, tạo `train_pos_keys`, dùng `build_optimizer_v2` và `EquiBANv2Trainer`), không thay đổi bất kỳ nhánh nào khác.

## 2. Ngân Sách Tham Số & Nhóm Optimizer (`0` BatchNorm, `0` Buffer)

| Mô-đun (`EquiBAN_v2` Full) | Số tham số | Ghi chú kiến trúc |
|---|---:|---|
| `EquiDrugGNNv2` | `309,800` | 3 khối Pre-LN (4-bond MPNN + chú ý trắc địa bất đối xứng $4\times 24$ + FFN) |
| `EquiProteinESM` | `309,696` | Tái sử dụng từ `equiban.py`, bảng ESM đóng băng không nhân bản |
| `GrandCanonicalBANv2` | `262,160` | $H=8, d_h=64$, $L_0=400$, $m_0=4$, `raw_beta`/`raw_mu` ($16$ vô hướng) |
| `UnitBallClassifier` | `163,970` | MLP không bias `512->256->128`, quả cầu mở $\mathbb{B}^{128}(1)$, `s`, `b_0` |
| **Tổng cộng** | **`1,045,626`** | **$\le 1.08\text{M}$, `0` BatchNorm, `0` buffer** |

Phân chia 3 nhóm tham số trong `build_optimizer_v2` (`AdamW`):

| Nhóm Optimizer | Số tham số | LR | Weight Decay | Thành phần |
|---|---:|---:|---:|---|
| Nhóm 1 (ma trận trọng số) | `1,038,336` | `1x LR` | `WD` (`0.01` / `0.05`) | Các ma trận trọng số 2D (trừ bias/gate) |
| Nhóm 2 (không suy giảm chuẩn) | `7,274` | `1x LR` | `0.0` | `LayerNorm`, bias, `dist_bias`, `g_bond`, `bond_bias`, `w`, `raw_s`, `raw_b0` |
| Nhóm 3 (nhiệt động lực học) | `16` | `10x LR` | `0.0` | Chỉ `raw_beta` (8) và `raw_mu` (8) |
| **Tổng cộng** | **`1,045,626`** | — | — | Khớp tuyệt đối $1{,}038{,}336 + 7{,}274 + 16 = 1{,}045{,}626$ |

## 3. Kiểm Định Epoch 0 & Smoke Test 1 Epoch (Đạt Chuẩn)

- **8 head đều sống ở Epoch 0**: khởi tạo $\beta_h \in [5, 10]$ và $\mu_h \in [0.15, 0.30]$ cho độ chiếm dụng $\theta_h \in [0.131, 0.414]$ trên cả 8 head, tránh hoàn toàn hiện tượng tắt sớm head.
- **Căn giữa chuỗi protein có mặt nạ chính xác**: sai số tổng trên phần tử thật $\max \vert\sum_j \check{\mathbf{v}}_j\vert = 3.8\times 10^{-6}$, không rò rỉ padding.
- **Khởi tạo đầu phân loại quả cầu mở đúng đặc tả**: $s(0) = 6.0$, $b_0(0) = \operatorname{logit}(\bar{y}_{\text{train}})$, chuẩn đầu vào nằm gọn trong quả cầu mở ($\Vert\tilde{\mathbf{z}}\Vert_2 \approx 0.103 < 1$).
- **Hoán vị derangement không điểm bất động**: `random_derangement` tạo chu trình đơn không có $i = \pi(i)$, kết hợp mặt nạ loại va chạm `did`, `pid` và các cặp dương tập train (`train_pos_keys`) với độ phức tạp $\mathcal{O}(B)$.
- **Ổn định số học & smoke test 1 epoch**: `0` giá trị `NaN`/`Inf` qua forward + backward; chạy trọn vẹn vòng lặp train/val/test, ghi đầy đủ `metrics_extended.json` và `test_diagnostics.npz`.
- **Probe hoán vị trực tiếp trên GPU**: tích hợp sẵn `_probe` trên bộ kiểm thử (`best_model` và `ep100`), xuất trực tiếp `drug_shuf_auroc`, `prot_shuf_auroc`, `pure_int_gain`, và `cf_z_norm_mean` vào `metrics_extended.json`.
