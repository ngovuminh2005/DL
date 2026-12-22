# Ghi Chú Cài Đặt & Kiểm Thử Vòng 1

Cài đặt bám sát 100% đặc tả [03_theorist_distilled_spec.md](03_theorist_distilled_spec.md), **không chỉnh sửa bất kỳ tệp baseline nào** (`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`).

## Các Tệp Tạo Mới / Cập Nhật

- **Tạo mới**:
  - `equiban.py`: `FrozenTableRef`, bộ trích xuất tô-pô đồ thị thuần (`build_graph_topology`: RWSE 6 chiều `k=2..7` + ma trận kề 4 loại liên kết + đường đi ngắn nhất BFS `0..9`), `EquiDTIDataset`, `equiban_collate`, `EquiDrugGNN`, `DrugGCNLN`, `EquiProteinESM`, `GrandCanonicalBAN` (`solvent_mode` `"length"` / `"const"`), `BANLN`, `HypersphericalClassifier`, `EquiBAN`, `EquiBANTrainer`.
  - `analyze_equiban.py`: Script vẽ biểu đồ 300-DPI cho `diag1_intensiveness_and_solvent_sink.png`, `diag2_calibration_and_stability_curves.png`, và `diag3_ablation_and_congeneric_cliffs.png`.
  - Cấu hình: `configs/EquiBAN.yaml`, `configs/EquiBAN_cluster.yaml`, `configs/EquiBAN_A1_ln_hyp.yaml`, `configs/EquiBAN_A2_core.yaml`, `configs/EquiBAN_A1_ln_hyp_cluster.yaml`, `configs/EquiBAN_A2_core_cluster.yaml`.
- **Cập nhật**:
  - `configs.py`: thêm khối tham số mặc định `_C.EQUIBAN`.
  - `main.py`: nối nhánh `cfg.METHOD == "EquiBAN"`, giữ nguyên hoàn toàn nhánh `DrugBAN` và `HaTinh`.

## Số Lượng Tham Số Đã Kiểm Chứng (`0` Tầng BatchNorm Ở Mọi Biến Thể)

| Biến thể | Tổng tham số | Drug | Protein | Attention | Classifier |
|---|---:|---:|---:|---:|---:|
| **A3 (`EquiBAN` Full)** | **1,047,978** | 507,872 | 309,696 | 131,080 | 99,330 |
| **A2 (`EquiBAN-Core`)** | **649,418** | 109,312 | 309,696 | 131,080 | 99,330 |
| **A1 (`+LN & Hyperspherical`)** | **718,534** | 109,312 | 309,696 | 200,196 | 99,330 |
| *Tham chiếu: DrugBAN* | *1,071,555* | — | — | — | — |
| *Tham chiếu: HaTinh v2.0* | *1,081,285* | — | — | — | — |

## Kết Quả Kiểm Thử Tiền Chạy (Đạt Chuẩn)

- **Bảng ESM không sao chép**: `copy.deepcopy(model)` giữ nguyên `FrozenTableRef.table.data_ptr()`, và `state_dict()` không chứa khóa `table`.
- **Ổn định số học**: `0` giá trị `NaN`/`Inf` qua cả forward + backward trên đủ 6 tổ hợp (`A1/A2/A3` × `solvent_mode` `"length"` / `"const"`).
- **Smoke test 1 epoch** (`configs/EquiBAN.yaml`, `biosnap/random`, `seed=42`): chạy hoàn tất sạch sẽ (Val AUROC `0.750`, Test AUROC `0.745`), ghi ra đầy đủ `metrics_extended.json` và `test_diagnostics.npz` (`169 KB`).
