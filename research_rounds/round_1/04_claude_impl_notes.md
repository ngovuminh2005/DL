# Round 1 Implementation Notes (Claude Code `sonnet`)

Implemented directly from [03_theorist_distilled_spec.md](03_theorist_distilled_spec.md) with zero modifications to baseline files (`featurizer.py`, `esm_embed.py`, `models.py`, `ban.py`, `hatinh.py`, `trainer.py`).

## Files Created / Modified
- **New**:
  - `equiban.py`: `FrozenTableRef`, pure-graph topology helper (`build_graph_topology`: 6-dim RWSE `k=2..7` + 4-bond adjacency + BFS shortest paths `0..9`), `EquiDTIDataset`, `equiban_collate`, `EquiDrugGNN`, `DrugGCNLN`, `EquiProteinESM`, `GrandCanonicalBAN` (`solvent_mode` `"length"` / `"const"`), `BANLN`, `HypersphericalClassifier`, `EquiBAN`, `EquiBANTrainer`.
  - `analyze_equiban.py`: 300-DPI publication plot generator for `diag1_intensiveness_and_solvent_sink.png`, `diag2_calibration_and_stability_curves.png`, and `diag3_ablation_and_congeneric_cliffs.png`.
  - Configs: `configs/EquiBAN.yaml`, `configs/EquiBAN_cluster.yaml`, `configs/EquiBAN_A1_ln_hyp.yaml`, `configs/EquiBAN_A2_core.yaml`, `configs/EquiBAN_A1_ln_hyp_cluster.yaml`, `configs/EquiBAN_A2_core_cluster.yaml`.
- **Modified**:
  - `configs.py`: added `_C.EQUIBAN` defaults.
  - `main.py`: added `cfg.METHOD == "EquiBAN"` wiring without altering DrugBAN or HaTinh paths.

## Verified Parameter Counts (`0` BatchNorm Modules Everywhere)
| Variant | Total Params | Drug | Protein | Attention | Classifier |
|---|---:|---:|---:|---:|---:|
| **A3 (`EquiBAN` Full)** | **1,047,978** | 507,872 | 309,696 | 131,080 | 99,330 |
| **A2 (`EquiBAN-Core`)** | **649,418** | 109,312 | 309,696 | 131,080 | 99,330 |
| **A1 (`+LN & Hyperspherical`)** | **718,534** | 109,312 | 309,696 | 200,196 | 99,330 |
| *Reference: DrugBAN* | *1,071,555* | — | — | — | — |
| *Reference: HaTinh v2.0* | *1,081,285* | — | — | — | — |

## Pre-Run Verification Passed
- **Zero-copy ESM table**: `copy.deepcopy(model)` preserves `FrozenTableRef.table.data_ptr()`, and `state_dict()` contains no `table` key.
- **Numerical stability**: Zero `NaN`/`Inf` in forward + backward across all 6 combinations (`A1/A2/A3` × `solvent_mode` `"length"` / `"const"`).
- **1-epoch H100 smoke test** (`configs/EquiBAN.yaml`, `biosnap/random`, `seed=42`): completed cleanly (Val AUROC `0.750`, Test AUROC `0.745`), writing valid `metrics_extended.json` and `test_diagnostics.npz` (`169 KB`).
