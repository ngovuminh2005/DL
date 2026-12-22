# Research Rounds Master Tracker

**Goal**: Upgrade DrugBAN (Bai et al., *Nature Machine Intelligence* 2023) and the author's incremental HaTinh iterations (v1.0–v2.0) into a **Q1-level, theoretically clear, non-slop, non-incremental** framework that decisively outperforms BOTH DrugBAN and HaTinh v2.0 across ALL metrics (`AUROC`, `AUPRC`, `Accuracy`, `F1`, `Sensitivity`, `Specificity`, `Precision`, `Test Loss`) on seed `42`, supported by genuine mechanistic analysis.

## Reference Numbers (Seed 42, from `README.md` & `REPORT.md`)

| Benchmark | DrugBAN (repro / paper) | HaTinh v2.0 (seed 42) | Target to Beat |
|---|---|---|---|
| **BioSNAP random** | AUROC 0.9091, AUPRC 0.9126, Acc 0.8389, Loss 0.7399 | AUROC 0.9288, AUPRC 0.9272, Acc 0.8667, Loss 0.6264 | Beat BOTH on all metrics |
| **BindingDB random** | AUROC 0.9631, AUPRC 0.9517, Acc 0.9065 | AUROC 0.9631, AUPRC 0.9519, Acc 0.9093, Loss 0.3437 | Break 0.9631 ceiling & beat all metrics |
| **BioSNAP cluster** | Non-DA: 0.6369 / 0.6330 / 0.5766 / Loss 0.7069 (DA paper: 0.684) | AUROC 0.7895, AUPRC 0.7920, Acc 0.7089, Loss 1.1385 | Beat AUROC/AUPRC/Acc AND slash Loss << 0.70 |
| **BindingDB cluster** | Non-DA paper: 0.575±0.025 (DA paper: 0.604) | AUROC 0.6664 (ep 10→0.6033), AUPRC 0.5947, Acc 0.5835, Loss 0.7975 | Stop epoch-10 collapse, beat all metrics |

## Round Log

- **Round 1**:
  - [00_shortcut_and_behavior_interim.md](round_1/00_shortcut_and_behavior_interim.md) — **Báo cáo Tiếng Việt: Kiểm định Shortcut `feedback.png`, Audit 7 Checkpoint gốc (`DrugBAN` & `HaTinh v2.0` + hình `drugban_ht_shortcut_audit.png`), và Hành vi `EquiBAN A3`**
  - [01_theorist_proposal.md](round_1/01_theorist_proposal.md) — Initial Theorist proposal (`ThermoBAN`)
  - [01_theorist_proposal_v2_equiban.md](round_1/01_theorist_proposal_v2_equiban.md) — Streamlined Theorist draft (`EquiBAN`)
  - [02_critic_theory_review.md](round_1/02_critic_theory_review.md) — **Fresh Critic #1 Review (`ThermoBAN`): MAJOR REVISION**
  - [02b_critic_equiban_review.md](round_1/02b_critic_equiban_review.md) — **Fresh Critic #1 Addendum (`EquiBAN`): CONDITIONAL GO** (5 surgical fixes: constant $L_0 e^{\beta\mu}$ sink, first-order $\sqrt{d}$ readout, Solvent-Pole Lifting before LN, `LR=5e-5`, `≤ 1.08M` params)
  - [03_theorist_distilled_spec.md](round_1/03_theorist_distilled_spec.md) — **Final Distilled Round 1 Spec (`EquiBAN`, `1.048M` params, `LR=5e-5`, 0 BN, 1 loss)**
  - [04_claude_impl_notes.md](round_1/04_claude_impl_notes.md) — **Claude Code (`sonnet`) Implementation & Verification PASSED (`1,047,978` params, 0 BN)**
  - `05_experiments_and_analysis.md` — *In progress (Full 4-benchmark runs + ablations + PNG diagnostics)*
