# HaTinh – cải tiến tăng dần trên DrugBAN (PyTorch thuần, không DGL)

Báo cáo checkpoint 1. Trạng thái: ver1.0 → ver1.6 và **ver2.0 (ESM-2)** đã chạy xong ở nhiều setting; **chủ yếu 1 seed** (xem mục 7).

## 1. Quy ước thực nghiệm (bám sát setting gốc của DrugBAN)
- Setting gốc, **giữ nguyên cho mọi version**: Adam/AdamW **lr đỉnh 5e-5, 100 epoch**, batch 64 (cross-domain: batch 32 như `DrugBAN_Non_DA.yaml`); chọn epoch có AUROC val cao nhất rồi báo cáo trên test (đúng như paper).
  - Paper chỉ nêu: Adam, lr 5e-5, batch 64, tối đa 100 epoch. Không nêu scheduler, weight decay, dropout, patience; repo gốc không có scheduler.
- Một thay đổi được giữ khi AUROC **val** tăng; test chỉ để báo cáo.
- Cross-domain (split `cluster`): như code gốc, tập val chính là tập test target, nên "AUROC val" và "AUROC test" của setting này trùng nhau và chọn epoch dựa trên chính nó (cách làm của baseline, không riêng của HaTinh).
- Phần cứng: L4 (ver1.0–1.5), A100 40 GB (mọi run còn lại, gồm các baseline tái hiện). Seed 42 trừ khi ghi khác. Log: wandb project `HaTinh`; log/kết quả trong `logs/`, `result/` của repo.

## 2. Số liệu baseline
**Paper** (arXiv 2208.02194 v2, Table 1 và Table 2, trung bình ± std 5 seed):

| Setting | AUROC | AUPRC | Acc |
|---|---|---|---|
| BioSNAP random – DrugBAN | 0.903±0.005 | 0.902±0.004 | 0.834±0.008 |
| BindingDB random – DrugBAN | 0.960±0.001 | 0.948±0.002 | 0.904±0.004 |
| BioSNAP cluster (cross-domain, không DA) – DrugBAN | 0.654±0.023 | – | – |
| BindingDB cluster (cross-domain, không DA) – DrugBAN | 0.575±0.025 | – | – |

**Bản tái hiện của tôi (PyTorch thuần, đúng cấu hình gốc, seed 42):**

| Setting | AUROC | AUPRC | Acc | Ghi chú |
|---|---|---|---|---|
| BioSNAP random | 0.9091 | 0.9126 | 0.8389 | val 0.9072 @89 |
| BindingDB random | **0.9631** | 0.9517 | 0.9065 | val 0.9631 @81. **Tái hiện được con số 96% của paper** |
| BioSNAP cluster (DrugBAN_Non_DA) | 0.6369 | 0.6330 | 0.5766 | best epoch = 1; paper 0.654±0.023 |

Con số "96%" của paper là **AUROC trên BindingDB split random**. BioSNAP chỉ ~0.90 và cross-domain chỉ 0.58–0.65, nên chạy nhầm dataset/split sẽ không ra 96%.

## 3. Kết quả HaTinh
### 3.1 BioSNAP random (100 epoch, seed 42)
| Version | Thay đổi so với bản trước | AUROC val | **AUROC test** | AUPRC | Acc | Sens | Spec |
|---|---|---|---|---|---|---|---|
| DrugBAN (tái hiện) | – | 0.9072 | 0.9091 | 0.9126 | 0.8389 | – | – |
| ver1.0 | padding động + mask, sửa layout protein | 0.9160 | 0.9091 | 0.9087 | 0.8491 | 0.8477 | 0.8504 |
| ver1.1 | AdamW + warmup/cosine + clip + EMA | 0.9119 | 0.9133 | 0.9151 | 0.8491 | 0.8608 | 0.8373 |
| ver1.2 | + loss xếp hạng cặp | 0.9184 | 0.9146 | 0.9167 | 0.8433 | 0.8164 | 0.8701 |
| ver1.3 | + tăng cường dữ liệu | 0.9223 | 0.9210 | 0.9214 | 0.8565 | 0.8568 | 0.8563 |
| ver1.4 | ver1.3 + GCN theo loại liên kết | 0.9263 | 0.9210 | 0.9188 | 0.8513 | 0.8251 | 0.8774 |
| ver1.5 | ver1.3 + CNN protein residual | 0.9238 | 0.9186 | 0.9233 | 0.8520 | 0.8477 | 0.8563 |
| ver1.6 | ver1.3 + R-GCN + CNN residual | 0.9280 | 0.9246 | 0.9246 | 0.8613 | – | – |
| **ver2.0** | ver1.3 nhưng protein = **embedding ESM-2 (35M) đóng băng** | **0.9300** | **0.9288** | 0.9272 | 0.8667 | – | – |
| ver2.0, seed 1 | (như trên) | 0.9342 | 0.9332 | 0.9332 | 0.8771 | – | – |

ver1.0 gần như trùng baseline tái hiện (0.9091 so với 0.9091), tức là phần "nền" không đổi chất lượng; mọi cải thiện đến từ các bước sau. So với baseline tái hiện cùng seed: ver1.3 +0.012, ver1.6 +0.016, **ver2.0 +0.020 (+0.024 ở seed 1)** AUROC.

### 3.2 Cross-domain BioSNAP cluster (không DA, batch 32, 100 epoch, seed 42)
| Phương pháp | AUROC | AUPRC | Acc |
|---|---|---|---|
| DrugBAN (paper) | 0.654±0.023 | – | – |
| DrugBAN (tái hiện) | 0.6369 | 0.6330 | 0.5766 |
| **HaTinh ver2.0** | **0.7895** (best epoch 49) | 0.7920 | 0.7089 |

Đây là nơi ESM-2 cho cải thiện lớn nhất (**+0.15 AUROC**): protein ở tập target là protein mới, nên biểu diễn tiền huấn luyện giúp tổng quát hóa.

### 3.3 Cross-domain BindingDB cluster (không DA, seed 42) – baseline lấy từ paper (0.575±0.025), không chạy lại
| Phương pháp | AUROC | AUPRC | Acc |
|---|---|---|---|
| ver2.0 | 0.6664 (best epoch 10) | 0.5947 | 0.5835 (test loss 0.7975) |
| ver2.1 = ver2.0 + R-GCN theo loại liên kết | 0.6229 (epoch 9) | 0.5518 | 0.5138 (test loss 0.7993) |
| ver2.2 = ver2.0 + ESM-2 150M (thay 35M) | 0.6306 (epoch 5) | 0.5510 | 0.5289 (test loss 0.8031) |
| ver2.0 + ESM_AUG 0.3 (che 30% embedding) | 0.6583 (epoch 9) | 0.5897 | 0.5475 (test loss 0.8677) |
| ver2.0 + weight decay 0.05 (thay 0.01) | 0.6500 (epoch 5) | 0.5690 | 0.5666 (test loss 0.7449) |

ver2.0 gốc (wd 0.01) có AUROC cao nhất (**0.6664**). Với wd 0.05, test loss thấp hơn (0.7449 so với 0.7975) nhưng AUROC/AUPRC thấp hơn.

Ghi chú:
- Tất cả biến thể đều dùng cùng setting (cluster, batch 32, lr 5e-5, 100 epoch, seed 42, chọn epoch theo AUROC val = target test).
- AUROC tăng khoảng +0.09 so với paper (0.575), ít hơn BioSNAP cluster (+0.15). AUROC theo epoch giảm sau epoch 10 (0.6663 → 0.6033 ở epoch 100); các biến thể còn lại đạt best rất sớm (epoch 5–10), tức mô hình overfit rất nhanh trên tập source.
- Không biến thể nào (R-GCN, ESM-2 lớn hơn, augmentation mạnh hơn, wd lớn hơn) vượt ver2.0 gốc về AUROC; trên BindingDB cluster, R-GCN và ESM-2 150M còn làm giảm 0.03–0.04. Chênh lệch giữa các biến thể có thể nằm trong nhiễu của 1 seed, nên chỉ kết luận được là chưa có cải thiện.

### 3.4 BindingDB random (in-domain, 100 epoch, seed 42)
| Phương pháp | AUROC val | AUROC test | AUPRC | Acc | Test loss |
|---|---|---|---|---|---|
| DrugBAN (tái hiện) | 0.9631 (epoch 81) | 0.9631 | 0.9517 | 0.9065 | – |
| HaTinh ver2.0 | 0.9664 (epoch 63) | **0.9631** | 0.9519 | 0.9093 | 0.3437 |

Kết quả: ver2.0 **ngang baseline** trên BindingDB random (AUROC test 0.9631 so với 0.9631; AUPRC 0.9519 so với 0.9517; Acc +0.003). Khác với BioSNAP random (+0.020), ESM-2 không cải thiện ở đây vì baseline đã gần trần (0.96) và protein ở tập test phần lớn đã xuất hiện trong train.

Acc/Sens/Spec dùng ngưỡng F1 tốt nhất chọn **trên tập test** (đúng như code và paper gốc), nên hơi lạc quan ở cả baseline lẫn HaTinh. AUROC/AUPRC không bị ảnh hưởng.

## 4. Mô tả từng version
- **ver1.0 – nền.** Mỗi batch chỉ pad đến phân tử/protein dài nhất trong batch (thay vì 290 nút / 1200 residue); BatchNorm và bilinear attention bỏ qua phần pad. **Sửa một điểm lạ trong code gốc:** `ProteinCNN` dùng `v.view(B, L, C)` trên tensor `[B, C, L]` (thay vì `transpose`), làm lẫn kênh và vị trí. 1,07 triệu tham số.
- **ver1.1 – công thức huấn luyện.** AdamW (wd 0.01), warmup 3 epoch rồi cosine về 0 (lr đỉnh vẫn 5e-5), cắt gradient ở 5, EMA trọng số 0.999.
- **ver1.2 – loss.** BCE + 0.5 × loss logistic xếp hạng giữa mọi cặp dương/âm trong batch (xấp xỉ trơn của 1 − AUROC); chỉ áp dụng khi đầu ra 1 lớp.
- **ver1.3 – dữ liệu.** Khi train: che ngẫu nhiên 10% residue protein và xóa đặc trưng 10% nguyên tử. Chống overfit (mục 5).
- **ver1.4 / ver1.5 / ver1.6 – kiến trúc.** R-GCN 5 kênh (self/đơn/đôi/ba/thơm); CNN protein dilated residual (trường nhìn 29 thay vì 16: 3 conv kernel 3, 6, 9 không padding cho 1+2+5+8 = 16); ver1.6 = cả hai.
- **ver2.0 – thay đổi lớn: tận dụng mô hình protein tiền huấn luyện.** Embedding từng residue từ **ESM-2 35M** (`esm2_t12_35M_UR50D`, 480 chiều) được tính sẵn một lần cho mọi protein duy nhất (≈35 giây cho 2.181 protein BioSNAP trên A100) và đóng băng; LayerNorm → chiếu 1×1 về 128 → CNN dilated residual → bilinear attention như cũ. Tăng cường: che 10% embedding residue khi train. 1,08 triệu tham số **huấn luyện được** (ESM không cập nhật). Cũng nhanh hơn: ≈13 giây/epoch trên A100 khi chạy riêng.

## 5. Phát hiện
- **Val loss tăng là overfit thật, không phải lỗi setting.** Ở ver1.0, val loss thấp nhất 0.411 (epoch 7) rồi tăng lên 0.76 ở epoch 100 trong khi AUROC val đi ngang ở 0.90–0.916 (train loss đã giảm còn 0.068 ở epoch 54). Mô hình quá tự tin về xác suất nhưng thứ hạng không xấu đi, nên chọn checkpoint theo AUROC (như paper) là hợp lý. Tăng cường dữ liệu (ver1.3) là bước giúp rõ nhất trong nhóm ver1.x.
- **Bước nhảy lớn nhất đến từ protein**, không phải từ kiến trúc phía thuốc hay loss: ver2.0 (+0.020 AUROC trên BioSNAP random) và đặc biệt cross-domain (+0.15 BioSNAP, +0.09 BindingDB so với số paper). Lợi ích **không đồng đều**: trên BindingDB random ver2.0 chỉ ngang baseline (0.9631 = 0.9631).
- Trên BindingDB cluster, các biến thể thêm vào ver2.0 (R-GCN 0.6229, ESM-2 150M 0.6306, ESM_AUG 0.3 0.6583, wd 0.05 0.6500) đều không vượt ver2.0 gốc (0.6664); best epoch đều rất sớm (5–10) rồi overfit.
- Việc phát sinh trong quá trình chạy: một lượt chạy ver1.3 bị tôi giết nhầm ở epoch 47 và phải chạy lại (lượt trước đạt val 0.9222 ở epoch 47, lượt chạy lại 0.9223, tức tái lập tốt); hai lượt thử lr 2e-4 / 40 epoch (không đúng setting gốc) đã bị loại, log ở `logs/_explore_*`.

## 6. Việc đã bỏ có chủ ý
- Không chạy lại baseline cho từng setting (theo yêu cầu tiết kiệm thời gian). Baseline BindingDB cluster dùng số của paper; một lượt baseline BindingDB cluster đã bị dừng giữa chừng (`logs/_partial_*`).
- Không chạy Human random cho HaTinh: baseline đã ~0.99, dư địa rất nhỏ. (BindingDB random đã chạy, mục 3.4: ngang baseline.)
- Không chạy Human cold: paper chỉ có biểu đồ, không có số cụ thể để so.
- Không chạy nhiều seed (ưu tiên nhiều setting cho báo cáo checkpoint 1).

## 7. Giới hạn (đọc trước khi trích dẫn)
1. Phần lớn chỉ 1 seed; các biến thể BindingDB cluster chênh nhau 0.01–0.04, chưa đủ để kết luận thứ hạng giữa chúng (ver2.0 BioSNAP random có 2 seed: 0.9288, 0.9332). Chênh lệch giữa các version ver1.x liền kề (≤0.005) nằm trong mức nhiễu 1 seed; các chênh lệch lớn (ver2.0 so với baseline, đặc biệt cross-domain) vượt xa mức này.
2. Cross-domain: tập chọn epoch trùng tập báo cáo (theo code gốc), nên số tuyệt đối hơi lạc quan; cùng quy trình cho cả hai phương pháp.
3. ESM-2 tiền huấn luyện trên UniRef50; chưa kiểm tra mức trùng lặp giữa protein của UniRef50 và tập test (protein trong BindingDB/BioSNAP khả năng cao có trong UniRef50). Đây là thông tin protein *không có nhãn tương tác*, nhưng cần ghi nhận khi so với baseline không dùng tiền huấn luyện.
4. ver1.1 đơn lẻ làm giảm AUROC val (−0.004) và theo quy ước lẽ ra bị loại; giữ vì các version sau xây trên nó, chưa có thí nghiệm tách riêng.
5. Chưa dùng DA (CDAN) cho HaTinh; baseline DA của paper là 0.604 (BindingDB) / 0.684 (BioSNAP), vẫn thấp hơn ver2.0 không DA trên BioSNAP cluster (0.79).

## 8. Cách chạy lại
```
python main.py --cfg configs/HaTinh_v2.0.yaml --data biosnap --split random --seed 42 WANDB.PROJECT HaTinh
python main.py --cfg configs/HaTinh_v2.0_cluster.yaml --data bindingdb --split cluster --seed 42 WANDB.PROJECT HaTinh
```
Config: `configs/HaTinh_v1.0.yaml` … `v2.2_cluster.yaml` (mỗi file ghi rõ cờ `HATINH.*`). Code: `hatinh.py`, `esm_embed.py`, `featurizer.py`, `dataloader.py`, `main.py`. ver2.x cần `pip install transformers` và internet để tải ESM-2 lần đầu (cache ở `/content/cache`).
