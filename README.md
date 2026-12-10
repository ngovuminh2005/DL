# HT (HaTinh): cải tiến DrugBAN cho dự đoán tương tác thuốc–protein

Bài toán: cho một phân tử thuốc (SMILES, biểu diễn thành graph) và một protein (chuỗi amino acid), dự đoán nhị phân có tương tác hay không.
Baseline là [DrugBAN](https://github.com/peizhenbai/DrugBAN) (Bai et al., *Nature Machine Intelligence* 2023), được viết lại bằng **PyTorch thuần** (không cần DGL), có seed cố định và log wandb.
HT là chuỗi cải tiến từng bước (v1.0 → v2.0) trên cùng thiết lập huấn luyện gốc: batch 64 (cross-domain: 32), lr 5e-5, 100 epoch, chọn epoch có AUROC validation cao nhất.

Chi tiết từng version và các hạn chế: xem [REPORT.md](REPORT.md).

## Kết quả

Tất cả số dưới đây là **test set**, một lần chạy (seed 42) nếu không ghi khác. Baseline "tái hiện" là code DrugBAN viết lại, chạy lại trong cùng môi trường.

### In-domain (split random)

| Dataset | Method | AUROC | AUPRC | Acc | Test loss |
|---|---|---|---|---|---|
| BioSNAP | DrugBAN (tái hiện) | 0.9091 | 0.9126 | 0.8389 | 0.7399 |
| BioSNAP | HT-v1.5 (dilated CNN) | 0.9186 | 0.9233 | 0.8520 | 0.5301 |
| BioSNAP | HT-v1.6 (R-GCN + dilated CNN) | 0.9246 | 0.9246 | 0.8613 | 0.5610 |
| BioSNAP | **HT-v2.0 (ESM-2)** | **0.9288** | **0.9272** | **0.8667** | 0.6264 |
| BioSNAP | HT-v2.0, lần chạy 2 (seed 1) | 0.9332 | 0.9332 | 0.8771 | 0.5240 |
| BindingDB | DrugBAN (tái hiện; paper báo cáo 0.960) | 0.9631 | 0.9517 | 0.9065 | – |
| BindingDB | HT-v2.0 | 0.9631 | 0.9519 | 0.9093 | 0.3437 |

Trên BindingDB random, HT-v2.0 **ngang** baseline (baseline đã gần trần). Cải thiện rõ ở BioSNAP.

### Cross-domain (split cluster: thuốc và protein ở test set đều chưa thấy)

| Dataset | Method | AUROC | AUPRC | Acc | Test loss |
|---|---|---|---|---|---|
| BioSNAP | DrugBAN (tái hiện; paper 0.654 ± 0.023) | 0.6369 | 0.6330 | 0.5766 | 0.7069 |
| BioSNAP | **HT-v2.0** | **0.7895** | **0.7920** | **0.7089** | 1.1385 |
| BindingDB | DrugBAN (số của paper, không chạy lại) | 0.575 ± 0.025 | – | – | – |
| BindingDB | **HT-v2.0** | **0.6664** | 0.5947 | 0.5835 | 0.7975 |

Các biến thể thử thêm trên BindingDB cluster (đều không vượt HT-v2.0 gốc về AUROC):

| Biến thể | AUROC | AUPRC | Acc |
|---|---|---|---|
| HT-v2.1: v2.0 + R-GCN | 0.6229 | 0.5518 | 0.5138 |
| HT-v2.2: v2.0 + ESM-2 150M thay 35M | 0.6306 | 0.5510 | 0.5289 |
| v2.0 + ESM_AUG 0.3 | 0.6583 | 0.5897 | 0.5475 |
| v2.0 + weight decay 0.05 | 0.6500 | 0.5690 | 0.5666 |

### Từng bước trên BioSNAP random (AUROC test)

| Version | Thay đổi | AUROC |
|---|---|---|
| DrugBAN (tái hiện) | – | 0.9091 |
| v1.0 | padding động + mask, sửa lỗi layout tensor protein | 0.9091 |
| v1.1 | AdamW, warmup + cosine, clip gradient, EMA | 0.9133 |
| v1.2 | + loss ranking cặp trong minibatch | 0.9146 |
| v1.3 | + augmentation (che 10% residue và 10% nguyên tử) | 0.9210 |
| v1.4 | v1.3 + R-GCN theo loại liên kết | 0.9210 |
| v1.5 | v1.3 + dilated residual CNN cho protein | 0.9186 |
| v1.6 | v1.3 + R-GCN + dilated CNN | 0.9246 |
| v2.0 | v1.3 với protein = embedding ESM-2 35M đóng băng | 0.9288 |

### Lưu ý khi đọc kết quả

- Phần lớn cấu hình chỉ chạy một seed. Chênh lệch giữa các version ver1.x liền kề (≤ 0.005) nằm trong mức nhiễu của một seed; chênh lệch lớn (v2.0 so với baseline, đặc biệt cross-domain) thì không.
- Cross-domain: tập validation chính là test set của target domain (theo code gốc của DrugBAN), dùng cho cả baseline lẫn HT, nên số tuyệt đối hơi lạc quan.
- Acc/Sens/Spec dùng ngưỡng F1 tốt nhất chọn trên test set (theo code gốc), nên hơi lạc quan; AUROC/AUPRC không bị ảnh hưởng.
- ESM-2 được huấn luyện trước trên UniRef50. Chưa kiểm tra mức trùng lặp giữa protein của UniRef50 và các tập test.
- Không chạy lại baseline cho BindingDB cluster (dùng số paper) và chưa dùng domain adaptation (CDAN) cho HT.

## Ý tưởng của từng version

| Version | Cờ config (`HATINH.*`) | Nội dung |
|---|---|---|
| v1.0 | – | Mỗi batch chỉ pad đến phân tử/protein dài nhất trong batch; BatchNorm và attention bỏ qua phần pad; sửa chỗ `view` sai thứ tự chiều trong `ProteinCNN` gốc |
| v1.1 | `RECIPE` | AdamW, warmup 3 epoch rồi cosine, clip gradient 5, EMA 0.999 |
| v1.2 | `LOSS_RANK` | BCE + λ · loss logistic xếp hạng giữa mọi cặp dương/âm trong minibatch |
| v1.3 | `AUG_PROT`, `AUG_ATOM` | Khi train: residue bị che đổi thành `X`; hàng đặc trưng của nguyên tử bị che đặt về 0, ma trận kề giữ nguyên nên nguyên tử vẫn tham gia GCN |
| v1.4 | `TYPED_BONDS` | R-GCN: một ma trận trọng số cho từng loại liên kết (đơn, đôi, ba, thơm) |
| v1.5 | `PROT_RES` | Dilated CNN (kernel 5, dilation 1, 2, 4) có skip connection; trường nhìn 29 vị trí thay vì 16 |
| v1.6 | – | Kết hợp v1.4 và v1.5 |
| v2.0 | `ESM` | Vector từng residue lấy từ ESM-2 35M đóng băng (tính trước một lần), chiếu về 128 chiều rồi qua dilated CNN; che ngẫu nhiên embedding khi train |

## Cấu trúc thư mục

```
main.py             điểm vào: đọc config, dựng dataset/model/trainer
configs.py          giá trị mặc định (yacs); cờ HATINH.* bật từng cải tiến
configs/            yaml của baseline và từng version (HaTinh_v1.0 … v2.2_cluster)
featurizer.py       RDKit: 74 đặc trưng nguyên tử + ma trận kề (cả bản theo loại liên kết)
dataloader.py       DTIDataset (cache featurization, augmentation), MultiDataLoader
utils.py            seed, mã hóa protein, collate của baseline
models.py, ban.py   DrugBAN gốc (GCN, ProteinCNN, bilinear attention, MLP decoder)
hatinh.py           mô hình HT, collate động, trainer có AdamW/EMA/ranking loss
esm_embed.py        tính sẵn embedding ESM-2 cho mọi protein duy nhất
trainer.py          vòng huấn luyện/đánh giá chung (nhánh DA giữ nguyên từ DrugBAN)
domain_adaptator.py CDAN (chỉ dùng khi DA.USE = True)
wandb_logger.py     log wandb (tắt bằng --wandb-mode disabled)
results/            curves_biosnap.json: đường cong huấn luyện/ROC/PR dùng cho slide
REPORT.md           báo cáo chi tiết
```

## Chạy lại

Dữ liệu không nằm trong repo. Lấy thư mục `datasets/` (BioSNAP, BindingDB, Human) từ repo DrugBAN gốc và đặt cạnh `main.py`.

```bash
pip install -r requirements.txt          # ESM-2 cần thêm: pip install transformers

# baseline (BioSNAP random)
python main.py --cfg configs/DrugBAN.yaml --data biosnap --split random --seed 42

# HT-v2.0, in-domain
python main.py --cfg configs/HaTinh_v2.0.yaml --data biosnap --split random --seed 42

# HT-v2.0, cross-domain
python main.py --cfg configs/HaTinh_v2.0_cluster.yaml --data bindingdb --split cluster --seed 42
```

- Cross-domain baseline dùng `configs/DrugBAN_Non_DA.yaml` với `--split cluster`.
- Tắt wandb: thêm `--wandb-mode disabled`. Để log lên wandb, đặt biến môi trường `WANDB_API_KEY` (không ghi key vào file).
- Lần đầu chạy v2.x cần internet để tải ESM-2. Bảng embedding được cache ở `./cache` (hoặc `/content/cache` trên Colab); đổi bằng biến `ESM_CACHE`.
- Kết quả và checkpoint nằm trong `result/<tên run>/`.
- Máy dùng để chạy các số trên: Colab A100.

## Giấy phép và trích dẫn

Mã DrugBAN gốc theo giấy phép trong [LICENSE.md](LICENSE.md). Nếu dùng lại, trích dẫn:
P. Bai, F. Miljković, B. John, H. Lu. *Interpretable bilinear attention network with domain adaptation improves drug–target prediction*. Nature Machine Intelligence 5, 126–136, 2023.
