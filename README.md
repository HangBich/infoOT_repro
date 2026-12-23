# Reproduce InfoOT (Chuang, Jegelka, Alvarez-Melis, ICML 2023)

Code: dùng solver gốc của tác giả (`infoot.py`, repo github.com/chingyaoc/InfoOT, commit 352efd2), POT 0.9.7.
Mọi con số dưới đây được đọc từ các file JSON trong `out/`.

## Kết quả

### Table 3: căn chỉnh dữ liệu đơn bào (`singlecell.py`)
Tiền xử lý, khoảng cách đồ thị kNN và FOSCTTM lấy đúng code SCOT. File `scGEM_methylation.csv` đã bị xóa khỏi
nhánh master của SCOT, nên được khôi phục từ commit 8518d99.

| | scGEM FOSCTTM ↓ | (bài báo) | SNARE-seq FOSCTTM ↓ | (bài báo) |
|---|---|---|---|---|
| SCOT (GW) | 0.189 | 0.190 | 0.150 | 0.150 |
| InfoOT (h tốt nhất) | **0.179** (h=0.8, ε=0.02) | 0.178 | 0.154 (h=0.4, ε=0.05) | 0.156 |

- FOSCTTM khớp sai số khoảng 0.002.
- Label transfer accuracy thấp hơn bài khoảng 5 điểm, ở **cả** SCOT lẫn InfoOT: scGEM 51.4 / 63.3 so với 57.6 / 68.9; SNARE 93.6 / 94.3 so với 98.2 / 98.8.
  Thứ tự giữa hai phương pháp vẫn đúng. Khả năng cao là do khác cách tính (giá trị k của kNN, chiều chuyển nhãn); bài không ghi rõ.
- **Rất nhạy với h:** 15/21 cấu hình trên scGEM (và 9/21 trên SNARE-seq, trong đó 1 lần không hội tụ) cho FOSCTTM > 0.5, tức là tệ hơn ghép ngẫu nhiên. Có lẽ đó là nghiệm "lật ngược",
  giống hiện tượng thường gặp ở GW vì cả hai chỉ dùng khoảng cách trong từng miền.
  Trên scGEM chỉ h=0.8, tức là **đúng biên** của lưới {0.2..0.8}, mới cho kết quả tốt.

### Table 1: MNIST ↔ USPS (`digits_da.py`, 5 trial, độ chính xác 1-NN %)
**Lệch protocol:** MNIST lấy bản con 5000 ảnh của `mlxtend` (2000 train / 3000 test) thay cho tập test 10k gốc.
USPS lấy bản 28×28 trong repo CoGAN. Siêu tham số baseline mà bài không cho thì tự chọn: GL η=0.1, FGW α=0.5, UOT reg_m=1.
Vì vậy **so sánh thứ hạng, không so giá trị tuyệt đối.**

| | OT | Sinkhorn | GL-OT | FGW | Linear | UOT | F-InfoOT | F-InfoOT* |
|---|---|---|---|---|---|---|---|---|
| M→U (repro) | 58.6 | 74.9 | 75.6 | 71.4 | 74.1 | 75.1 | **76.5** | 70.5 |
| M→U (bài) | 46.6 | 62.7 | 63.0 | 49.6 | 60.8 | 65.6 | **69.9** | 61.1 |
| U→M (repro) | 56.6 | 64.1 | 64.6 | 62.6 | 63.5 | 63.7 | **68.1** | 62.1 |
| U→M (bài) | 48.1 | 58.6 | 58.8 | 37.8 | 59.5 | 57.7 | **65.1** | 57.0 |

- F-InfoOT (barycentric) vẫn đứng đầu ở cả hai chiều. Khoảng cách với baseline mạnh nhất nhỏ hơn bài:
  +0.9 so với +4.3 (M→U), +3.5 so với +5.6 (U→M). Riêng M→U thì mức hơn nằm trong khoảng 1 độ lệch chuẩn.
- Conditional projection **kém hơn** barycentric trên chữ số, giống hệt bài báo (bài không giải thích điều này).
- **Ablation mà bài không có:** Sinkhorn + conditional projection chỉ đạt 59.7 (M→U) / 53.6 (U→M).
  Vậy trên chữ số, conditional projection tách khỏi plan của InfoOT thì không có tác dụng.

### Fig. 1, Fig. 3: điểm 2D (`toy2d.py`, hình trong `out/`)
- Fig. 1, target xoay 90° và có 2 ngoại lai. Độ giữ cụm (khối lượng của mỗi cụm nguồn đi vào cụm đích chiếm đa số):
  OT 0.50, Sinkhorn 0.50, F-InfoOT 0.98. Số điểm bị kéo về ngoại lai: barycentric 2, conditional 0.
  Điểm mới (chưa thấy): conditional chiếu đúng cụm 100%.
- Fig. 3, lệch lớp 30/30 sang 40/20. Tỉ lệ điểm được chiếu đúng cụm: barycentric 0.85, conditional h=0.1 / 0.3 / 0.5: 0.87 / 0.98 / 1.00.
  Lưu ý là khi h lớn, các điểm chiếu bị gom về một chỗ và nằm lệch khỏi tâm cụm đích (xem hình).

### Office-Caltech (Table 1, 2): `office.py` + script gốc của tác giả
**Dữ liệu:** đặc trưng `CaffeNet4096` lấy từ github.com/ZhangJUJU/OfficeCaltechDomainAdaptation. Đặc trưng 4096 chiều, sau ReLU,
số ảnh khớp chuẩn, nhưng **không giống hệt DeCAF6 của bài**: mọi phương pháp đều cao hơn bài khoảng 5–9 điểm, kể cả Sinkhorn.
Vì vậy chỉ so thứ hạng.

Độ chính xác 1-NN (%), trung bình 12 cặp miền × 10 trial:

| | Sinkhorn | F-InfoOT | F-InfoOT* | Sinkhorn + conditional (ablation) |
|---|---|---|---|---|
| Repro (`office.py`) | 80.9 | 87.4 | 91.0 | **91.3** |
| Script gốc của tác giả | – | 86.3 | 89.6 | – |
| Bài báo | 72.4 | 80.6 | 85.6 | không có |

- Thứ hạng giống bài: F-InfoOT* > F-InfoOT > Sinkhorn. F-InfoOT* hơn Sinkhorn 10.1 điểm (bài: 13.2).
- Script gốc và `office.py` cho kết quả gần nhau (lệch ≤ 1.4 điểm trung bình). Lệch từng cặp lớn chỉ xảy ra khi miền đích là DSLR,
  vì tập test chỉ có 16 ảnh nên kết quả phụ thuộc mạnh vào cách chia ngẫu nhiên.
- **Ablation quan trọng:** conditional projection áp lên plan Sinkhorn thông thường đạt 91.3, ngang F-InfoOT* (91.0).
  Như vậy trên Office-Caltech, toàn bộ phần F-InfoOT* hơn F-InfoOT đến từ **phép chiếu**, cụ thể là từ kernel nguồn có dùng nhãn,
  chứ không đến từ plan tối ưu MI. Trên MNIST↔USPS thì ngược lại: ablation chỉ đạt 59.7 / 53.6.
  Kết luận: tác dụng của phép chiếu phụ thuộc vào dữ liệu, và bài báo đã không tách hai yếu tố này ra.
- W→C và A→C: conditional thấp hơn barycentric, giống bài (W→C).

**Truy hồi** (Table 2, P@1 / P@5 / P@15, trung bình 12 cặp × 10 trial):
F-InfoOT 87.1 / 87.0 / 83.2; L2-NN 81.4 / 77.0 / 69.4; Sink+NN 77.5 / 74.0 / 67.0.
Bài báo: 76.4 / 75.1 / 70.4; 70.0 / 62.9 / 53.6; 69.0 / 65.1 / 58.0. Thứ hạng giống bài.
Script gốc của tác giả khớp với `office.py` trên A→C, A→D, A→W, lệch ≤ 1 điểm.
`retrieval.py` gốc crash với NumPy 2.x ở dòng `float(pred_1 == Y1_test[i])`. Chỉ sửa đúng dòng đó (xem `authors_run/`).

## Những điều code tác giả cho biết mà bài báo không ghi
- PGD chạy 50 vòng (FusedInfoOT) hoặc 100 vòng (InfoOT), khởi tạo Γ₀ = pqᵀ.
- Bandwidth là **tương đối**: h_thực = h · sqrt(mean(D²)/2), tính riêng cho từng miền. Đây chính là chỗ σ bị bỏ ngỏ trong bài.
- Ước lượng mật độ biên tính bằng trung bình kernel (`Kx.sum(1)/n`).
- Truy hồi dùng ε = 5, trong khi bài viết là "cùng siêu tham số với domain adaptation" (ε = 1).
- Lỗi trong code: `project()` với điểm mới dùng các biến `Xs`, `Xt`, `P` không được định nghĩa, nên chạy là crash.
  `conditional_score()` thì chạy được. `toy2d.py` có viết lại hàm chiếu cho điểm mới.

## Chạy lại
```
pip install pot mlxtend scikit-learn matplotlib
python toy2d.py out
python singlecell.py <SCOT_repo> out/singlecell.json
python digits_da.py usps_28x28.pkl M2U 5 out/digits_M2U.json   # và U2M
```
# infoOT_repro
