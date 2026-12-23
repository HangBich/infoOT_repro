# infoOT_repro

Reproduce bài **InfoOT: Information Maximizing Optimal Transport** (Chuang, Jegelka, Alvarez-Melis, ICML 2023).

Code dùng solver gốc của tác giả (`infoot.py`, repo github.com/chingyaoc/InfoOT, commit 352efd2), POT 0.9.7.

## Tiến độ

| Thí nghiệm trong bài | Trạng thái |
|---|---|
| MNIST ↔ USPS (Table 1) | ✅ đã reproduce: 8 phương pháp × 2 chiều × 5 trial |
| Office-Caltech: domain adaptation và truy hồi (Table 1, 2) | ⏳ chưa reproduce, dự kiến tuần tới |
| Căn chỉnh dữ liệu đơn bào (Table 3) | ⏳ chưa reproduce, dự kiến tuần tới |
| Điểm 2D (Fig. 1, Fig. 3) | có script `toy2d.py`, chưa kiểm tra lại |

---

## Nhật ký tuần 21–27/12/2026

### Đã làm
- Đọc bài theo phương pháp 3 lượt, đối chiếu với code tác giả để tìm các chỗ bài không ghi (xem mục cuối).
- Tự tính từng bước trên tập nhỏ 20 + 20 ảnh (2 ảnh/lớp): khoảng cách C, Cs, Ct, rồi kernel, rồi mật độ KDE.
- Reproduce đầy đủ thí nghiệm MNIST ↔ USPS.
- Tìm hiểu phần toán của InfoOT.

### Kết quả: MNIST ↔ USPS (`digits_da.py`)
**Protocol:** 2000 ảnh train mỗi miền, ảnh thô 28×28 = 784 pixel; ε = 1 cho mọi OT có entropy; F-InfoOT với h = 0.4, λ = 100,
50 vòng lặp; khoảng cách nguồn có phạt `5000 · 1[nhãn khác nhau]` (cho F-InfoOT và FGW); mọi baseline dùng phép chiếu barycentric;
1-NN học trên ảnh chiếu, chấm trên tập test của miền đích; 5 trial (seed 0–4).


Độ chính xác 1-NN (%), trung bình ± độ lệch chuẩn qua 5 trial:

| | M→U (repro) | M→U (bài) | U→M (repro) | U→M (bài) |
|---|---|---|---|---|
| OT (EMD) | 58.6 ± 0.8 | 46.6 | 56.6 ± 0.2 | 48.1 |
| Sinkhorn | 74.9 ± 1.2 | 62.7 | 64.1 ± 0.7 | 58.6 |
| GL-OT | 75.6 ± 1.0 | 63.0 | 64.6 ± 0.8 | 58.8 |
| FGW | 71.4 ± 1.1 | 49.6 | 62.6 ± 0.9 | 37.8 |
| Linear | 74.1 ± 0.6 | 60.8 | 63.5 ± 0.7 | 59.5 |
| UOT | 75.0 ± 1.2 | 65.6 | 63.7 ± 1.1 | 57.7 |
| **F-InfoOT** (barycentric) | **76.5 ± 1.6** | **69.9** | **68.1 ± 0.7** | **65.1** |
| F-InfoOT\* (conditional) | 70.5 ± 1.3 | 61.1 | 62.1 ± 0.6 | 57.0 |
| Sinkhorn + conditional (ablation, bài không có) | 59.7 ± 0.8 | – | 53.5 ± 0.5 | – |

**Nhận xét**
- Thứ hạng giống bài: F-InfoOT (barycentric) đứng đầu ở cả hai chiều.
- **U→M:** F-InfoOT thắng ở cả 5 trial, hơn baseline tốt nhất (GL-OT) 3.5 điểm (bài: +5.6).
- **M→U:** F-InfoOT thua ở trial 3 (73.5, so với GL-OT 76.0, Sinkhorn 75.0, UOT 74.9).  
- Điểm tuyệt đối cao hơn bài ở mọi cột vì dữ liệu khác.
- **Conditional kém barycentric** (70.5 so với 76.5), giống paper
- **Thời gian:** khoảng 5–8 phút mỗi trial trên CPU 2 nhân, phần lớn là bước giải F-InfoOT 2000×2000.
  5 trial mỗi chiều mất khoảng 30–40 phút.

### Phần toán đã tìm hiểu
- **Kernel và KDE:** kernel Gaussian biến khoảng cách thành mức hàng xóm trong [0, 1]; mật độ KDE f̂(xᵢ) = trung bình hàng i của K.
  Bandwidth h là thước đo "gần"; h quá nhỏ hoặc quá lớn thì mật độ mất thông tin.
- **MI và PMI:** I = Σ Γᵢⱼ log(Fᵢⱼ / (f̂_X,ᵢ f̂_Y,ⱼ)) với F = K_s Γ K_tᵀ; log của tỉ số chính là PMI của cặp (i, j).
- **Vòng lặp migrad–Sinkhorn:** ∇Î = log(F ⊘ f̂_X f̂_Yᵀ) + K_s(Γ ⊘ F)K_tᵀ; mỗi vòng
  Γₜ₊₁ = Sinkhorn(p, q, C − λ∇Î(Γₜ), ε) đúng bằng một bước mirror descent với cỡ bước 1/ε.
  Điểm dừng của vòng lặp là điểm KKT của bài toán (không chắc là cực tiểu toàn cục, vì hàm mục tiêu không lồi).
- **Hệ quả kiểm tra được bằng số:** tại Γ₀ = pqᵀ thì PMI ≡ 0 và MI = 0; luôn có ⟨Γ, K_s(Γ ⊘ F)K_tᵀ⟩ = 1; hằng số chuẩn hóa
  của kernel không ảnh hưởng; **mật độ biên f̂_X, f̂_Y không ảnh hưởng đến các plan**, chỉ ảnh hưởng đến giá trị MI.
- **Hai phép chiếu:** cả hai ước lượng E[Y | X = x]. Barycentric dùng hàng i của Γ; conditional dùng
  W = K_sΓK_tᵀ ⊘ f̂_X f̂_Yᵀ (trung bình các hàng của các hàng xóm). Khi h → 0, conditional trùng barycentric.
  Nếu hai hàng của K_s bằng nhau thì hai điểm được chiếu về cùng một chỗ.

### Kế hoạch tuần tới
1. Reproduce **Office-Caltech** (domain adaptation và truy hồi) và **single-cell**.
2. Nếu kịp, thử các biến thể trên MNIST ↔ USPS:
   - **Thước đo phụ thuộc khác thay cho MI qua KDE:** Rényi MI bậc α (InfoOT là trường hợp α → 1) và Cauchy–Schwarz MI
     (công thức đóng, số hạng chính có dạng giống Gromov–Wasserstein). Công thức gradient đã dẫn ra và kiểm tra
     bằng sai phân hữu hạn trên 20 ảnh (chưa đưa vào repo); cần quét lại λ vì độ lớn gradient khác nhau. Có thể thử thêm HSIC.
   - **Ước lượng mật độ khác KDE bandwidth cố định:** bandwidth thích nghi theo k láng giềng; GMM.
   - **Phép chiếu khác:** chuyển nhãn trực tiếp qua plan (ŷⱼ = argmax_c Σ_{i∈c} Γᵢⱼ); entropic map; kết hợp barycentric và conditional.
   - **Khoảng cách khác Euclid:** cosine, khoảng cách trên đồ thị k láng giềng; giảm mức phạt 5000 hoặc tính bandwidth riêng cho từng lớp.

## Chạy lại
```bash
pip install numpy scikit-learn pot mlxtend matplotlib

# MNIST <-> USPS (can usps_28x28.pkl, tai tu repo CoGAN; MNIST lay tu mlxtend)
curl -L -o usps_28x28.pkl https://raw.githubusercontent.com/mingyuliutw/CoGAN/master/cogan_pytorch/data/uspssample/usps_28x28.pkl
python -W ignore digits_da.py usps_28x28.pkl M2U 5 out/digits_M2U.json
python -W ignore digits_da.py usps_28x28.pkl U2M 5 out/digits_U2M.json

# Cac thi nghiem chua reproduce (script da co san)
python office.py <thu_muc_decaf> 10 out/office.json        # Office-Caltech
python singlecell.py <SCOT_repo> out/singlecell.json        # single-cell
python toy2d.py out                                         # diem 2D
```
`digits_da.py` và `infoot.py` phải nằm cùng thư mục. File JSON được ghi lại sau mỗi trial, nên dừng giữa chừng vẫn giữ kết quả các trial đã xong.