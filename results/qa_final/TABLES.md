# Kết quả thực nghiệm Extractive QA & Reader S6 (TV1)

## Bảng 1. Thống kê bộ dữ liệu `taidng/UIT-ViQuAD2.0` sau khi chia theo bài viết (seed=42)

| Tập dữ liệu | Số bài viết | Số đoạn văn | Tổng câu hỏi | Có đáp án (HasAns) | Không đáp án (NoAns) | % NoAns | Dài Context TB (từ) | Dài Đáp án TB (từ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (90% train gốc) | 124 | 3.588 | 24.932 | 16.875 | 8.057 | 32.32% | 179.8 | 10.1 |
| Validation (10% train gốc) | 14 | 513 | 3.522 | 2.363 | 1.159 | 32.91% | 186.6 | 9.2 |
| Test (Official Dev, độc lập) | 19 | 557 | 3.814 | 2.653 | 1.161 | 30.44% | 170.7 | 9.8 |

## Bảng 2. Kết quả tinh chỉnh siêu tham số & Ablation `xlm-roberta-base` & `vinai/phobert-base-v2` (Validation & Test)

Tên cấu hình mô tả checkpoint khi train. Các cột độ dài và cửa sổ ghi thiết lập khi chấm. Ngưỡng từ chối được chọn trên Validation (3.522 câu) trước khi đánh giá cố định trên Test (3.814 câu: 2.653 HasAns, 1.161 NoAns).

| Cấu hình checkpoint | Nguồn | Cửa sổ khi chấm | max_len khi chấm | γ (Val) | $\tau_{\text{null}}$ (Val) | Val EM | Val F1 | Test EM | Test F1 | Test HasAns EM / F1 | Test NoAns Acc (EM) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vòng 1 (XLM-R): lr=2e-5, ep=4, len=384 | eval_only | stride=128 | 384 | — | -0.5996 | 50.37 | 64.07 | 53.15 | 62.04 | 51.38 / 64.15 | 57.19 |
| Vòng 1 (XLM-R): lr=3e-5, ep=4, len=384 | eval_only | stride=128 | 384 | — | -1.5039 | 51.02 | 64.23 | 54.25 | 62.50 | 49.34 / 61.20 | 65.46 |
| Vòng 1 (XLM-R): lr=5e-5, ep=4, len=384 | eval_only | stride=128 | 384 | — | -0.7678 | 51.68 | 64.92 | 54.20 | 62.44 | 49.79 / 61.64 | 64.25 |
| Vòng 2 (XLM-R): lr=5e-5, ep=4, len=512 | eval_only | stride=128 | 512 | — | -0.2285 | 50.80 | 64.48 | 53.80 | 62.82 | 51.94 / 64.91 | 58.05 |
| Vòng 2 (XLM-R): lr=5e-5, ep=4, len=384 (No SW) | eval_only | tắt | 384 | — | -0.2637 | 48.61 | 62.38 | 53.49 | 63.14 | 53.15 / 67.03 | 54.26 |
| Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class Window) | eval_only | stride=128 | 384 | 0.00 | -0.0811 | 53.55 | 68.82 | 57.37 | 67.12 | 54.69 / 68.71 | 63.48 |
| Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class) + R-Drop | eval_only | stride=128 | 384 | 0.90 | -0.8193 | 56.36 | 70.60 | 57.89 | 67.96 | 51.45 / 65.93 | 72.61 |
| Vòng 1 (PhoBERT-v2): lr=2e-5, ep=4, len=256 | eval_only | stride=64 | 256 | — | -9.2884 | 55.39 | 70.51 | 58.81 | 69.14 | 59.78 / 74.63 | 56.59 |
| Vòng 1 (PhoBERT-v2): lr=3e-5, ep=4, len=256 | eval_only | stride=64 | 256 | — | -2.4893 | 57.61 | 72.57 | 60.96 | 70.56 | 56.92 / 70.72 | 70.20 |
| Vòng 1 (PhoBERT-v2): lr=5e-5, ep=4, len=256 | eval_only | stride=64 | 256 | — | -2.7480 | 58.92 | 73.16 | 61.72 | 71.20 | 56.50 / 70.13 | 73.64 |
| Vòng 2 (PhoBERT-v2): len=256 (No SW) | eval_only | tắt | 256 | — | -1.6953 | 58.32 | 72.09 | 60.64 | 70.16 | 54.84 / 68.53 | 73.90 |
| Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class Window) | eval_only | stride=64 | 256 | 0.40 | -3.4453 | 59.63 | 73.20 | 61.54 | 71.08 | 54.81 / 68.53 | 76.92 |
| Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class) + R-Drop (**Best Val F1**) | eval_only | stride=64 | 256 | 0.60 | -1.3618 | **61.61** | **75.68** | **63.53** | **73.41** | 57.78 / 71.99 | 76.66 |

## Bảng 3. Ảnh hưởng của tinh chỉnh ngưỡng từ chối $\tau_{\text{null}}$ trên tập Validation (n = 3.522) và Test (n = 3.814)

| Cấu hình | $\tau_{\text{null}}^*$ (Val) | Val EM / F1 ($\tau=0$) | Val EM / F1 ($\tau^*$) | $\Delta$ Val (EM / F1) | Test EM / F1 ($\tau=0$) | Test EM / F1 ($\tau^*$) | $\Delta$ Test (EM / F1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vòng 1 (XLM-R): lr=2e-5, ep=4, len=384 | -0.5996 | 48.75 / 63.24 | 50.37 / 64.07 | +1.62 / +0.83 | 53.28 / 62.84 | 53.15 / 62.04 | -0.13 / -0.80 |
| Vòng 1 (XLM-R): lr=3e-5, ep=4, len=384 | -1.5039 | 47.27 / 62.14 | 51.02 / 64.23 | +3.75 / +2.09 | 51.84 / 61.79 | 54.25 / 62.50 | +2.41 / +0.71 |
| Vòng 1 (XLM-R): lr=5e-5, ep=4, len=384 | -0.7678 | 50.65 / 64.50 | 51.68 / 64.92 | +1.03 / +0.42 | 54.30 / 63.29 | 54.20 / 62.44 | -0.10 / -0.85 |
| Vòng 2 (XLM-R): lr=5e-5, ep=4, len=512 | -0.2285 | 50.31 / 64.22 | 50.80 / 64.48 | +0.49 / +0.26 | 54.27 / 63.65 | 53.80 / 62.82 | -0.47 / -0.83 |
| Vòng 2 (XLM-R): lr=5e-5, ep=4, len=384 (No SW) | -0.2637 | 47.39 / 61.47 | 48.61 / 62.38 | +1.22 / +0.91 | 52.67 / 62.69 | 53.49 / 63.14 | +0.82 / +0.45 |
| Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class Window) | -0.0811 | 53.29 / 68.61 | 53.55 / 68.82 | +0.26 / +0.21 | 57.34 / 67.15 | 57.37 / 67.12 | +0.03 / -0.03 |
| Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class) + R-Drop | -0.8193 | 54.34 / 69.46 | 56.36 / 70.60 | +2.02 / +1.14 | 57.45 / 68.36 | 57.89 / 67.96 | +0.44 / -0.40 |
| Vòng 1 (PhoBERT-v2): lr=2e-5, ep=4, len=256 | -9.2884 | 46.05 / 62.61 | 55.39 / 70.51 | +9.34 / +7.90 | 52.39 / 64.42 | 58.81 / 69.14 | +6.42 / +4.72 |
| Vòng 1 (PhoBERT-v2): lr=3e-5, ep=4, len=256 | -2.4893 | 55.79 / 71.61 | 57.61 / 72.57 | +1.82 / +0.96 | 60.70 / 71.33 | 60.96 / 70.56 | +0.26 / -0.77 |
| Vòng 1 (PhoBERT-v2): lr=5e-5, ep=4, len=256 | -2.7480 | 57.21 / 72.24 | 58.92 / 73.16 | +1.71 / +0.92 | 61.96 / 72.36 | 61.72 / 71.20 | -0.24 / -1.16 |
| Vòng 2 (PhoBERT-v2): len=256 (No SW) | -1.6953 | 57.13 / 71.91 | 58.32 / 72.09 | +1.19 / +0.18 | 60.30 / 70.85 | 60.64 / 70.16 | +0.34 / -0.69 |
| Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class Window) | -3.4453 | 57.01 / 72.06 | 59.63 / 73.20 | +2.62 / +1.14 | 61.46 / 72.27 | 61.54 / 71.08 | +0.08 / -1.19 |
| Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class) + R-Drop | -1.3618 | 60.19 / 75.14 | 61.61 / 75.68 | +1.42 / +0.54 | 63.63 / 74.63 | 63.53 / 73.41 | -0.10 / -1.22 |

## Bảng 4. Phân rã kết quả và lỗi trên tập Test (`run4_phobert_dual3c_rdrop`, EM = 63.53, F1 = 73.41)

| Nhóm câu hỏi | Phân loại kết quả / lỗi | Số câu | Tỉ lệ trong nhóm (%) | Tỉ lệ toàn tập Test (%) |
|---|---|---:|---:|---:|
| HasAns (Có đáp án) | Đúng hoàn toàn (`EM = 1`) | 1,533 | 57.78% | 40.19% |
| HasAns (Có đáp án) | Đúng một phần / lệch biên (`0 < F1 < 1`) | 591 | 22.28% | 15.50% |
| HasAns (Có đáp án) | Trích xuất sai hoàn toàn (`F1 = 0, pred != ''`) | 54 | 2.04% | 1.42% |
| HasAns (Có đáp án) | Từ chối sai / bỏ sót đáp án (False Negative) | 475 | 17.90% | 12.45% |
| NoAns (Không đáp án) | Từ chối đúng (True Negative) | 890 | 76.66% | 23.34% |
| NoAns (Không đáp án) | Trả lời bừa câu không có đáp án (False Positive) | 271 | 23.34% | 7.11% |

## Bảng 5A. Hiệu năng theo loại câu hỏi trên tập Test (n = 3.814)

| Loại câu hỏi | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Khi nào / Thời gian | 287 | 7.52% | 72.13 | 77.50 |
| Cái gì / Sự vật | 1,112 | 29.16% | 64.12 | 76.19 |
| Bao nhiêu / Con số | 371 | 9.73% | 65.50 | 75.33 |
| Ai / Con người | 305 | 8.00% | 69.84 | 74.82 |
| Khác | 917 | 24.04% | 63.36 | 71.37 |
| Ở đâu / Địa điểm | 207 | 5.43% | 64.25 | 69.30 |
| Tại sao / Nguyên nhân | 266 | 6.97% | 54.89 | 69.12 |
| Như thế nào / Cách thức | 349 | 9.15% | 53.58 | 68.98 |

## Bảng 5B. Hiệu năng theo độ dài đáp án trên tập Test (n = 3.814)

| Nhóm độ dài đáp án | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Ngắn (1–3 từ) | 964 | 25.28% | 60.27 | 69.02 |
| Trung bình (4–10 từ) | 951 | 24.93% | 58.68 | 74.04 |
| Dài (>10 từ) | 738 | 19.35% | 53.39 | 73.22 |
| NoAns (0 từ) | 1,161 | 30.44% | 76.66 | 76.66 |

## Bảng 6. Kết quả Extractive Reader trong RAG (S6)

Reader đọc từng chunk, chọn span có `null_score_diff` nhỏ nhất rồi áp ngưỡng từ chối.

| Cấu hình Reader + Retriever | Overall Token-F1 | In-corpus Token-F1 | Hit Token-F1 | Miss Token-F1 | Từ chối sai trên câu có đáp án | Từ chối đúng trên câu ngoài kho |
|---|---:|---:|---:|---:|---:|---:|
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | **42.17** | 23.14 | 25.34 (n=84) | 0.00 (n=8) | 40.22% | **96.88%** |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | **41.64** | 23.51 | 26.34 (n=80) | 4.66 (n=12) | 38.04% | **93.75%** |

### Bảng 6B. Phân tích S6 theo loại câu hỏi

| Cấu hình Reader + Retriever | Loại câu hỏi | Số câu (n) | Token-F1 | Tỉ lệ từ chối |
|---|---|---:|---:|---:|
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | `condition` (Điều kiện) | 24 | 27.71 | 33.33% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | `fact` (Tra cứu sự kiện) | 22 | 32.21 | 36.36% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | `multi` (Ghép nhiều Điều) | 17 | 9.42 | 52.94% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | `number` (Con số / Thời hạn) | 29 | 20.52 | 41.38% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – BM25 (`pyvi`), top-3 | `out_of_corpus` (Ngoài kho) | 32 | 96.88 | 96.88% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | `condition` (Điều kiện) | 24 | 28.81 | 33.33% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | `fact` (Tra cứu sự kiện) | 22 | 28.92 | 40.91% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | `multi` (Ghép nhiều Điều) | 17 | 6.73 | 52.94% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | `number` (Con số / Thời hạn) | 29 | 24.86 | 31.03% |
| S6 (`run4_phobert_dual3c_rdrop`, $\tau=-1.36$) – Dense (`e5-base`), top-3 | `out_of_corpus` (Ngoài kho) | 32 | 93.75 | 93.75% |

## Phụ lục: Mã LaTeX chuẩn ACL (`booktabs`) cho Báo cáo Overleaf

```latex
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
\textbf{Mô hình / Cấu hình} & $\tau_{\text{null}}$ & \textbf{Val F1} & \textbf{Test EM} & \textbf{Test F1} & \textbf{HasAns F1} & \textbf{NoAns EM} \\
\midrule
XLM-R: lr=2e-5, ep=4, L=384 (eval L=384, SW) & -0.60 & 64.07 & 53.15 & 62.04 & 64.15 & 57.19 \\
XLM-R: lr=3e-5, ep=4, L=384 (eval L=384, SW) & -1.50 & 64.23 & 54.25 & 62.50 & 61.20 & 65.46 \\
XLM-R: lr=5e-5, ep=4, L=384 (eval L=384, SW) & -0.77 & 64.92 & 54.20 & 62.44 & 61.64 & 64.25 \\
XLM-R: lr=5e-5, ep=4, L=512 (eval L=512, SW) & -0.23 & 64.48 & 53.80 & 62.82 & 64.91 & 58.05 \\
XLM-R: lr=5e-5, ep=4, L=384 (No SW) (eval L=384, No SW) & -0.26 & 62.38 & 53.49 & 63.14 & 67.03 & 54.26 \\
XLM-R + Dual-Head (3c) (eval L=384, SW) & -0.08 & 68.82 & 57.37 & 67.12 & 68.71 & 63.48 \\
XLM-R + Dual-Head (3c) + R-Drop (eval L=384, SW) & -0.82 & 70.60 & 57.89 & 67.96 & 65.93 & 72.61 \\
PhoBERT-v2: lr=2e-5, ep=4, L=256 (eval L=256, SW) & -9.29 & 70.51 & 58.81 & 69.14 & 74.63 & 56.59 \\
PhoBERT-v2: lr=3e-5, ep=4, L=256 (eval L=256, SW) & -2.49 & 72.57 & 60.96 & 70.56 & 70.72 & 70.20 \\
PhoBERT-v2: lr=5e-5, ep=4, L=256 (eval L=256, SW) & -2.75 & 73.16 & 61.72 & 71.20 & 70.13 & 73.64 \\
PhoBERT-v2: L=256 (No SW) (eval L=256, No SW) & -1.70 & 72.09 & 60.64 & 70.16 & 68.53 & 73.90 \\
PhoBERT-v2 + Dual-Head (3c) (eval L=256, SW) & -3.45 & 73.20 & 61.54 & 71.08 & 68.53 & 76.92 \\
\textbf{PhoBERT-v2 + Dual-Head (3c) + R-Drop (eval L=256, SW)} & -1.36 & \textbf{75.68} & \textbf{63.53} & \textbf{73.41} & 71.99 & 76.66 \\
\bottomrule
\end{tabular}
\caption{Kết quả tinh chỉnh siêu tham số và ablation của XLM-RoBERTa-base và PhoBERT-base-v2 trên UIT-ViQuAD 2.0 (Val $n=3{,}522$; Test $n=3{,}814$).}
\label{tab:qa-results}
\end{table}
```
