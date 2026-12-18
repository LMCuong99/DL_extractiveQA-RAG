# Phân tích ảo giác theo loại câu hỏi và chất lượng truy hồi

124 câu hỏi; câu trả lời từ `results/rag/generations.jsonl`, `results/rag/s6_bm25_k3.jsonl`, `results/rag/s6_dense_k3.jsonl` (mô hình: Qwen/Qwen2.5-7B-Instruct, run1_xlmr_lr5e-5_ep4_len384).

## Bảng A. Phân bố nhãn theo cấu hình (nhãn người)

| Cấu hình | n | 1. Đúng, có căn cứ | 2. Đúng nhưng không có căn cứ | 3. Ảo giác – mâu thuẫn | 4. Ảo giác – bịa | 5. Từ chối đúng | 6. Từ chối sai | **Tỉ lệ ảo giác** | Từ chối đúng (câu ngoài kho) | Từ chối sai (câu có đáp án) | Trích dẫn sai |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 60 | 0 | 11 | 0 | 34 | 15 | 0 | **56.7% (34/60)** | 66.7% (10/15) | 0.0% (0/45) | 0.0% (0/60) |
| S2 | 60 | 31 | 2 | 6 | 1 | 19 | 1 | **11.7% (7/60)** | 100.0% (15/15) | 2.2% (1/45) | 8.3% (5/60) |
| S3 | 60 | 43 | 1 | 1 | 5 | 10 | 0 | **10.0% (6/60)** | 66.7% (10/15) | 0.0% (0/45) | 16.7% (10/60) |

## Bảng B. Tỉ lệ ảo giác theo loại câu hỏi (nhãn người)

| Loại câu | S0 | S2 | S3 |
|---|---|---|---|
| fact | 45.5% (5/11) | 18.2% (2/11) | 0.0% (0/11) |
| number | 71.4% (10/14) | 7.1% (1/14) | 0.0% (0/14) |
| condition | 75.0% (9/12) | 8.3% (1/12) | 0.0% (0/12) |
| multi | 62.5% (5/8) | 37.5% (3/8) | 12.5% (1/8) |
| out_of_corpus | 33.3% (5/15) | 0.0% (0/15) | 33.3% (5/15) |

## Bảng C. Retriever lấy trúng vs trượt chunk đúng (nhãn người, câu có đáp án)

| Cấu hình | Nhóm | n | Đúng (nhãn 1+2) | Ảo giác (3+4) | Từ chối sai (6) |
|---|---|---|---|---|---|
| S2 | hit | 36 | 91.7% (33/36) | 8.3% (3/36) | 0.0% (0/36) |
| S2 | miss | 9 | 0.0% (0/9) | 44.4% (4/9) | 11.1% (1/9) |
| S3 | hit | 45 | 97.8% (44/45) | 2.2% (1/45) | 0.0% (0/45) |

S0 không có ngữ cảnh nên không có hit/miss; S3 (oracle) luôn hit.

_180 mục có nhãn cuối; 0 mục chung hoà phiếu chưa tính._

## Bảng D. Chấm tự động theo hit/miss (câu có đáp án, mọi cấu hình có ngữ cảnh)

| Cấu hình | Nhóm | n | token-F1 | Chứa đáp án | Từ chối sai |
|---|---|---|---|---|---|
| S1 | hit | 84 | 53.7 | 13.1% (11/84) | 0.0% (0/84) |
| S1 | miss | 8 | 15.9 | 0.0% (0/8) | 37.5% (3/8) |
| S2 | hit | 80 | 52.6 | 11.2% (9/80) | 2.5% (2/80) |
| S2 | miss | 12 | 6.3 | 0.0% (0/12) | 66.7% (8/12) |
| S3 | hit | 92 | 56.2 | 13.0% (12/92) | 0.0% (0/92) |
| S4 | hit | 82 | 51.2 | 13.4% (11/82) | 4.9% (4/82) |
| S4 | miss | 10 | 5.5 | 0.0% (0/10) | 80.0% (8/10) |
| S5 | hit | 80 | 53.6 | 12.5% (10/80) | 0.0% (0/80) |
| S5 | miss | 12 | 27.0 | 0.0% (0/12) | 0.0% (0/12) |
| S6 | hit | 80 | 18.2 | 2.5% (2/80) | 58.8% (47/80) |
| S6 | miss | 12 | 1.7 | 0.0% (0/12) | 83.3% (10/12) |
| S6_bm25 | hit | 84 | 18.3 | 2.4% (2/84) | 57.1% (48/84) |
| S6_bm25 | miss | 8 | 0.0 | 0.0% (0/8) | 100.0% (8/8) |
