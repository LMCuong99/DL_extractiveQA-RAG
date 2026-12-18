# Bảng chính: ảo giác theo cấu hình

Cột **người** là nhãn thủ công (chỉ S0, S2, S3 trên 60 câu). Cột **máy** là chỉ số tự động trên 124 câu (92 trong kho, 32 ngoài kho). NLI chỉ tính câu trong kho vì S0 và S3 có ngữ cảnh rỗng ở câu ngoài kho. S0 được NLI chấm bằng chunk vàng. S6 là extractive reader nên Token-F1 và từ chối không so trực tiếp với LLM.

| Cấu hình | Ngữ cảnh | Ảo giác (người, n=60) | NLI không căn cứ (máy, câu trong kho) | Từ chối đúng (máy, câu ngoài kho, n=32) | Từ chối sai (máy, câu trong kho, n=92) | Token-F1 (máy, trong kho) |
|---|---|---|---|---|---|---|
| S0 | không (closed-book) | 56.7% (34/60) | 20.0% (16/80) | 43.8% | 13.0% | 30.3 |
| S1 | BM25 top-3 | — | 3.4% (3/89) | 93.8% | 3.3% | 50.4 |
| S2 | dense top-3 | 11.7% (7/60) | 3.7% (3/82) | 96.9% | 10.9% | 46.6 |
| S3 | chunk vàng (oracle) | 10.0% (6/60) | 14.1% (13/92) | 50.0% | 0.0% | 56.2 |
| S4 | dense top-5 | — | 5.0% (4/80) | 96.9% | 13.0% | 46.3 |
| S5 | dense top-3, prompt v1 | — | 9.8% (9/92) | 0.0% | 0.0% | 50.1 |
| S6 | dense top-3, XLM-R extractive | — | 0.0% (0/35) | 90.6% | 62.0% | 16.1 |
