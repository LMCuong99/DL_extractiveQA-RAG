# Phân tích câu truy hồi sai (top-3)

Bộ test 124 câu (92 có đáp án), 224 chunk, kết quả từ `results/retrieval/retrieval_top10.jsonl`. Một câu được tính là sai nếu BM25 **hoặc** dense e5-base chưa lấy đủ đoạn đúng trong top-3 (R@3 < 1): **27 câu**. Phân loại theo từng câu, lý do ghi ở cột Ghi chú.

## Tổng hợp theo loại lỗi

| Loại | Mô tả | Số câu | BM25 sai | Dense sai |
|---|---|---|---|---|
| A | Từ khoá phổ biến: từ chính của câu hỏi có ở rất nhiều chunk nên BM25 không phân biệt được | 3 | 3 | 0 |
| B | Diễn đạt khác (đồng nghĩa): câu hỏi và văn bản dùng từ khác nhau | 3 | 2 | 2 |
| C | Bỏ qua từ khoá hiếm: dense chọn chunk cùng chủ đề nhưng thiếu từ/mã/con số đặc thù | 7 | 0 | 7 |
| D | Đáp án nằm ở Điều có tiêu đề khác chủ đề câu hỏi | 2 | 2 | 2 |
| E | Câu cần nhiều Điều/văn bản: chỉ lấy được một phần | 12 | 9 | 10 |
| | **Tổng** | **27** | **16** | **21** |

## Nhận xét

- **BM25 và dense hỏng vì những lý do ngược nhau.** BM25 hỏng khi từ khoá chính quá phổ biến (loại A: “rèn luyện” có ở 51/224 chunk, “khen thưởng” 42, “kỷ luật” 39) hoặc khi câu hỏi dùng từ khác văn bản (loại B). Dense hỏng khi câu hỏi phụ thuộc vào một từ, mã hoặc con số hiếm (loại C: “tin học” chỉ ở 1 chunk, “lý luận” 2 chunk, mã FLF1107): nó chọn chunk cùng chủ đề nhưng thiếu chi tiết.
- **Điều này giải thích vì sao kết quả theo người soạn khác nhau.** 13/20 câu có đáp án của TV3 hỏi về vnu_32 (rèn luyện, kỷ luật), nơi từ vựng lặp khắp văn bản, nên dense thắng. TV2 không có câu nào về vnu_32 hay uet_798, nên BM25 thắng. Khác biệt đến từ **văn bản được hỏi**, không phải cách diễn đạt của người soạn (mức trùng từ của 3 người như nhau, khoảng 0.7).
- **Câu nhiều Điều (loại E) là nhóm lỗi lớn nhất**, và cả hai retriever đều yếu: thường lấy được Điều chính nhưng thiếu Điều thứ hai, nhất là khi Điều đó nằm ở **văn bản khác** hoặc được **tham chiếu chéo** (“đạt tiêu chuẩn Tập thể Tiên tiến”).
- **Loại D là đặc thù của văn bản pháp quy**: quy định nằm ở Điều có tiêu đề không khớp (giới hạn 18 tín chỉ nằm trong Điều “Rút bớt học phần”). Việc đưa tiêu đề Điều vào nội dung đánh chỉ mục có thể làm lỗi này nặng hơn với BM25.
- **Hướng cải thiện (không làm, ghi vào báo cáo)**: hybrid BM25 + dense (hai bên sai ở các câu khác nhau); truy hồi nhiều bước hoặc tăng k cho câu nhiều Điều; mở rộng truy vấn bằng từ đồng nghĩa (“tiếng Anh” ↔ “ngoại ngữ”).

## Từng câu

| id | Loại câu | Loại lỗi | BM25 R@3 (hạng đúng) | Dense R@3 (hạng đúng) | Ghi chú |
|---|---|---|---|---|---|
| tv1_q01 | fact | C | 1.00 (1) | 0.00 (8) | “tin học cơ sở” chỉ có ở 1 chunk; dense trôi sang các Điều về “đơn vị” trong vnu_32 |
| tv1_q06 | fact | C | 1.00 (1) | 0.00 (7) | mã học phần FLF1107/FLF1108 nằm trong bảng; dense không bắt được mã |
| tv1_q25 | multi | E | 0.50 (1) | 0.50 (1) | lấy được Điều 46 (điểm 2,50), thiếu Điều 13 (ngoại ngữ bậc 4); cả hai bị kéo sang vnu_1011 về ngoại ngữ |
| tv1_q26 | multi | E | 1.00 (1) | 0.50 (1) | dense: “xử lý” kéo sang phụ lục xử lý kỷ luật vnu_32 thay vì Điều 44 xử lý học vụ |
| tv1_q28 | multi | E | 0.50 (1) | 0.50 (3) | 3 chunk vàng; BM25 thiếu Điều 5, dense thiếu Điều 47 |
| tv1_q29 | multi | E | 0.33 (1) | 0.33 (1) | cần 3 văn bản (học bổng UET + thang điểm vnu_3626 + thang rèn luyện vnu_32); cả hai chỉ lấy được uet_1931 |
| tv1_q31 | multi | E | 1.00 (1) | 0.50 (1) | dense lấy đúng Điều nhưng sai phần (m2_1 thay vì m2_0): Điều dài bị cắt cửa sổ |
| tv1_q32 | multi | E | 0.50 (1) | 1.00 (1) | BM25 thiếu Điều 8: “Tập thể Xuất sắc” được định nghĩa bằng tham chiếu tới “Tập thể Tiên tiến” ở Điều khác |
| tv2_003 | fact | C | 1.00 (1) | 0.00 (>10) | “lý luận chính trị” chỉ ở 2 chunk; “đứng lớp” là từ thông tục; dense trôi sang vnu_32 |
| tv2_004 | fact | B | 1.00 (2) | 0.00 (7) | “thể dục, quốc phòng” so với “giáo dục thể chất, GDQPAN”; Điều 43 (cách tính điểm trung bình) gây nhiễu |
| tv2_005 | fact | C | 1.00 (1) | 0.00 (>10) | “điểm F”, “môn bắt buộc”; dense chọn các Điều về cách tính điểm |
| tv2_008 | fact | B | 0.00 (7) | 0.00 (9) | “kiểm tra xếp lớp” so với “bài thi sát hạch trình độ”; cả hai bị kéo vào Phụ lục 4 (định dạng bài thi) |
| tv2_010 | fact | C | 1.00 (1) | 0.00 (>10) | dense trôi sang “quyền của sinh viên” (vnu_32); BM25 bắt được “chuyển trường” |
| tv2_016 | number | D | 0.00 (6) | 0.00 (6) | số tín chỉ khóa luận nằm ở Điều 5 “Học phần”, không ở Điều 39 “Bảo vệ khóa luận” |
| tv2_018 | number | B | 0.00 (>10) | 1.00 (1) | “lớp tiếng Anh” so với “lớp học phần ngoại ngữ”; BM25 bị kéo sang phụ lục chứng chỉ tiếng Anh |
| tv2_019 | number | C | 1.00 (1) | 0.00 (5) | câu hỏi con số (10 tháng); dense chọn Điều “Khái niệm” về học bổng |
| tv2_025 | number | D | 0.00 (8) | 0.00 (8) | quy định 18 tín chỉ nằm ở Điều 23 “Rút bớt học phần”; cả hai chọn Điều 21 “Đăng ký học phần” |
| tv2_036 | multi | E | 0.50 (1) | 0.50 (1) | thiếu Điều 13 vnu_3626; cả hai lấy nhiều phần của vnu_1011 |
| tv2_037 | multi | E | 0.50 (1) | 0.50 (1) | thiếu Điều 16 “Học kỳ”: phần “học bổng” của câu hỏi lấn át |
| tv2_038 | multi | E | 1.00 (2) | 0.50 (2) | dense thiếu vnu_1011 (ngoại ngữ có tính vào điểm trung bình) |
| tv3_001 | fact | A | 0.00 (5) | 1.00 (1) | “điểm rèn luyện” có ở 51/224 chunk; BM25 chọn Điều học bổng nhắc rèn luyện nhiều lần |
| tv3_004 | fact | C | 1.00 (1) | 0.00 (4) | dense chọn các Điều cùng chủ đề rèn luyện (Điều 23, 25) thay vì Điều 27 “Sử dụng kết quả” |
| tv3_005 | number | A | 0.00 (4) | 1.00 (1) | “thang điểm” lặp nhiều ở các Điều chấm điểm học phần của vnu_3626 |
| tv3_006 | number | A | 0.00 (6) | 1.00 (1) | “xếp loại xuất sắc” có ở nhiều Điều khen thưởng, học bổng |
| tv3_017 | multi | E | 0.50 (3) | 0.00 (7) | cần suy luận qua 2 văn bản (cảnh cáo → rèn luyện tối đa trung bình → không đạt danh hiệu) |
| tv3_018 | multi | E | 0.00 (4) | 0.50 (1) | so sánh 2 văn bản; BM25 bị kéo sang học bổng (“xuất sắc”, “điểm”) |
| tv3_020 | multi | E | 0.50 (2) | 1.00 (2) | BM25 thiếu Điều 32 (dừng xét tốt nghiệp khi kỷ luật còn hiệu lực) |
