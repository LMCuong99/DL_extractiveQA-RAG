# Đề tài 10 – Hỏi đáp tiếng Việt: Extractive QA & RAG

- **Extractive QA** trên UIT-ViQuAD 2.0 (XLM-R), đánh giá EM/F1 — *TV1*
- **RAG** trên kho quy chế của ĐHQGHN / Trường ĐH Công nghệ: retriever BM25 và dense, đánh giá Recall@k, MRR — *TV2*
- **Sinh câu trả lời bằng LLM và đánh giá ảo giác** — *TV3*

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Mọi lệnh bên dưới chạy từ thư mục gốc của repo.

## Cấu trúc

```
data/
  viquad.py                    # tải taidng/UIT-ViQuAD2.0 từ HF, chuẩn hóa NFC, chia theo bài viết
  corpus/sources.csv           # danh sách văn bản + link PDF (PDF không đưa vào repo)
  corpus/ocr_fixes.tsv         # bảng sửa lỗi OCR (áp dụng tự động)
  corpus/manual/               # trang chép tay thay cho OCR (bảng phụ lục)
  corpus/text/*.txt            # văn bản đã làm sạch (đầu ra của parse_pdf)
  corpus/chunks*.jsonl         # các cách chia đoạn
  rag_test/                    # bộ câu hỏi test RAG + hướng dẫn soạn câu hỏi
qa/
  preprocess.py, postprocess.py, qa_metrics.py, train.py, error_analysis.py
  test/                        # unit test tiền xử lý, hậu xử lý và EM/F1
rag/
  corpus/         download.py, parse_pdf.py, chunk.py
  retrieval/      text.py, bm25.py, dense.py, gold.py, eval_retrieval.py, export_topk.py
  generation/     prompts.py, generate.py
  hallucination/  annotate_guideline.md, annotation.py, nli_judge.py, analyze.py
demo/             app.py (Gradio 2 tab: Extractive QA & Hỏi đáp quy chế)
scripts/          table.py, run_s6_extractive.py, retrieval_tables.py, retrieval_errors.py, hallucination_breakdown.py, main_table.py, nli_vs_human.py, plot_figures.py
results/          qa/ (run/, error_report.json, qa_examples.md, TABLES.md), retrieval/, rag/, hallucination/, figures/
report/           tv2_retrieval.tex, tv2_refs.bib, tv3_hallucination.tex, demo_figure.tex
tests/            test_retrieval.py, test_hallucination.py, test_nli_judge.py, test_rag_tv3.py
```

## RAG – Kho tài liệu (TV2)

Kho gồm 6 văn bản, khoảng 43.000 từ, chia thành 224 chunk theo Điều:

| doc_id | Văn bản | Cách lấy chữ |
|---|---|---|
| vnu_3626 | Quy chế đào tạo đại học tại ĐHQGHN (3626/QĐ-ĐHQGHN, 2022) | OCR (scan 53 trang) |
| vnu_32 | Quy chế Công tác sinh viên tại ĐHQGHN (32/QĐ-ĐHQGHN, 2017) | OCR (scan 28 trang) + chép tay phụ lục |
| vnu_1011 | Hướng dẫn tổ chức đào tạo học phần ngoại ngữ, chuẩn đầu ra ngoại ngữ (1011/HD-ĐHQGHN, 2023) | lớp chữ PDF |
| uet_1931 | Quy định xét, cấp học bổng KKHT – Trường ĐHCN (2026) | lớp chữ PDF |
| uet_798 | Quy định khen thưởng sinh viên – Trường ĐHCN (2023) | lớp chữ PDF |
| uet_dc2025 | Điều chỉnh quy định khen thưởng (2025) | lớp chữ PDF |

```bash
python -m rag.corpus.download                     # tải PDF vào data/pdfs/
python -m rag.corpus.parse_pdf                    # PDF -> data/corpus/text/*.txt
python -m rag.corpus.chunk                        # chia theo Điều -> data/corpus/chunks.jsonl
python -m rag.corpus.chunk --mode window --max-words 150   # cho ablation
python -m rag.corpus.chunk --mode window --max-words 300
```

- **OCR**: dùng EasyOCR tiếng Việt (GPU, khoảng 6 giây/trang). Kết quả OCR thô được cache theo từng trang trong `data/cache/ocr/`, nên khi bị ngắt giữa chừng sẽ chạy tiếp từ trang dở. Các lỗi có hệ thống (`dào`→`đào`, `chưong`→`chương`, `/`→`l`, …) được sửa qua `data/corpus/ocr_fixes.tsv`. Danh sách lỗi `d`/`đ` được lập bằng thống kê: những từ chỉ xuất hiện trong bản OCR mà không có trong các văn bản có lớp chữ. Bảng phụ lục khung kỷ luật của `vnu_32` OCR không đọc được nên đã chép tay vào `data/corpus/manual/`.
- **Làm sạch**: bỏ số trang, bỏ header/footer lặp lại, nối các dòng bị ngắt thành đoạn, bỏ phần "Nơi nhận"/chữ ký.
- **Chia đoạn theo Điều**: mỗi Điều là một chunk; Điều dài hơn 300 từ thì cắt thành nhiều phần gối nhau 50 từ, mỗi phần giữ tiêu đề "Điều N." ở đầu. Văn bản không chia Điều (`vnu_1011`) thì chia theo mục cấp 1. Phần Quyết định ban hành và phần Quy chế được tách riêng (`p0`, `p1`) vì đều đánh số từ Điều 1. Phần đính kèm sau chữ ký mà không mở đầu bằng Điều (văn bản sửa đổi `uet_dc2025`) được giữ thành một khối phụ lục. `gold.py` báo lỗi nếu một đoạn trích của bộ câu hỏi không thuộc chunk nào. Mỗi chunk lưu metadata: văn bản, chương, Điều, tiêu đề, cùng vị trí ký tự trong file `.txt`.

## RAG – Truy hồi (TV2)

```bash
python -m rag.retrieval.gold data/rag_test/questions_tv2.jsonl --write    # kiểm tra evidence, điền gold_chunks
python -m rag.retrieval.eval_retrieval --retriever bm25 --errors 10
python -m rag.retrieval.eval_retrieval --retriever dense --model e5-base
python -m rag.retrieval.eval_retrieval --retriever dense --model bkai
python scripts/retrieval_tables.py           # tái tạo mọi bảng -> results/retrieval/TABLES.md
python scripts/retrieval_errors.py results/retrieval/<kết quả>.json      # xuất câu sai để phân tích
```

- **BM25**: `rank_bm25` (Okapi), tách từ bằng pyvi, chữ thường; k1 = 1.5, b = 0.75. Nội dung được đánh chỉ mục gồm tên văn bản, tiêu đề Điều và nội dung.
- **Dense**: bi-encoder qua `sentence-transformers` + FAISS `IndexFlatIP` trên vector đã chuẩn hóa L2, nên inner product chính là cosine. Mô hình `intfloat/multilingual-e5-base` dùng tiền tố `query:` / `passage:`. Mô hình `bkai-foundation-models/vietnamese-bi-encoder` dựa trên PhoBERT, cần tách từ bằng pyvi và giới hạn 256 token.
- **Đánh giá**: Recall@1/3/5/10 và MRR@10, chỉ tính trên câu có đáp án trong kho. Đáp án vàng là **đoạn trích nguyên văn (evidence)**: một chunk được tính là đúng nếu phủ ít nhất 50% đoạn trích. Nhờ vậy cùng một bộ câu hỏi dùng được cho mọi cách chia đoạn. Câu cần nhiều evidence thì Recall@k là tỉ lệ evidence được lấy về.

Định dạng bộ câu hỏi và quy tắc soạn: [data/rag_test/HUONG_DAN_SOAN_CAU_HOI.md](data/rag_test/HUONG_DAN_SOAN_CAU_HOI.md).

### Kết quả truy hồi dùng chung cho phần sinh câu trả lời

```bash
python -m rag.retrieval.export_topk      # -> results/retrieval/retrieval_top10.jsonl + recall_by_k.csv
```

`retrieval_top10.jsonl` chứa top-10 của **mọi** câu hỏi (cả câu ngoài kho) cho `bm25` (S1) và `dense` = e5-base (S2, S4, S5, S6), đúng định dạng mà `rag/generation/generate.py` đọc qua `--retrieval`. `recall_by_k.csv` là Recall@k với k = 1..10 (ablation k).

### Gán nhãn và phân tích ảo giác (phần TV2)

```bash
# 1. Tạo bảng gán nhãn từ câu trả lời của S0, S2, S3
python -m rag.hallucination.annotation make --gen results/rag/generations.jsonl
# 2. Mỗi người gán nhãn file sheet_<TVx>.csv của mình (nhập vào Google Sheet), tải về dạng CSV
#    và lưu vào results/hallucination/annotation/labels/<TVx>.csv
python -m rag.hallucination.annotation check        # nhãn thiếu, mã sai, mục chung hoà phiếu
python -m rag.hallucination.annotation trial --gen results/rag/generations.jsonl   # 15 mục gán thử (S1, S4), không trùng câu của bảng chính
# 3. Tỉ lệ ảo giác theo loại câu hỏi, theo hit/miss của retriever; rồi vẽ hình
python scripts/hallucination_breakdown.py --gen results/rag/generations.jsonl results/rag/s6_bm25_k3.jsonl results/rag/s6_dense_k3.jsonl
python scripts/plot_figures.py                      # -> results/figures/*.pdf
```

- Chọn 60 câu (phân tầng theo loại, ít nhất 15 câu ngoài kho) × 3 cấu hình = 180 câu trả lời. 30 câu trả lời cả 3 người cùng gán (để tính kappa), 150 câu còn lại chia đều, mỗi người nhận đủ cả 3 cấu hình.
- Bảng của người gán không có tên cấu hình, mã mục được cấp sau khi xáo trộn. Ánh xạ nằm trong `key.csv`: **không mở file này trước khi gán xong**. S0 vẫn nhận ra được vì không có ngữ cảnh, và S3 thường chỉ có 1 đoạn: hai điểm này được ghi vào Limitations.
- Mục chung: lấy nhãn đa số. Mục hoà phiếu thì cả nhóm bàn rồi ghi nhãn chốt vào `labels/final.csv` (cột `ma_muc, nhan, trich_dan_sai`).
- Tỉ lệ ảo giác = (nhãn 3 + nhãn 4) / số câu trả lời. "Hit" nghĩa là ngữ cảnh đưa cho LLM có ít nhất một chunk vàng.

## Extractive QA (TV1)

Fine-tune `xlm-roberta-base` trên bộ dữ liệu tiếng Việt **UIT-ViQuAD 2.0** (`taidng/UIT-ViQuAD2.0`, có câu hỏi không có đáp án), chia theo bài viết với `seed=42` (0% rò rỉ bài viết giữa 3 tập):

| Tập dữ liệu | Bài viết | Đoạn văn | Tổng câu hỏi | Có đáp án (HasAns) | Không đáp án (NoAns) | % NoAns |
|---|---:|---:|---:|---:|---:|---:|
| Train (90% train gốc) | 124 | 3.588 | 24.932 | 16.875 | 8.057 | 32.32% |
| Validation (10% train gốc) | 14 | 513 | 3.522 | 2.363 | 1.159 | 32.91% |
| Test (Official Dev, độc lập) | 19 | 557 | 3.814 | 2.653 | 1.161 | 30.44% |

### Chuẩn bị dữ liệu, huấn luyện và đánh giá

Sau khi chuẩn bị dữ liệu bằng `python data/viquad.py`, chạy ba thí nghiệm với cùng backbone XLM-R, learning rate và seed để so sánh ảnh hưởng của từng cải tiến.

```bash
python qa/train.py --baseline --lr 5e-5
python qa/train.py --dual_head --lr 5e-5
python qa/train.py --rdrop --lr 5e-5
```

| Cờ | Cấu hình huấn luyện | Thư mục kết quả mặc định |
|---|---|---|
| `--baseline` | QA một đầu, cũng là mặc định khi chạy từ backbone gốc | `outputs/xlmr_v2` |
| `--dual_head` | Dự đoán span kết hợp phân loại cửa sổ 3 lớp | `outputs/xlmr_v2_dual_head` |
| `--rdrop` | QA một đầu với R-Drop, mặc định `--rdrop_alpha 0.5` | `outputs/xlmr_v2_rdrop` |

Mỗi lần chạy lưu Val/Test EM và F1 vào `metrics_summary.json` trong thư mục tương ứng. Cả ba cấu hình chọn ngưỡng từ chối trên toàn bộ tập validation. Dual-head chọn thêm trọng số kết hợp hai đầu trên cùng tập này. Khi chấm test, mô hình dùng các giá trị đã chọn. Để đánh giá lại một lần chạy, thêm `--eval_only` vào lệnh tương ứng.

```bash
# 1. Tải UIT-ViQuAD 2.0 từ Hugging Face, chuẩn hóa NFC và chia tập -> data/processed/*.jsonl
python data/viquad.py

# 2. Huấn luyện mô hình tốt nhất (Vòng 1: lr in {2e-5, 3e-5, 5e-5}; batch hiệu dụng 16, cosine, 4 epoch)
python qa/train.py \
  --model_name xlm-roberta-base \
  --lr 5e-5 --epochs 4 --batch_size 8 --grad_accum 2 \
  --max_len 384 --stride 128 --max_answer_length 80 \
  --output_dir outputs/run1_xlmr_lr5e-5_ep4_len384 \
  --run_name run1_xlmr_lr5e-5_ep4_len384

# 3. Ablation Vòng 2 (max_len=512 và tắt sliding window) + So sánh với PhoBERT-base-v2 (max_len=256, stride=64)
python qa/train.py --model_name xlm-roberta-base --lr 5e-5 --epochs 4 --batch_size 4 --grad_accum 4 --max_len 512 --stride 128 --max_answer_length 80 --output_dir outputs/run2_xlmr_lr5e-5_ep4_len512 --run_name run2_xlmr_lr5e-5_ep4_len512
python qa/train.py --model_name xlm-roberta-base --lr 5e-5 --epochs 4 --batch_size 8 --grad_accum 2 --max_len 384 --no_sliding_window --max_answer_length 80 --output_dir outputs/run2_xlmr_lr5e-5_ep4_nosw --run_name run2_xlmr_lr5e-5_ep4_nosw
python qa/train.py --model_name vinai/phobert-base-v2 --lr 5e-5 --epochs 4 --batch_size 8 --grad_accum 2 --max_len 256 --stride 64 --max_answer_length 80 --output_dir outputs/run_phobert_lr5e-5_ep4_len256 --run_name run_phobert_lr5e-5_ep4_len256

# 4. Chỉ đánh giá lại từ checkpoint (không ghi đè metrics_summary.json cũ)
python qa/train.py --eval_only --output_dir outputs/run1_xlmr_lr5e-5_ep4_len384

# 5. Phân tích lỗi QA + tự động vẽ biểu đồ -> results/qa/error_report.json, error_examples.json, results/figures/qa_error_analysis.png
python qa/error_analysis.py --pred_file outputs/run1_xlmr_lr5e-5_ep4_len384/eval_test_predictions.json --out_dir results/qa

# 6. Dùng XLM-R làm Extractive Reader trong RAG (cấu hình S6, top-3 chunks)
python scripts/run_s6_extractive.py --model_dir outputs/run1_xlmr_lr5e-5_ep4_len384/best_model --config_name S6 --retriever dense --top_k 3
python scripts/run_s6_extractive.py --model_dir outputs/run1_xlmr_lr5e-5_ep4_len384/best_model --config_name S6_bm25 --retriever bm25 --top_k 3

# 7. Tái tạo toàn bộ bảng kết quả & mã LaTeX -> results/qa/TABLES.md
python scripts/table.py
```

Với checkpoint cũ, chạy bước 4 cùng `max_len`, `stride`, chế độ cửa sổ và bộ dữ liệu của run gốc. `eval_metrics_summary.json` chứa ngưỡng mới chọn trên validation và điểm test. S6 ưu tiên đọc tệp này bên cạnh `best_model/`, kể cả trọng số kết hợp hai đầu nếu có. Tên tệp kết quả S6 có tên mô hình và mã nhận diện đường dẫn checkpoint. Khi chấm NLI hoặc phân tích ảo giác cho lần chạy mới, dùng đường dẫn predictions mà S6 in ở cuối.

- **Phần tự cài đặt**: `qa/preprocess.py` (sliding window với `doc_stride`, ánh xạ vị trí ký tự sang token qua `offset_mapping` cho XLM-R, bộ tách từ `pyvi` + ánh xạ ngược BPE `@@` về vị trí ký tự gốc cho `PhoBERT` vốn không có fast tokenizer, gán nhãn `<s>`/CLS cho câu NoAns và cửa sổ không chứa đáp án, mask offset ngoài context về `(-1, -1)`), `qa/postprocess.py` (chuẩn hóa `log_softmax` trên `CLS + context`, tính `window_null_diff` theo từng cửa sổ, giới hạn `max_answer_length=80`), `qa/qa_metrics.py` (chuẩn hóa NFC/chữ thường/dấu câu tiếng Việt, tính EM/F1 tách riêng HasAns/NoAns và quét chính xác ngưỡng $\tau_{\text{null}}$ trong $O(N \log N)$), `SaveBestByValF1Callback` trong `qa/train.py` (chọn checkpoint theo **Val F1** sau mỗi epoch thay vì `eval_loss`, ghi log lên TensorBoard và `epoch_history.json`).
- **Phần dùng thư viện**: backbone `AutoModelForQuestionAnswering`, fast tokenizer `AutoTokenizer` và `Trainer` của Hugging Face `transformers`; tải dữ liệu qua `datasets`.
- **Kết quả chính** (chi tiết mọi bảng xem [results/qa/TABLES.md](results/qa/TABLES.md), ví dụ đúng/sai xem [results/qa/qa_examples.md](results/qa/qa_examples.md), biểu đồ lỗi xem [results/figures/qa_error_analysis.png](results/figures/qa_error_analysis.png)):
  - Cấu hình tốt nhất theo Validation: `run1_xlmr_lr5e-5_ep4_len384` ($\tau_{\text{null}} = -0.8125$) đạt **Val EM 51.65 / Val F1 64.92**, **Test EM 54.30 / Test F1 62.48** (HasAns EM/F1: `49.64 / 61.41`, NoAns Acc: `64.94%`).
  - Reader S6 trên bộ 124 câu RAG quy chế: **Dense** đạt Overall Token-F1 `35.32`, từ chối đúng câu ngoài kho **90.62%**; **BM25** đạt Overall Token-F1 `36.61`, từ chối đúng câu ngoài kho **93.75%**.
- **Trọng số mô hình (`best_model/`)**: không đưa lên Git; lưu ngoài tại(https://drive.google.com/drive/folders/1hSrIT3I4ZPnIIMsA_RrOnXZWVoM7utE7?usp=sharing).

## Sinh câu trả lời, đánh giá ảo giác & Demo (TV3)

- **Mô hình sinh**: `Qwen/Qwen2.5-7B-Instruct` lượng tử hóa 4-bit NF4 (`bitsandbytes`), giải mã greedy (`do_sample=False`, `max_new_tokens=200`) để tái lập được kết quả.
- **Prompt (`rag/generation/prompts.py`)**: `v2` (chỉ dựa trên ngữ cảnh, trích dẫn `[1]`, `[2]`, từ chối bằng câu cố định *"Không tìm thấy thông tin trong tài liệu"*) cho `S0–S4`; `v1` (không lệnh từ chối, không bắt trích dẫn) cho `S5`.
- **Ma trận 7 cấu hình (`S0–S6`)**: `S0` (closed-book), `S1` (BM25 top-3), `S2` (Dense `e5-base` top-3), `S3` (Oracle chunk vàng), `S4` (Dense top-5), `S5` (Dense top-3 + prompt v1), `S6` (Dense top-3 + XLM-R extractive reader).
- **Chấm ảo giác tự động (`rag/hallucination/nli_judge.py`, phần tự cài)**: tách câu trả lời thành từng câu, ghép câu hỏi vào giả thuyết với câu ngắn (`--question-mode short`), cắt chunk thành cửa sổ 110 từ, chấm entailment bằng `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` ở ngưỡng $\tau = 0.2$ (`agg=max`).

```bash
# 1. Chuẩn bị file đầu vào (nếu chạy trên Kaggle/Colab độc lập)
python scripts/tv3_prepare_inputs.py

# 2. Sinh câu trả lời cho S0–S5 (cần GPU, dùng retrieval dùng chung của TV2)
python -m rag.generation.generate --test outputs/rag_inputs/test.jsonl --chunks data/corpus/chunks.jsonl --retrieval results/retrieval/retrieval_top10.jsonl --out results/rag/generations.jsonl --backend hf

# 3. Chấm tự động bằng NLI judge (S0–S5 + S6)
python -m rag.hallucination.nli_judge judge --gen results/rag/generations.jsonl results/rag/s6_dense_k3.jsonl --chunks data/corpus/chunks.jsonl --test data/rag_test/*.jsonl --out results/hallucination/nli_all_S0_S6.jsonl --backend hf --tau 0.2 --agg max --question-mode short --window-words 110

# 4. Tái tạo bảng chính ảo giác (S0–S6) & bảng đối chiếu NLI vs nhãn người
python scripts/main_table.py          # -> results/hallucination/MAIN_TABLE.md, MAIN_TABLE.tex
python scripts/nli_vs_human.py        # -> results/hallucination/NLI_VS_HUMAN.md

# 5. Chạy Demo Gradio 2 tab (Chatbot Hỏi đáp quy chế RAG + Extractive QA XLM-R)
python demo/app.py                    # chạy local đầy đủ (tự nhận qa/best_model + Qwen2.5-7B 4-bit + Dense e5-base)
.\run_demo.bat                        # hoặc chạy 1 chạm trên Windows
python demo/app.py --mock             # chế độ giả lập nhanh, không cần GPU
```

- **Kết quả chính** (chi tiết xem [results/hallucination/MAIN_TABLE.md](results/hallucination/MAIN_TABLE.md), [results/hallucination/NLI_VS_HUMAN.md](results/hallucination/NLI_VS_HUMAN.md), [results/hallucination/BREAKDOWN.md](results/hallucination/BREAKDOWN.md)):
  - Tỉ lệ ảo giác (nhãn người, $n=60$): giảm từ **56.7%** (`S0` closed-book) xuống **11.7%** (`S2` Dense top-3) và **10.0%** (`S3` Oracle); với `S2`, khi retriever hit chỉ ảo giác **8.3%** (3/36), khi miss lên tới **44.4%** (4/9).
  - Khả năng từ chối câu ngoài kho ($n=32$): `S2`/`S4` đạt **96.9%**, `S1` đạt **93.8%**, `S5` (bỏ lệnh từ chối) tụt xuống **0.0%**.
  - Đối chiếu NLI judge với nhãn người (135 câu không từ chối có nhãn 1–4): ở $\tau = 0.2$, Accuracy **0.733**, Cohen $\kappa = 0.333$ (Precision 0.739, Recall 0.362); ở $\tau = 0.5$, $\kappa = 0.411$ (Recall 0.660).

## Kiểm thử

```bash
python -m pytest -q tests
python -m unittest discover -s qa/test -v
```
