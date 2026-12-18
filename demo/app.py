"""Demo Gradio 2 tab: Extractive QA (XLM-R) & Chatbot Hỏi đáp Quy chế (RAG + LLM).

Tab 1 – Extractive QA : dán đoạn văn + câu hỏi -> XLM-R (qa/best_model) trích đoạn trả lời.
Tab 2 – Chatbot Quy chế: hội thoại nhiều lượt -> truy hồi top-k chunk (Dense / BM25)
                         -> Qwen2.5-Instruct sinh câu trả lời streaming có trích dẫn [n]
                         -> hiển thị trực tiếp văn bản / Điều nguồn bên cạnh.

Chạy ngay ở local (tự nhận qa/best_model + Qwen2.5 local trên GPU):
    python demo/app.py

Tuỳ chọn nâng cao:
    python demo/app.py --model_id Qwen/Qwen2.5-3B-Instruct --retriever dense
    python demo/app.py --mock   # chạy giả lập không tải mô hình
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.generation.generate import make_backend, read_jsonl  # noqa: E402
from rag.generation.prompts import (  # noqa: E402
    REFUSAL_TEXT,
    build_messages,
    extract_citations,
    format_chunk_header,
    is_refusal,
)

DEFAULT_NULL_THRESH = -0.8125
MOCK_NULL_THRESH = 0.3477  # chỉ dùng cho MockReader
DEFAULT_READER_DIR = ROOT / "qa" / "best_model"
DEFAULT_CHUNKS_FILE = ROOT / "data" / "corpus" / "chunks.jsonl"
DEFAULT_LOCAL_LLM = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"


# --------------------------------------------------------------------------- Tab 1
class ExtractiveReader:
    """XLM-R fine-tune (TV1). Dùng đúng hậu xử lý qa/postprocess.py như S6."""

    def __init__(self, model_dir, null_thresh=DEFAULT_NULL_THRESH, max_len=384, stride=128, device=None):
        import torch
        from transformers import AutoTokenizer
        from qa.modeling import SpanAwareDualHeadQA, load_qa_model
        from qa.preprocess import is_phobert_tokenizer

        self.torch = torch
        self.model_dir = str(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        model = load_qa_model(self.model_dir)
        self.is_dual = isinstance(model, SpanAwareDualHeadQA)
        if self.device == "cuda" and not self.is_dual:
            model = model.half()
        self.model = model.to(self.device).eval()
        if is_phobert_tokenizer(self.tok) and max_len > 256:
            max_len = 256
            stride = min(stride, 64)
        self.null_thresh, self.max_len, self.stride = null_thresh, max_len, stride

    def answer(self, question, context, null_thresh=None):
        from qa.postprocess import apply_null_threshold, postprocess_qa_predictions
        from qa.preprocess import convert_samples_to_features

        thr = self.null_thresh if null_thresh is None else null_thresh
        q = unicodedata.normalize("NFC", question)
        c = unicodedata.normalize("NFC", context)
        feats = convert_samples_to_features(
            [{"id": "x", "question": q, "context": c}],
            self.tok,
            max_len=self.max_len,
            stride=self.stride,
            use_sliding_window=True,
            is_training=False,
        )
        input_ids = self.torch.tensor([f["input_ids"] for f in feats], dtype=self.torch.long, device=self.device)
        attn_mask = self.torch.tensor([f["attention_mask"] for f in feats], dtype=self.torch.long, device=self.device)
        model_kwargs = {"input_ids": input_ids, "attention_mask": attn_mask}
        if self.is_dual:
            model_kwargs["context_mask"] = self.torch.tensor(
                [[o[0] >= 0 for o in f["offset_mapping"]] for f in feats],
                dtype=self.torch.bool,
                device=self.device,
            )
            model_kwargs["cls_index"] = self.torch.tensor(
                [int(f.get("cls_index", 0)) for f in feats],
                dtype=self.torch.long,
                device=self.device,
            )
        with self.torch.no_grad(), self.torch.amp.autocast(
            device_type="cuda", enabled=(self.device == "cuda" and self.is_dual)
        ):
            out = self.model(**model_kwargs)
        raw = (out.start_logits.float().cpu().numpy(), out.end_logits.float().cpu().numpy())
        win_l = out.window_logits.float().cpu().numpy() if getattr(out, "window_logits", None) is not None else None
        preds, diffs, nbest = postprocess_qa_predictions(
            [{"id": "x", "context": c}],
            feats,
            raw,
            n_best_size=20,
            max_answer_length=80,
            window_logits=win_l,
            win_rank_weight=getattr(self.model, "win_rank_weight", 0.5),
            noans_gamma=getattr(self.model, "best_gamma", 0.35),
        )
        diff = float(diffs.get("x", float("inf")))
        final = apply_null_threshold(preds, {"x": diff}, thr)["x"]
        return {
            "answer": final,
            "best_span": preds.get("x", ""),
            "null_score_diff": diff,
            "threshold": thr,
            "nbest": nbest.get("x", [])[:5],
        }


class MockReader:
    """Chọn câu trùng âm tiết nhiều nhất với câu hỏi – chỉ để thử giao diện, KHÔNG phải mô hình thật."""

    null_thresh = MOCK_NULL_THRESH
    device = "mock"

    def answer(self, question, context, null_thresh=None):
        qtok = set(re.findall(r"\w+", question.lower()))
        best, best_s = "", 0.0
        for sent in re.split(r"(?<=[.;?!])\s+", context.strip()):
            s = len(qtok & set(re.findall(r"\w+", sent.lower()))) / max(1, len(qtok))
            if s > best_s:
                best, best_s = sent.strip(), s
        thr = MOCK_NULL_THRESH if null_thresh is None else null_thresh
        diff = round(1.0 - 2 * best_s, 4)
        return {
            "answer": best if diff <= thr else "",
            "best_span": best,
            "null_score_diff": diff,
            "threshold": thr,
            "nbest": [],
        }


def run_tab1(reader, question, context, thr):
    if not (question or "").strip() or not (context or "").strip():
        return "Hãy nhập cả đoạn văn và câu hỏi.", ""
    r = reader.answer(question, context, thr)
    if r["answer"]:
        ans = f"### Đáp án trích xuất: **{r['answer']}**"
        ctx_html = html.escape(context)
        span = html.escape(r["answer"])
        ctx_html = (
            ctx_html.replace(
                span,
                f"<mark style='background-color:#1d4ed8;color:#ffffff;font-weight:600;padding:2px 6px;border-radius:4px'>{span}</mark>",
                1,
            )
            if span in ctx_html else ctx_html
        )
    else:
        ans = f"🚫 **_{REFUSAL_TEXT}_** _(mô hình dự đoán đoạn văn không chứa đáp án)_"
        ctx_html = html.escape(context)
    detail = (
        f"`null_score_diff` = **{r['null_score_diff']:.3f}** · "
        f"ngưỡng = **{r['threshold']:.3f}** _(diff > ngưỡng ⇒ từ chối)_"
    )
    if r["best_span"] and not r["answer"]:
        detail += f"\n\nỨng viên tốt nhất trước khi áp ngưỡng: “{r['best_span']}”"
    return ans + "\n\n" + detail, (
        "<div style='line-height:1.8;white-space:pre-wrap;padding:12px 14px;border-radius:8px;"
        f"border:1px solid rgba(128,128,128,0.3)'>{ctx_html}</div>"
    )


# --------------------------------------------------------------------------- Tab 2 (RAG Chatbot)
def _content_to_str(content) -> str:
    """Chuẩn hoá nội dung message của Gradio (str hoặc list block) về chuỗi thuần."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            elif hasattr(item, "text"):
                parts.append(str(item.text or ""))
        return "".join(parts)
    return str(content or "")


class RegulationQA:
    def __init__(
        self,
        chunks_file,
        retriever="dense",
        k=3,
        backend="hf",
        model_id=DEFAULT_LOCAL_LLM,
        max_new_tokens=220,
        dense_model="e5-base",
    ):
        import torch
        from rag.retrieval.bm25 import BM25Retriever

        self.chunks = read_jsonl(str(chunks_file))
        self.k = k
        self.default_retriever = retriever
        self.dense_model = dense_model
        # Với GPU <= 10 GB chạy LLM 7B, đặt encoder truy vấn Dense trên CPU (~25ms/câu nhờ cache .npy) để dành VRAM cho LLM
        low_vram_7b = (
            backend == "hf"
            and "7b" in (model_id or "").lower()
            and torch.cuda.is_available()
            and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) < 10.5
        )
        self._dense_device = "cpu" if low_vram_7b else None
        self._retrievers = {"bm25": BM25Retriever(self.chunks)}
        if retriever == "dense":
            from rag.retrieval.dense import DenseRetriever
            self._retrievers["dense"] = DenseRetriever(self.chunks, dense_model, device=self._dense_device)
        self.backend = make_backend(backend, model_id, max_new_tokens)
        self.backend_name = backend
        self.model_id = getattr(self.backend, "model_id", model_id)

    def get_retriever(self, name: Optional[str] = None):
        key = name or self.default_retriever
        if key not in self._retrievers:
            if key == "dense":
                from rag.retrieval.dense import DenseRetriever
                self._retrievers["dense"] = DenseRetriever(self.chunks, self.dense_model, device=self._dense_device)
            else:
                key = "bm25"
        return self._retrievers[key]

    def _prepare_turn(
        self,
        question: str,
        k: Optional[int] = None,
        retriever_name: Optional[str] = None,
    ):
        k = int(k or self.k)
        ret = self.get_retriever(retriever_name)
        hits = ret.search(question, k)
        chunks = [self.chunks[i] for i, _ in hits]
        scores = [s for _, s in hits]
        messages = build_messages(question, chunks, version="v2")
        return chunks, scores, messages

    def ask(
        self,
        question: str,
        k: Optional[int] = None,
        retriever_name: Optional[str] = None,
    ) -> Dict:
        chunks, scores, messages = self._prepare_turn(question, k, retriever_name)
        raw, _ = self.backend.generate(messages)
        return {
            "raw": raw,
            "chunks": chunks,
            "scores": scores,
            "refused": is_refusal(raw),
            "cited": extract_citations(raw),
        }

    def ask_stream(
        self,
        question: str,
        k: Optional[int] = None,
        retriever_name: Optional[str] = None,
    ) -> Tuple[List[Dict], List[float], Iterable[str]]:
        chunks, scores, messages = self._prepare_turn(question, k, retriever_name)
        return chunks, scores, self.backend.generate_stream(messages)


def render_sources(res: Dict) -> str:
    if not res.get("chunks"):
        return "_Không có nguồn._"
    cited = set(res.get("cited") or [])
    pending = res.get("pending", False)
    out = []
    for i, (ch, sc) in enumerate(zip(res["chunks"], res["scores"]), start=1):
        if pending:
            tag = "⏳ đang đối chiếu..."
        else:
            tag = "✅ được trích dẫn" if i in cited else "· không được trích dẫn"
        head = format_chunk_header(ch) or ch.get("doc_id", "")
        txt = " ".join((ch.get("text") or "").split())
        snippet = txt[:600] + ("…" if len(txt) > 600 else "")
        out.append(f"**[{i}] {head}** — điểm truy hồi `{sc:.3f}` — {tag}\n\n> {snippet}")
    return "\n\n---\n\n".join(out)


def format_final_bot_answer(raw: str) -> Tuple[str, bool, List[int]]:
    refused = is_refusal(raw)
    cited = extract_citations(raw)
    if refused:
        answer = (
            f"🚫 **{REFUSAL_TEXT}.**\n\n"
            "Hệ thống không tìm thấy căn cứ trong kho quy chế để trả lời câu hỏi này."
        )
    else:
        answer = raw.strip()
        if not cited:
            answer += "\n\n⚠️ _Câu trả lời không kèm trích dẫn [n] – hãy kiểm tra với nguồn bên cạnh._"
    return answer, refused, cited


def run_tab2(qa: RegulationQA, question: str, k: int):
    """Hàm tương thích ngược cho gọi đơn lẻ (single-turn)."""
    if not (question or "").strip():
        return "Hãy nhập câu hỏi.", ""
    res = qa.ask(question, int(k))
    answer, _, _ = format_final_bot_answer(res["raw"])
    return answer, render_sources(res)


def normalize_history(history: Optional[List]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for m in history or []:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
        txt = _content_to_str(m.get("content") if isinstance(m, dict) else getattr(m, "content", ""))
        if role in ("user", "assistant"):
            out.append({"role": role, "content": txt})
    return out


def user_submit_message(message: str, history: Optional[List]):
    clean = (message or "").strip()
    hist = normalize_history(history)
    if not clean:
        return "", hist
    hist.append({"role": "user", "content": clean})
    return "", hist


def bot_stream_reply(
    qa: RegulationQA,
    history: Optional[List],
    retriever_name: str,
    k: int,
):
    hist = normalize_history(history)
    if not hist or hist[-1]["role"] != "user":
        yield hist, "_Hãy nhập câu hỏi vào khung chat để bắt đầu._"
        return

    question = hist[-1]["content"].strip()
    chunks, scores, stream = qa.ask_stream(
        question,
        k=int(k),
        retriever_name=retriever_name,
    )
    prelim_sources = render_sources({"chunks": chunks, "scores": scores, "cited": [], "pending": True})
    yield hist + [{"role": "assistant", "content": "⏳ _Đang đọc tài liệu và sinh câu trả lời..._"}], prelim_sources

    raw_parts: List[str] = []
    for piece in stream:
        raw_parts.append(piece)
        cur = "".join(raw_parts).strip()
        if cur:
            yield hist + [{"role": "assistant", "content": cur}], prelim_sources

    raw = "".join(raw_parts).strip()
    final_answer, refused, cited = format_final_bot_answer(raw)
    final_sources = render_sources({
        "chunks": chunks,
        "scores": scores,
        "refused": refused,
        "cited": cited,
    })
    yield hist + [{"role": "assistant", "content": final_answer}], final_sources


# --------------------------------------------------------------------------- UI
EX_CONTEXT = (
    "Đại học Quốc gia Hà Nội được thành lập năm 1993 trên cơ sở sắp xếp lại ba trường đại học "
    "lớn ở Hà Nội. Trụ sở chính đặt tại Cầu Giấy, Hà Nội."
)
EX_Q1 = [
    "Đại học Quốc gia Hà Nội được thành lập năm nào?",
    "Trụ sở chính của Đại học Quốc gia Hà Nội đặt ở đâu?",
    "Ai là hiệu trưởng đầu tiên?",
]
EX_Q2 = [
    "Sinh viên bị cảnh báo học tập khi nào?",
    "Điều kiện để được xét tốt nghiệp là gì?",
    "Đạt từ bao nhiêu điểm rèn luyện thì được xếp loại xuất sắc?",
    "Mức học bổng khuyến khích học tập loại giỏi được quy định thế nào?",
    "Học phí học kỳ hè là bao nhiêu?",
]


def build_ui(reader, qa: RegulationQA):
    import gradio as gr

    reader_tag = (
        f"XLM-R (`{Path(reader.model_dir).name}`, {reader.device.upper()})"
        if isinstance(reader, ExtractiveReader)
        else "MockReader (giả lập)"
    )
    llm_tag = f"`{qa.model_id}`" if qa.backend_name != "mock" else "`MockBackend`"

    with gr.Blocks(title="Hỏi đáp tiếng Việt – Extractive QA & Chatbot RAG") as demo:
        gr.Markdown(
            "# 🎓 Hệ thống Hỏi đáp Tiếng Việt: Extractive QA & Chatbot RAG\n"
            f"**Đề tài 10** · Reader Tab 1: **{reader_tag}** · "
            f"LLM Chatbot Tab 2: **{llm_tag}** · Kho tài liệu: **{len(qa.chunks)} điều khoản quy chế**"
        )

        with gr.Tab("1. Chatbot Hỏi đáp Quy chế (RAG + LLM)"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        value=[],
                        label="Chatbot Tư vấn Quy chế ĐHQGHN & Trường ĐH Công nghệ",
                        height=480,
                        placeholder=(
                            "💬 Đặt câu hỏi về quy chế đào tạo, cảnh báo học vụ, điểm rèn luyện, "
                            "học bổng, khen thưởng - kỷ luật..."
                        ),
                        buttons=["copy"],
                    )
                    with gr.Row():
                        chat_input = gr.Textbox(
                            placeholder="Nhập câu hỏi về quy chế (nhấn Enter hoặc bấm Gửi)...",
                            show_label=False,
                            scale=5,
                            container=False,
                        )
                        send_btn = gr.Button("Gửi", variant="primary", scale=1)
                        clear_btn = gr.Button("Xoá hội thoại", variant="secondary", scale=1)

                    gr.Examples(
                        examples=[[x] for x in EX_Q2],
                        inputs=[chat_input],
                        label="Câu hỏi mẫu (bấm để chọn, sau đó nhấn Enter / Gửi)",
                    )

                with gr.Column(scale=2):
                    with gr.Accordion("⚙️ Cấu hình truy hồi", open=True):
                        ret_radio = gr.Radio(
                            choices=[("Dense (multilingual-e5-base)", "dense"), ("BM25 (Okapi + pyvi)", "bm25")],
                            value=qa.default_retriever,
                            label="Phương pháp truy hồi (Retriever)",
                        )
                        kk = gr.Slider(
                            1, 5, value=qa.k, step=1,
                            label="Số đoạn điều khoản truy hồi (top-k)",
                        )
                    gr.Markdown("### 📄 Điều khoản nguồn truy hồi")
                    src = gr.Markdown(
                        "_Các đoạn quy chế được truy hồi và trạng thái trích dẫn `[1]`, `[2]` sẽ hiển thị tại đây._"
                    )

            def _respond(h, r, k):
                yield from bot_stream_reply(qa, h, r, k)

            submit_ev = chat_input.submit(
                user_submit_message,
                inputs=[chat_input, chatbot],
                outputs=[chat_input, chatbot],
                queue=False,
            )
            submit_ev.then(
                _respond,
                inputs=[chatbot, ret_radio, kk],
                outputs=[chatbot, src],
            )

            click_ev = send_btn.click(
                user_submit_message,
                inputs=[chat_input, chatbot],
                outputs=[chat_input, chatbot],
                queue=False,
            )
            click_ev.then(
                _respond,
                inputs=[chatbot, ret_radio, kk],
                outputs=[chatbot, src],
            )

            clear_btn.click(
                lambda: ([], "_Đã xoá lịch sử trò chuyện. Hãy đặt câu hỏi mới._"),
                outputs=[chatbot, src],
                queue=False,
            )

        with gr.Tab("2. Extractive QA (XLM-R)"):
            ctx = gr.Textbox(label="Đoạn văn ngữ cảnh", lines=7, value=EX_CONTEXT)
            q1 = gr.Textbox(label="Câu hỏi", value=EX_Q1[0])
            thr = gr.Slider(
                -5, 5,
                value=getattr(reader, "null_thresh", DEFAULT_NULL_THRESH),
                step=0.01,
                label="Ngưỡng null (cao hơn ⇒ ít từ chối hơn; mặc định -0.8125 theo Validation)",
            )
            b1 = gr.Button("Trích xuất đáp án", variant="primary")
            out1 = gr.Markdown()
            hl = gr.HTML(label="Đoạn văn (đáp án được tô sáng)")
            b1.click(lambda q, c, t: run_tab1(reader, q, c, t), [q1, ctx, thr], [out1, hl])
            q1.submit(lambda q, c, t: run_tab1(reader, q, c, t), [q1, ctx, thr], [out1, hl])
            gr.Examples([[x] for x in EX_Q1], inputs=[q1], label="Câu hỏi mẫu")

        gr.Markdown("_Lưu ý: câu trả lời do mô hình sinh từ kho quy chế, luôn đối chiếu với văn bản gốc ở mục Điều khoản nguồn._")
    return demo


def main(argv=None):
    default_reader = str(DEFAULT_READER_DIR) if (DEFAULT_READER_DIR / "config.json").exists() else None
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="không tải mô hình; chạy giả lập cả 2 tab")
    p.add_argument("--reader_dir", default=default_reader, help="thư mục best_model XLM-R (mặc định: qa/best_model)")
    p.add_argument("--null_thresh", type=float, default=DEFAULT_NULL_THRESH)
    p.add_argument("--chunks_file", default=str(DEFAULT_CHUNKS_FILE))
    p.add_argument("--retriever", choices=["bm25", "dense"], default="dense")
    p.add_argument("--generator", choices=["hf", "mock"], default="hf")
    p.add_argument("--model_id", default=DEFAULT_LOCAL_LLM,
                   help=f"Hugging Face model ID cho LLM local (mặc định: {DEFAULT_LOCAL_LLM})")
    p.add_argument("--max_new_tokens", type=int, default=220)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--share", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args(argv)

    model_id = a.model_id
    if a.mock:
        reader, gen = MockReader(), "mock"
    else:
        import torch

        gen = a.generator
        reader_device = None
        if gen == "hf" and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            free_gib, total_gib = free_b / (1024 ** 3), total_b / (1024 ** 3)
            if "7b" in model_id.lower():
                if total_gib < 10.5:
                    # Dành trọn VRAM GPU 8 GB cho LLM 7B; XLM-R chạy trên CPU (~0.1s/câu)
                    reader_device = "cpu"
                if free_gib < 5.5 and model_id == DEFAULT_LOCAL_LLM and free_gib >= 2.5:
                    print(
                        f"[WARN] VRAM GPU trống hiện chỉ còn {free_gib:.1f} GiB (cần ≥5.5 GiB cho bản 7B; "
                        "có thể đang có ứng dụng/phiên demo khác dùng GPU). Tự động chuyển sang "
                        "unsloth/Qwen2.5-3B-Instruct-bnb-4bit để tránh tràn VRAM.",
                        file=sys.stderr,
                    )
                    model_id = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"

        if a.reader_dir and Path(a.reader_dir).exists():
            print(f"[INFO] Đang nạp XLM-R ExtractiveReader từ: {a.reader_dir} (device={reader_device or 'auto'}) ...",
                  flush=True)
            reader = ExtractiveReader(a.reader_dir, a.null_thresh, device=reader_device)
        else:
            print("[WARN] Không tìm thấy thư mục XLM-R (--reader_dir); Tab Extractive QA tạm dùng MockReader.",
                  file=sys.stderr)
            reader = MockReader()

    print(f"[INFO] Đang khởi tạo Chatbot RAG (retriever={a.retriever}, generator={gen}, model={model_id}) ...",
          flush=True)
    qa = RegulationQA(
        a.chunks_file,
        retriever=a.retriever,
        k=a.k,
        backend=gen,
        model_id=model_id,
        max_new_tokens=a.max_new_tokens,
    )
    ui = build_ui(reader, qa)
    ui.queue().launch(share=a.share, server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
