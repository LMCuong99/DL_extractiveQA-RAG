"""Chạy cấu hình S6: dùng XLM-R đã fine-tune làm Extractive Reader trên top-k chunks.

Ví dụ chạy trên Colab:
    PYTHONPATH=. python scripts/run_s6_extractive.py \
        --model_dir /content/drive/MyDrive/QA_RAG_Project/checkpoint/xlmr_run2_lr5e5_ep3_len384/best_model \
        --retriever dense --top_k 3
"""
import argparse
import glob
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qa.modeling import SpanAwareDualHeadQA, load_qa_model  # noqa: E402
from qa.postprocess import apply_null_threshold, postprocess_qa_predictions  # noqa: E402
from qa.preprocess import convert_samples_to_features, is_phobert_tokenizer  # noqa: E402
from rag.generation.generate import score_row  # noqa: E402
from rag.generation.prompts import REFUSAL_TEXT  # noqa: E402


def load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reader_settings(model_dir, model, model_id=None, null_thresh=None):
    """Dùng cùng lần đánh giá để lấy tau, gamma và trọng số xếp hạng cửa sổ."""
    checkpoint = Path(model_dir).resolve()
    parent = checkpoint.parent
    is_dual = isinstance(model, SpanAwareDualHeadQA)
    gamma = model.best_gamma if is_dual else None
    rank_weight = model.win_rank_weight if is_dual else 0.5
    training_file = parent / "metrics_summary.json"
    eval_file = parent / "eval_metrics_summary.json"
    train_meta = json.loads(training_file.read_text(encoding="utf-8")) if training_file.is_file() else {}
    metadata = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.is_file() else {}
    # Một lần eval_only có thể ghi kết quả vào thư mục của một checkpoint khác.
    eval_config = metadata.get("config", {})
    if eval_config.get("model_name"):
        source = Path(eval_config["model_name"]).resolve()
        # Khi sao chép cả run sang máy khác, đường dẫn cũ vẫn trỏ tới best_model của run đó.
        saved_dir = eval_config.get("output_dir")
        moved_run = saved_dir and checkpoint.name == "best_model" and source == (Path(saved_dir) / "best_model").resolve()
        if source != checkpoint and not moved_run:
            metadata = {}
    incomplete = False
    for entry in (metadata, train_meta):
        if entry.get("best_null_threshold") is None:
            continue
        if is_dual and entry.get("best_dual_gamma") is None:
            incomplete = True
            continue
        if not is_dual and entry.get("best_dual_gamma") is not None:
            continue
        if null_thresh is None:
            null_thresh = float(entry["best_null_threshold"])
        if is_dual:
            gamma = float(entry["best_dual_gamma"])
            saved_rank_weight = entry.get("config", {}).get("win_rank_weight")
            if saved_rank_weight is not None:
                rank_weight = float(saved_rank_weight)
        break
    if null_thresh is None:
        if incomplete:
            raise ValueError("Thiếu best_dual_gamma đi cùng best_null_threshold. Hãy chạy lại --eval_only.")
        null_thresh = 0.0
    if not math.isfinite(null_thresh) or (is_dual and not (0 <= gamma <= 1 and math.isfinite(rank_weight))):
        raise ValueError("Tham số đánh giá reader không hợp lệ")
    default_id = parent.name if checkpoint.name == "best_model" else checkpoint.name
    return model_id or train_meta.get("run_name") or default_id, null_thresh, gamma, rank_weight


def output_stem(model_dir, model_id, config_name, retriever, top_k):
    # Hai checkpoint có thể cùng tên run (cùng bộ siêu tham số).
    checkpoint_key = hashlib.sha256(str(Path(model_dir).resolve()).encode()).hexdigest()[:12]
    label = re.sub(r"[^\w.-]+", "_", model_id)
    config = re.sub(r"[^\w.-]+", "_", config_name.lower())
    return f"s6_{label}_{checkpoint_key}_{config}_{retriever}_k{top_k}"


def main():
    parser = argparse.ArgumentParser(description="Chạy cấu hình S6 (XLM-R Extractive Reader cho RAG)")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="/content/drive/MyDrive/QA_RAG_Project/checkpoint/xlmr_run2_lr5e5_ep3_len384/best_model",
    )
    parser.add_argument("--model_id", type=str, help="Mặc định dùng tên run hoặc tên thư mục checkpoint")
    parser.add_argument("--config_name", type=str, default="S6")
    parser.add_argument("--retrieval_file", type=str, default="results/retrieval/retrieval_top10.jsonl")
    parser.add_argument("--chunks_file", type=str, default="data/corpus/chunks.jsonl")
    parser.add_argument("--questions_glob", type=str, default="data/rag_test/*.jsonl")
    parser.add_argument("--retriever", type=str, default="dense", choices=["dense", "bm25"])
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument(
        "--null_thresh",
        type=float,
        default=None,
        help="Ngưỡng từ chối (mặc định None: tự động đọc best_null_threshold từ metrics_summary.json cạnh best_model/)",
    )
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--no_sliding_window", action="store_true")
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--max_answer_length", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/rag")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top_k phải lớn hơn 0")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device} | Model: {args.model_dir}")

    # 1. Nạp dữ liệu
    chunks_map = {row["id"]: unicodedata.normalize("NFC", row["text"]) for row in load_jsonl(args.chunks_file)}

    q_paths = sorted(glob.glob(args.questions_glob))
    if not q_paths:
        raise FileNotFoundError(f"Không tìm thấy file câu hỏi theo mẫu: {args.questions_glob}")
    questions = []
    for p in q_paths:
        questions.extend(load_jsonl(p))
    if not questions:
        raise ValueError(f"Bộ câu hỏi rỗng: {args.questions_glob}")
    print(f"[INFO] Đã nạp {len(questions)} câu hỏi từ {q_paths}")

    ret_map = {
        str(r["qid"]): r
        for r in load_jsonl(args.retrieval_file)
        if r["retriever"] == args.retriever
    }

    # 3. Chuẩn bị examples & sliding-window features cho từng cặp (câu hỏi, chunk trong top-k)
    examples = []
    question_chunk_ex_ids = {}  # qid -> list of (rank, chunk_id, ex_id)

    for q in questions:
        qid = str(q["id"])
        q_text = unicodedata.normalize("NFC", q["question"])
        ret_item = ret_map.get(qid)
        if not ret_item or not ret_item.get("chunk_ids"):
            raise ValueError(f"Thiếu kết quả truy hồi {args.retriever} cho qid={qid}")

        top_chunk_ids = ret_item["chunk_ids"][: args.top_k]
        question_chunk_ex_ids[qid] = []

        for rank, cid in enumerate(top_chunk_ids, start=1):
            ctx = chunks_map.get(cid, "")
            if not ctx.strip():
                raise ValueError(f"Thiếu nội dung chunk_id={cid} cho qid={qid}")
            ex_id = f"{qid}__c{rank}"
            examples.append({"id": ex_id, "question": q_text, "context": ctx})
            question_chunk_ex_ids[qid].append((rank, cid, ex_id))
        if len(top_chunk_ids) < args.top_k:
            raise ValueError(f"qid={qid} chỉ có {len(top_chunk_ids)} chunk, cần top_k={args.top_k}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = load_qa_model(args.model_dir).to(device)
    model.eval()
    is_dual = isinstance(model, SpanAwareDualHeadQA)
    args.model_id, args.null_thresh, gamma, rank_weight = reader_settings(
        args.model_dir, model, args.model_id, args.null_thresh
    )
    print(f"[INFO] Reader {args.model_id} | tau={args.null_thresh} | gamma={gamma}")
    if is_phobert_tokenizer(tokenizer) and args.max_len > 256:
        new_stride = 64 if args.stride >= 128 else args.stride
        print(f"[WARN] Phát hiện PhoBERT: tự động hạ max_len {args.max_len}->256, stride {args.stride}->{new_stride}.")
        args.max_len, args.stride = 256, new_stride
    features = convert_samples_to_features(
        examples,
        tokenizer,
        max_len=args.max_len,
        stride=args.stride,
        use_sliding_window=not args.no_sliding_window,
        is_training=False,
    )
    all_input_ids = [f["input_ids"] for f in features]
    all_attention_mask = [f["attention_mask"] for f in features]
    all_ctx_mask = [[o[0] >= 0 for o in f["offset_mapping"]] for f in features] if is_dual else None
    all_cls_idx = [int(f.get("cls_index", 0)) for f in features] if is_dual else None

    print(f"[INFO] Tổng số cặp (câu hỏi, chunk): {len(examples)} | Tổng cửa sổ trượt: {len(features)}")

    # 4. Chạy suy luận theo batch
    start_logits_list = []
    end_logits_list = []
    win_logits_list = []
    with torch.no_grad():
        for i in tqdm(range(0, len(all_input_ids), args.batch_size), desc="S6 Inference"):
            batch_ids = torch.tensor(all_input_ids[i : i + args.batch_size], dtype=torch.long, device=device)
            batch_mask = torch.tensor(all_attention_mask[i : i + args.batch_size], dtype=torch.long, device=device)
            if is_dual:
                batch_ctx = torch.tensor(all_ctx_mask[i : i + args.batch_size], dtype=torch.bool, device=device)
                batch_cls = torch.tensor(all_cls_idx[i : i + args.batch_size], dtype=torch.long, device=device)
                outputs = model(
                    input_ids=batch_ids,
                    attention_mask=batch_mask,
                    context_mask=batch_ctx,
                    cls_index=batch_cls,
                )
                win_logits_list.append(outputs.window_logits.float().cpu().numpy())
            else:
                outputs = model(input_ids=batch_ids, attention_mask=batch_mask)
            start_logits_list.append(outputs.start_logits.float().cpu().numpy())
            end_logits_list.append(outputs.end_logits.float().cpu().numpy())

    raw_predictions = (
        np.concatenate(start_logits_list, axis=0),
        np.concatenate(end_logits_list, axis=0),
    )
    win_predictions = np.concatenate(win_logits_list, axis=0) if win_logits_list else None

    # 5. Hậu xử lý bằng đúng hàm của TV1 (qa/postprocess.py)
    best_non_null_preds, null_score_diffs, _ = postprocess_qa_predictions(
        examples=examples,
        features=features,
        raw_predictions=raw_predictions,
        n_best_size=args.n_best_size,
        max_answer_length=args.max_answer_length,
        window_logits=win_predictions,
        win_rank_weight=rank_weight,
        noans_gamma=gamma if is_dual else 0.0,
    )

    # 6. Chọn ứng viên tốt nhất giữa top-k chunks cho từng câu hỏi và áp ngưỡng null
    rows_out = []

    for q in questions:
        qid = str(q["id"])
        top_chunk_ids = ret_map[qid]["chunk_ids"][: args.top_k]
        gold_answer = (q.get("answer") or "").strip()
        gold_chunks = q.get("gold_chunks") or []
        answerable = bool(q.get("answerable", True))
        q_type = q.get("type") or ("out_of_corpus" if not answerable else "unknown")
        retrieval_hit = bool(set(top_chunk_ids) & set(gold_chunks)) if answerable else None

        # Chọn chunk có null_score_diff nhỏ nhất (mô hình tin tưởng có đáp án nhất)
        best_rank, best_cid, best_text, best_diff = None, None, "", float("inf")
        chunk_candidates = []
        for rank, cid, ex_id in question_chunk_ex_ids[qid]:
            cand_text = best_non_null_preds.get(ex_id, "")
            cand_diff = float(null_score_diffs.get(ex_id, float("inf")))
            chunk_candidates.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "span": cand_text,
                    "null_score_diff": round(cand_diff, 4),
                }
            )
            if cand_text and cand_diff < best_diff:
                best_rank, best_cid, best_text, best_diff = rank, cid, cand_text, cand_diff

        # Áp ngưỡng bằng đúng hàm apply_null_threshold
        thresholded = apply_null_threshold({qid: best_text}, {qid: best_diff}, args.null_thresh)[qid]
        if not thresholded:
            is_refusal = True
            final_answer = REFUSAL_TEXT
            pred_chunk_id = None
        else:
            is_refusal = False
            final_answer = thresholded
            pred_chunk_id = best_cid

        # Tạo bản ghi đầu ra tương thích với hallucination_breakdown.py & generate.py
        gen_row = {
            "qid": qid,
            "config": args.config_name,
            "model_id": args.model_id,
            "retriever": args.retriever,
            "k": args.top_k,
            "top_k": args.top_k,
            "chunk_ids": top_chunk_ids,
            "answer": final_answer,
            "pred_chunk_id": pred_chunk_id,
            "pred_chunk_rank": best_rank if not is_refusal else None,
            "null_score_diff": round(best_diff, 4) if best_diff < float("inf") else None,
            "is_refusal": is_refusal,
            "question": q["question"],
            "type": q_type,
            "answerable": answerable,
            "gold_answer": gold_answer,
            "gold_chunks": gold_chunks,
            "retrieval_hit": retrieval_hit,
            "chunk_candidates": chunk_candidates,
        }

        scores = score_row(gen_row, {"qid": qid, "answer": gold_answer, "in_corpus": answerable})
        gen_row["token_f1"] = round(scores["token_f1"], 4)
        gen_row["contains_gold"] = scores["contains_gold"]
        gen_row["refused_by_tv3"] = scores["refused"]

        rows_out.append(gen_row)

    # 7. Tổng hợp kết quả theo hit/miss, answerable/unanswerable và loại câu hỏi
    ans_rows = [r for r in rows_out if r["answerable"]]
    ooc_rows = [r for r in rows_out if not r["answerable"]]
    hit_rows = [r for r in ans_rows if r["retrieval_hit"] is True]
    miss_rows = [r for r in ans_rows if r["retrieval_hit"] is False]

    def avg_f1(rs):
        return round(100.0 * float(np.mean([r["token_f1"] for r in rs])), 2) if rs else 0.0

    def rate_pct(num, den):
        return round(100.0 * num / den, 2) if den else 0.0

    by_type = {}
    for t in sorted({r["type"] for r in rows_out}):
        sub = [r for r in rows_out if r["type"] == t]
        by_type[t] = {
            "n": len(sub),
            "token_f1": avg_f1(sub),
            "refusal_rate": rate_pct(sum(r["is_refusal"] for r in sub), len(sub)),
        }

    summary = {
        "config": args.config_name,
        "model_id": args.model_id,
        "retriever": args.retriever,
        "top_k": args.top_k,
        "max_len": args.max_len,
        "stride": args.stride,
        "no_sliding_window": args.no_sliding_window,
        "null_thresh": args.null_thresh,
        "best_dual_gamma": gamma,
        "win_rank_weight": rank_weight if is_dual else None,
        "scorer": "rag.generation.generate.score_row",
        "total": len(rows_out),
        "overall_token_f1": avg_f1(rows_out),
        "answerable": {
            "n": len(ans_rows),
            "token_f1": avg_f1(ans_rows),
            "contains_gold_rate": rate_pct(sum(r["contains_gold"] for r in ans_rows), len(ans_rows)),
            "false_refusal_rate": rate_pct(sum(r["is_refusal"] for r in ans_rows), len(ans_rows)),
        },
        "hit_miss": {
            "hit": {
                "n": len(hit_rows),
                "token_f1": avg_f1(hit_rows),
                "false_refusal_rate": rate_pct(sum(r["is_refusal"] for r in hit_rows), len(hit_rows)),
            },
            "miss": {
                "n": len(miss_rows),
                "token_f1": avg_f1(miss_rows),
                "false_refusal_rate": rate_pct(sum(r["is_refusal"] for r in miss_rows), len(miss_rows)),
            },
        },
        "out_of_corpus": {
            "n": len(ooc_rows),
            "refusal_accuracy": rate_pct(sum(r["is_refusal"] for r in ooc_rows), len(ooc_rows)),
        },
        "by_type": by_type,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(args.model_dir, args.model_id, args.config_name, args.retriever, args.top_k)
    pred_path = out_dir / f"{stem}.jsonl"
    metric_path = out_dir / f"{stem}_metrics.json"

    with open(pred_path, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== TỔNG HỢP KẾT QUẢ S6 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[DONE] Predictions: {pred_path}")
    print(f"[DONE] Metrics:     {metric_path}")


if __name__ == "__main__":
    main()
