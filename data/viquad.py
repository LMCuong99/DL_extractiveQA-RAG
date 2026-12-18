import argparse
import json
import os
import random
import unicodedata
from collections import defaultdict
from typing import Dict, List, Tuple


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về dạng Unicode NFC."""
    return unicodedata.normalize("NFC", text) if isinstance(text, str) else ""


def _process_single_qa(title: str, context: str, qa: dict) -> dict:
    """Chuẩn hóa 1 mẫu QA về cùng định dạng phẳng (chỉ đọc `answers`, bỏ qua `plausible_answers`)."""
    raw_id = qa.get("id")
    if raw_id is None or str(raw_id) == "":
        raw_id = qa.get("uit_id", "")
    q_id = str(raw_id)
    question = normalize_nfc(qa.get("question") or "").strip()
    is_impossible = bool(qa.get("is_impossible", False))

    raw_answers = qa.get("answers") or {}
    texts = [normalize_nfc(str(t)) for t in (raw_answers.get("text") or [])]
    starts = [int(s) for s in (raw_answers.get("answer_start") or [])]

    if is_impossible or not texts:
        return {
            "id": q_id,
            "title": title,
            "context": context,
            "question": question,
            "is_impossible": True,
            "answers": {"text": [], "answer_start": []},
        }

    # Hiệu chỉnh lại answer_start nếu chuẩn hóa NFC làm lệch vị trí ký tự
    valid_texts, valid_starts = [], []
    for text, start in zip(texts, starts):
        if not text.strip():
            continue
        if 0 <= start and context[start : start + len(text)] == text:
            valid_texts.append(text)
            valid_starts.append(start)
        else:
            new_start = context.find(text.strip())
            if new_start != -1:
                valid_texts.append(text.strip())
                valid_starts.append(new_start)

    return {
        "id": q_id,
        "title": title,
        "context": context,
        "question": question,
        "is_impossible": len(valid_texts) == 0,
        "answers": {"text": valid_texts, "answer_start": valid_starts},
    }


def load_from_huggingface(dataset_name: str = "taidng/UIT-ViQuAD2.0") -> Dict[str, List[Dict]]:
    """Tải trực tiếp UIT-ViQuAD 2.0 từ Hugging Face Hub."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    splits: Dict[str, List[Dict]] = {}
    for split_name in ds.keys():
        rows = []
        for idx, item in enumerate(ds[split_name]):
            title = normalize_nfc(item.get("title") or f"article_{idx}").strip()
            context = normalize_nfc(item["context"])
            rows.append(_process_single_qa(title, context, item))
        splits[split_name] = rows
    return splits


def split_train_val_by_article(
    samples: List[Dict], val_ratio: float = 0.1, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Tách tập theo bài viết (`title`) để tránh rò rỉ ngữ cảnh giữa Train và Val."""
    by_article = defaultdict(list)
    for s in samples:
        by_article[s["title"]].append(s)

    titles = sorted(by_article.keys())
    random.Random(seed).shuffle(titles)
    val_titles = set(titles[: max(1, int(round(len(titles) * val_ratio)))])

    train_s, val_s = [], []
    for title, group in by_article.items():
        (val_s if title in val_titles else train_s).extend(group)
    return train_s, val_s


def save_jsonl(samples: List[Dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải & chia tập UIT-ViQuAD 2.0 từ Hugging Face")
    parser.add_argument("--hf_dataset", type=str, default="taidng/UIT-ViQuAD2.0")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[INFO] Đang tải {args.hf_dataset} từ Hugging Face...")
    splits = load_from_huggingface(args.hf_dataset)
    hf_train = splits["train"]
    hf_val = splits["validation"]
    hf_test = splits.get("test")

    tr_t = {s["title"] for s in hf_train}
    va_t = {s["title"] for s in hf_val}
    te_t = {s["title"] for s in hf_test} if hf_test else set()
    te_has_ans = sum(not s["is_impossible"] for s in hf_test) if hf_test else 0

    # Nếu split test có nhãn thật và không trùng bài viết -> dùng trực tiếp 3 split chuẩn
    if hf_test and te_has_ans > 0 and not (tr_t & va_t) and not (tr_t & te_t) and not (va_t & te_t):
        train_samples, val_samples, test_samples = hf_train, hf_val, hf_test
        print("[INFO] Dùng trực tiếp 3 split chuẩn: train / validation / test.")
    else:
        # Ngược lại: tách 10% train theo bài viết làm val, dùng validation làm test cố định
        train_samples, val_samples = split_train_val_by_article(hf_train, args.val_ratio, args.seed)
        test_samples = hf_val
        print("[INFO] Tách train theo bài viết làm train/val, dùng validation làm test cố định.")

    # Kiểm tra chắc chắn không trùng bài viết giữa cả 3 tập
    train_titles = {s["title"] for s in train_samples}
    val_titles = {s["title"] for s in val_samples}
    test_titles = {s["title"] for s in test_samples}
    assert not (train_titles & val_titles), "Rò rỉ bài viết Train - Val!"
    assert not (train_titles & test_titles), "Rò rỉ bài viết Train - Test!"
    assert not (val_titles & test_titles), "Rò rỉ bài viết Val - Test!"

    save_jsonl(train_samples, os.path.join(args.out_dir, "train.jsonl"))
    save_jsonl(val_samples, os.path.join(args.out_dir, "val.jsonl"))
    save_jsonl(test_samples, os.path.join(args.out_dir, "test.jsonl"))

    print("\n=== ĐÃ TẢI & CHIA XONG DỮ LIỆU (0% RÒ RỈ BÀI VIẾT) ===")
    for name, rows in [("Train", train_samples), ("Val", val_samples), ("Test", test_samples)]:
        n_no = sum(r["is_impossible"] for r in rows)
        n_art = len({r["title"] for r in rows})
        print(f"- {name:5s}: {n_art:3d} bài viết | {len(rows):5d} câu (NoAns: {n_no} = {100*n_no/len(rows):.1f}%)")


if __name__ == "__main__":
    main()
