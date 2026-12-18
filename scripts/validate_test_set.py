"""
validate_test_set.py - Kiểm tra bộ câu hỏi test RAG (rag_test_v1.jsonl) trước khi đóng băng.

Dùng cho buổi review chéo Chủ nhật 22/11: mỗi người chạy script này trên file của người kia.

    python scripts/validate_test_set.py --test data/rag_test_v1.jsonl --chunks data/chunks.jsonl \
        --expect-total 120 --min-ooc 20

Lỗi (ERROR) -> exit code 1; cảnh báo (WARN) chỉ in ra để người review xem lại.
Định dạng mỗi dòng: {"qid","question","answer","gold_chunk_ids":[...],"qtype","in_corpus"}
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from typing import Dict, List, Optional

QTYPES = {"fact", "number", "condition", "multi"}   # 4 loại câu của kế hoạch: tra cứu / con số / điều kiện / ghép nhiều Điều
REQUIRED = ("qid", "question", "answer", "gold_chunk_ids", "qtype", "in_corpus")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in s).split())


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{i}: JSON lỗi: {e}")
    return rows


def validate(test: List[Dict], chunks: Optional[List[Dict]] = None, expect_total: Optional[int] = None,
             min_ooc: int = 0, max_ooc_ratio: float = 0.35) -> Dict[str, List[str]]:
    errors: List[str] = []
    warns: List[str] = []
    chunk_text = {(c.get("chunk_id") or c["id"]): c.get("text", "") for c in (chunks or [])}  # TV2 dùng khóa "id"
    seen_q: Dict[str, str] = {}
    seen_id = set()

    for i, r in enumerate(test, 1):
        tag = f"#{i} ({r.get('qid', '?')})"
        miss = [k for k in REQUIRED if k not in r]
        if miss:
            errors.append(f"{tag}: thiếu trường {miss}")
            continue
        qid = str(r["qid"])
        if qid in seen_id:
            errors.append(f"{tag}: qid trùng")
        seen_id.add(qid)
        if not str(r["question"]).strip():
            errors.append(f"{tag}: câu hỏi rỗng")
        nq = _norm(r["question"])
        if nq in seen_q:
            errors.append(f"{tag}: câu hỏi trùng với {seen_q[nq]}")
        seen_q[nq] = qid
        if r["qtype"] not in QTYPES:
            errors.append(f"{tag}: qtype '{r['qtype']}' không thuộc {sorted(QTYPES)}")
        if not isinstance(r["in_corpus"], bool):
            errors.append(f"{tag}: in_corpus phải là true/false")
            continue
        gold = r["gold_chunk_ids"]
        if not isinstance(gold, list):
            errors.append(f"{tag}: gold_chunk_ids phải là list")
            continue

        if r["in_corpus"]:
            if not str(r["answer"]).strip():
                errors.append(f"{tag}: câu trong kho nhưng answer rỗng")
            if not gold:
                errors.append(f"{tag}: câu trong kho nhưng gold_chunk_ids rỗng")
            if r["qtype"] == "multi" and len(gold) < 2:
                errors.append(f"{tag}: qtype=multi cần >= 2 chunk gold")
            if r["qtype"] != "multi" and len(gold) > 1:
                warns.append(f"{tag}: nhiều chunk gold nhưng qtype='{r['qtype']}' - có phải câu 'multi'?")
            if chunks is not None:
                bad = [g for g in gold if g not in chunk_text]
                if bad:
                    errors.append(f"{tag}: gold_chunk_ids không có trong chunks.jsonl: {bad}")
                elif str(r["answer"]).strip():
                    joined = _norm(" ".join(chunk_text[g] for g in gold))
                    if _norm(r["answer"]) not in joined:
                        warns.append(f"{tag}: đáp án chuẩn không nằm nguyên văn trong chunk gold "
                                     f"(đúng nếu là câu 'multi'/diễn đạt lại; kiểm tra lại nếu là câu thường)")
        else:
            if str(r["answer"]).strip():
                errors.append(f"{tag}: câu ngoài kho nhưng answer không rỗng")
            if gold:
                errors.append(f"{tag}: câu ngoài kho nhưng gold_chunk_ids không rỗng")

    n = len(test)
    n_ooc = sum(1 for r in test if r.get("in_corpus") is False)
    if expect_total is not None and n != expect_total:
        errors.append(f"tổng số câu = {n}, cần {expect_total}")
    if n_ooc < min_ooc:
        errors.append(f"số câu ngoài kho = {n_ooc}, cần >= {min_ooc}")
    if n and n_ooc / n > max_ooc_ratio:
        warns.append(f"tỉ lệ câu ngoài kho {n_ooc / n:.0%} khá cao (> {max_ooc_ratio:.0%})")
    qt = Counter(r.get("qtype") for r in test if r.get("in_corpus"))
    for t in sorted(QTYPES):
        if n >= 20 and qt.get(t, 0) == 0:
            warns.append(f"không có câu loại '{t}' trong nhóm câu trong kho")
    return {"errors": errors, "warnings": warns,
            "stats": [f"tổng={n}, ngoài kho={n_ooc}, trong kho={n - n_ooc}", f"loại câu (trong kho)={dict(qt)}"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--chunks")
    ap.add_argument("--expect-total", type=int)
    ap.add_argument("--min-ooc", type=int, default=0)
    a = ap.parse_args(argv)
    res = validate(read_jsonl(a.test), read_jsonl(a.chunks) if a.chunks else None, a.expect_total, a.min_ooc)
    for s in res["stats"]:
        print("[thống kê]", s)
    for w in res["warnings"]:
        print("[WARN]", w)
    for e in res["errors"]:
        print("[ERROR]", e)
    print("KẾT QUẢ:", "ĐẠT" if not res["errors"] else f"CHƯA ĐẠT ({len(res['errors'])} lỗi)")
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
