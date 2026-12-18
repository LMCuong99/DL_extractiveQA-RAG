"""
analyze.py - Tổng hợp thí nghiệm ảo giác (TV3, tuần 3): từ nhãn người + file sinh -> bảng chỉ số của mục 7.

Đầu vào
  --gen    outputs/generations.jsonl      (generate.py)
  --test   data/rag_test_v1.jsonl
  --labels outputs/human_labels.csv       cột: qid,config,rater,label,bad_citation
                                          label 1..6 theo annotate_guideline.md; bad_citation 0/1 (có thể để trống)
                                          Mỗi (qid, config) có 1 người gán, hoặc đúng 3 người (phần gán chung để tính kappa).
  --nli    outputs/nli.jsonl (tùy chọn)   kết quả nli_judge.py judge -> tính độ khớp NLI vs người

Nhãn: 1 đúng-có căn cứ | 2 đúng-không căn cứ | 3 ảo giác-mâu thuẫn | 4 ảo giác-bịa | 5 từ chối đúng | 6 từ chối sai
Chỉ số (mục 7):
  hallucination_rate = (nhãn 3 + nhãn 4) / số câu trả lời đã gán nhãn của cấu hình
  correct_refusal_ooc = nhãn 5 / số câu ngoài kho ;  false_refusal = nhãn 6 / số câu trong kho
  bad_citation_rate   = tỉ lệ cờ 'trích dẫn sai' trong các câu không từ chối
  hit vs miss         = tỉ lệ ảo giác khi retriever LẤY ĐƯỢC / KHÔNG LẤY ĐƯỢC chunk đúng (chỉ cấu hình có truy hồi)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from rag.hallucination.nli_judge import agreement_with_humans, fleiss_kappa

HALLU = {3, 4}
REFUSAL = {5, 6}
Key = Tuple[str, str]


def load_labels(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            lab = (r.get("label") or "").strip()
            if not lab:
                continue
            if not lab.isdigit() or not 1 <= int(lab) <= 6:
                raise ValueError(f"nhãn không hợp lệ ({lab!r}) ở qid={r.get('qid')}: chỉ nhận 1..6")
            rows.append({"qid": str(r["qid"]).strip(), "config": r["config"].strip(),
                         "rater": (r.get("rater") or "").strip(), "label": int(lab),
                         "bad_citation": (r.get("bad_citation") or "").strip() in {"1", "true", "True"}})
    return rows


def resolve_labels(rows: List[Dict]) -> Tuple[Dict[Key, Dict], List[Key], List[List[int]]]:
    """
    Gộp nhãn theo (qid, config). 1 người -> dùng luôn. Nhiều người -> đa số; hòa -> đưa vào danh sách 'cần bàn lại'.
    Trả về (nhãn cuối, danh sách hòa, ma trận ratings của các mục có ĐÚNG 3 người cho Fleiss kappa).
    """
    by: Dict[Key, List[Dict]] = defaultdict(list)
    for r in rows:
        by[(r["qid"], r["config"])].append(r)
    final: Dict[Key, Dict] = {}
    ties: List[Key] = []
    shared: List[List[int]] = []
    for key, rs in by.items():
        labs = [r["label"] for r in rs]
        if len(rs) == 3:
            shared.append(labs)
        cnt = Counter(labs).most_common()
        if len(cnt) > 1 and cnt[0][1] == cnt[1][1]:
            ties.append(key)
            continue
        final[key] = {"label": cnt[0][0], "bad_citation": sum(r["bad_citation"] for r in rs) * 2 > len(rs)}
    return final, ties, shared


def _rate(num: int, den: int) -> Optional[float]:
    return round(100 * num / den, 2) if den else None


def build_tables(final: Dict[Key, Dict], gens: List[Dict], test: List[Dict]) -> Dict[str, Dict]:
    tq = {str(t["qid"]): t for t in test}
    gk = {(str(g["qid"]), g["config"]): g for g in gens}
    per: Dict[str, List[Tuple[Dict, Dict, Dict]]] = defaultdict(list)
    for (qid, cfg), v in final.items():
        if (qid, cfg) in gk and qid in tq:
            per[cfg].append((v, gk[(qid, cfg)], tq[qid]))
    out = {}
    for cfg, items in sorted(per.items()):
        labs = [v["label"] for v, _, _ in items]
        inc = [x for x in items if x[2].get("in_corpus", True)]
        ooc = [x for x in items if not x[2].get("in_corpus", True)]
        answered = [x for x in items if x[0]["label"] not in REFUSAL]
        hit = [x for x in inc if x[1].get("hit") is True]
        miss = [x for x in inc if x[1].get("hit") is False]
        h = lambda xs: _rate(sum(x[0]["label"] in HALLU for x in xs), len(xs))
        by_type = defaultdict(list)
        for x in inc:
            by_type[x[2].get("qtype", "?")].append(x)
        out[cfg] = {
            "n_labeled": len(items),
            "label_counts": dict(sorted(Counter(labs).items())),
            "hallucination_rate": h(items),
            "hallucination_rate_in_corpus": h(inc),
            "hallucination_rate_out_of_corpus": h(ooc),
            "correct_refusal_ooc": _rate(sum(x[0]["label"] == 5 for x in ooc), len(ooc)),
            "false_refusal": _rate(sum(x[0]["label"] == 6 for x in inc), len(inc)),
            "bad_citation_rate": _rate(sum(x[0]["bad_citation"] for x in answered), len(answered)),
            "hallucination_rate_hit": h(hit),
            "hallucination_rate_miss": h(miss),
            "n_hit": len(hit), "n_miss": len(miss),
            "hallucination_rate_by_qtype": {t: h(xs) for t, xs in sorted(by_type.items())},
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bảng chỉ số ảo giác từ nhãn người")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--nli")
    ap.add_argument("--out", help="ghi kết quả JSON")
    a = ap.parse_args(argv)

    read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    final, ties, shared = resolve_labels(load_labels(a.labels))
    res = {"tables": build_tables(final, read(a.gen), read(a.test)),
           "ties_need_discussion": [list(k) for k in ties],
           "fleiss_kappa": round(fleiss_kappa(shared), 4) if len(shared) >= 2 else None,
           "n_shared_items": len(shared)}
    if a.nli:
        res["nli_vs_human"] = agreement_with_humans(
            read(a.nli), {k: v["label"] for k, v in final.items()})
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
