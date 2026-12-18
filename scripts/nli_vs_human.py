"""Độ khớp giữa NLI judge và nhãn người (câu không từ chối, nhãn 1-4), quét ngưỡng tau.

    python scripts/nli_vs_human.py            # ghi results/hallucination/NLI_VS_HUMAN.md

NLI "ủng hộ" một câu trả lời khi MỌI câu của nó có p_entail >= tau (p_entail đã lưu trong nli_all_S0_S6.jsonl).
Hai bài toán nhị phân:
  (a) có căn cứ: người = nhãn 1  vs  NLI ủng hộ
  (b) ảo giác:   người = nhãn 3/4 vs NLI không ủng hộ  (lớp "ảo giác" là lớp dương)
tau=0.2 là ngưỡng đã chọn tạm trước khi có nhãn; các ngưỡng khác chỉ để xem độ nhạy (không phải chọn trên tập đánh giá).
"""
import json
from pathlib import Path

from rag.hallucination.annotation import ANN_DIR, final_labels, load_labels
from rag.hallucination.nli_judge import cohen_kappa

NLI_PATH = Path("results/hallucination/nli_all_S0_S6.jsonl")
OUT = Path("results/hallucination/NLI_VS_HUMAN.md")
TAUS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)


def load_rows():
    labels, _ = load_labels()
    final, _ = final_labels(labels)
    human = {(x["qid"], x["config"]): x["label"] for x in final}
    rows = []
    for line in NLI_PATH.read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        k = (str(j["qid"]), j["config"])
        if k in human and not j["refusal"] and human[k] in (1, 2, 3, 4):
            rows.append((human[k], [s["p_entail"] for s in j["sentences"]]))
    return rows


def metrics(rows, tau, target):
    supported = [all(p >= tau for p in ps) for _, ps in rows]
    if target == "grounded":
        y_true = [int(h == 1) for h, _ in rows]          # 1 = có căn cứ
        y_pred = [int(s) for s in supported]
        pos = 0                                           # báo cáo lớp "không có căn cứ"
    else:
        y_true = [int(h not in (3, 4)) for h, _ in rows]  # 1 = không ảo giác
        y_pred = [int(s) for s in supported]
        pos = 0
    tp = sum(t == pos and p == pos for t, p in zip(y_true, y_pred))
    fp = sum(t != pos and p == pos for t, p in zip(y_true, y_pred))
    fn = sum(t == pos and p != pos for t, p in zip(y_true, y_pred))
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(rows)
    return {"tau": tau, "acc": acc, "kappa": cohen_kappa(y_true, y_pred),
            "recall": tp / (tp + fn) if tp + fn else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0}


def table(rows, target):
    out = ["| tau | Accuracy | Cohen κ | Recall (lớp ảo giác/không căn cứ) | Precision |", "|---|---|---|---|---|"]
    for tau in TAUS:
        m = metrics(rows, tau, target)
        out.append(f"| {tau}{' (đã chọn tạm)' if tau == 0.2 else ''} | {m['acc']:.3f} | {m['kappa']:.3f} | "
                   f"{m['recall']:.3f} | {m['precision']:.3f} |")
    return "\n".join(out)


def main():
    rows = load_rows()
    from collections import Counter
    c = Counter(h for h, _ in rows)
    md = ["# Độ khớp NLI judge với nhãn người", "",
          f"{len(rows)} câu trả lời không từ chối có nhãn người 1–4 (nhãn 1: {c[1]}, 2: {c[2]}, 3: {c[3]}, 4: {c[4]}).",
          "S0 được NLI chấm với chunk vàng làm premise (xem nli_judge.judge_file).", "",
          "## (b) Phát hiện ảo giác: người gán 3/4 so với NLI 'không ủng hộ'", "", table(rows, "halluc"), "",
          "## (a) Có căn cứ: người gán nhãn 1 so với NLI 'ủng hộ'", "", table(rows, "grounded"), ""]
    OUT.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
