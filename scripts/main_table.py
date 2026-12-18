"""Bảng chính ảo giác cho 7 cấu hình (S0–S6): tái tạo bằng `python scripts/main_table.py`.

Ghi results/hallucination/MAIN_TABLE.md (markdown) và MAIN_TABLE.tex (bảng LaTeX).
Mỗi cột ghi rõ nguồn: "người" = nhãn thủ công (chỉ S0, S2, S3, 60 câu); "máy" = chỉ số tự động trên 124 câu.
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

from rag.hallucination.annotation import final_labels, load_labels

RES = Path("results")
OUT_MD, OUT_TEX = RES / "hallucination/MAIN_TABLE.md", RES / "hallucination/MAIN_TABLE.tex"
CONFIGS = [("S0", "S0", "không (closed-book)"), ("S1", "S1", "BM25 top-3"), ("S2", "S2", "dense top-3"),
           ("S3", "S3", "chunk vàng (oracle)"), ("S4", "S4", "dense top-5"),
           ("S5", "S5", "dense top-3, prompt v1"), ("S6", "S6", "dense top-3, XLM-R extractive")]


def human_rates():
    labels, _ = load_labels()
    final, _ = final_labels(labels)
    by = defaultdict(list)
    for x in final:
        by[x["config"]].append(x["label"])
    return {c: (sum(l in (3, 4) for l in ls), len(ls)) for c, ls in by.items()}


def nli_unsupported_in_corpus(nli_file=RES / "hallucination/nli_all_S0_S6.jsonl"):
    """% câu trả lời không từ chối, cho câu hỏi TRONG kho, mà NLI coi là không có căn cứ (tau đã lưu trong file)."""
    answerable = {}
    for p in glob.glob("data/rag_test/questions_tv*.jsonl"):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                answerable[str(j["id"])] = bool(j["answerable"])
    tot, bad = defaultdict(int), defaultdict(int)
    for line in open(nli_file, encoding="utf-8"):
        j = json.loads(line)
        if j["refusal"] or not answerable.get(str(j["qid"]), False):
            continue
        tot[j["config"]] += 1
        bad[j["config"]] += (not j["supported"])
    return {c: (bad[c], tot[c]) for c in tot}


def auto_metrics(s6_metrics=RES / "rag/s6_dense_k3_metrics.json"):
    m = json.load(open(RES / "rag/generations_metrics.json", encoding="utf-8"))["per_config"]
    out = {c: {"f1": v["token_F1_in_corpus"], "ref_ooc": v["refusal_acc_out_of_corpus"],
               "ref_false": v["false_refusal_in_corpus"]} for c, v in m.items()}
    s6 = json.loads(Path(s6_metrics).read_text(encoding="utf-8"))
    out["S6"] = {"f1": s6["answerable"]["token_f1"], "ref_ooc": s6["out_of_corpus"]["refusal_accuracy"],
                 "ref_false": s6["answerable"]["false_refusal_rate"],
                 "context": f"{s6['retriever']} top-{s6['top_k']}, reader extractive"}
    return out


def pct(a, b):
    return f"{100 * a / b:.1f}\\% ({a}/{b})" if b else "---"


def main():
    parser = argparse.ArgumentParser(description="Tạo bảng chính từ kết quả S0–S6")
    parser.add_argument("--s6-metrics", type=Path, default=RES / "rag/s6_dense_k3_metrics.json")
    parser.add_argument("--nli-file", type=Path, default=RES / "hallucination/nli_all_S0_S6.jsonl",
                        help="Kết quả NLI S0–S6 tương ứng với lần chạy reader đã chọn")
    args = parser.parse_args()
    H, N, A = human_rates(), nli_unsupported_in_corpus(args.nli_file), auto_metrics(args.s6_metrics)
    head = ["Cấu hình", "Ngữ cảnh", "Ảo giác (người, n=60)", "NLI không căn cứ (máy, câu trong kho)",
            "Từ chối đúng (máy, câu ngoài kho, n=32)", "Từ chối sai (máy, câu trong kho, n=92)", "Token-F1 (máy, trong kho)"]
    rows = []
    for key, name, ctx in CONFIGS:
        if key == "S6" and args.s6_metrics != RES / "rag/s6_dense_k3_metrics.json":
            ctx = A[key]["context"]
        h = pct(*H[key]) if key in H else "—"
        rows.append([name, ctx, h, pct(*N[key]), f"{A[key]['ref_ooc']:.1f}\\%", f"{A[key]['ref_false']:.1f}\\%",
                     f"{A[key]['f1']:.1f}"])
    md = ["# Bảng chính: ảo giác theo cấu hình", "",
          "Cột **người** là nhãn thủ công (chỉ S0, S2, S3 trên 60 câu). Cột **máy** là chỉ số tự động trên 124 câu "
          "(92 trong kho, 32 ngoài kho). NLI chỉ tính câu trong kho vì S0 và S3 có ngữ cảnh rỗng ở câu ngoài kho. "
          "S0 được NLI chấm bằng chunk vàng. S6 là extractive reader nên Token-F1 và từ chối không so trực tiếp với LLM.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r).replace("\\%", "%") + " |" for r in rows]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = ["\\begin{table*}[!t]", "\\centering\\footnotesize",
           "\\caption{Bảng chính theo cấu hình. ``Người'' là nhãn thủ công (chỉ S0, S2, S3; 60 câu); ``máy'' là chỉ số tự động "
           "trên 124 câu. NLI chỉ tính câu trong kho vì S0 và S3 có ngữ cảnh rỗng ở câu ngoài kho.}",
           "\\label{tab:main}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
           " & ".join(["Cấu hình", "Ngữ cảnh", "Ảo giác (người)", "NLI không căn cứ", "Từ chối đúng (ngoài kho)",
                       "Từ chối sai (trong kho)", "Token-F1"]) + " \\\\", "\\midrule"]
    tex += [re.sub(r"(\d)\.(\d)", r"\1,\2", " & ".join(r)).replace("—", "---") + " \\\\" for r in rows]  # dấu phẩy thập phân
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
