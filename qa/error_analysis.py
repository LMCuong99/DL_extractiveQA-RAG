import argparse
import collections
import json
import os
import re
from pathlib import Path
from typing import Dict, List


def classify_question_type(question: str) -> str:
    """Phân loại câu hỏi tiếng Việt dựa trên từ nghi vấn đặc trưng."""
    q = question.lower().strip()
    patterns = [
        ("Khi nào / Thời gian", r"\b(khi nào|bao giờ|năm nào|tháng nào|ngày nào|thời gian nào|thế kỷ nào|lúc nào)\b"),
        ("Bao nhiêu / Con số", r"\b(bao nhiêu|mấy|tỉ lệ|tỷ lệ|số lượng|bao lâu|dài bao nhiêu|cao bao nhiêu)\b"),
        ("Ở đâu / Địa điểm", r"\b(ở đâu|nơi nào|địa điểm nào|quốc gia nào|thành phố nào|tỉnh nào|vùng nào)\b"),
        ("Ai / Con người", r"\b(ai là|là ai|những ai|của ai|với ai|do ai|người nào)\b|^ai\b"),
        ("Tại sao / Nguyên nhân", r"\b(tại sao|vì sao|nguyên nhân|lý do|do đâu)\b"),
        ("Như thế nào / Cách thức", r"\b(như thế nào|ra sao|bằng cách nào|cách nào|thế nào)\b"),
        ("Cái gì / Sự vật", r"\b(cái gì|gì|là gì|điều gì|loại nào|tên gì)\b"),
    ]
    for label, pat in patterns:
        if re.search(pat, q):
            return label
    return "Khác"


def answer_length_bucket(gold_answers: List[str]) -> str:
    if not gold_answers:
        return "NoAns (0 từ)"
    min_len = min(len(a.split()) for a in gold_answers)
    if min_len <= 3:
        return "Ngắn (1–3 từ)"
    elif min_len <= 10:
        return "Trung bình (4–10 từ)"
    else:
        return "Dài (>10 từ)"


def summarize_group(items: List[Dict]) -> Dict:
    n = len(items)
    if n == 0:
        return {"count": 0, "EM": 0.0, "F1": 0.0}
    return {
        "count": n,
        "EM": round(100.0 * sum(x["em"] for x in items) / n, 2),
        "F1": round(100.0 * sum(x["f1"] for x in items) / n, 2),
    }


def plot_error_report(report: Dict, fig_path: str, save_pdf: bool = False, model_id: str = "QA") -> None:
    """Vẽ biểu đồ 3 panel (phân rã lỗi, loại câu hỏi, độ dài đáp án) từ dict `report`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    text_c, muted_c, grid_c = "#333333", "#6b6b6b", "#e6e6e6"
    blue, orange, green, red, amber = "#257de0", "#f47230", "#00b894", "#d63031", "#f39c12"

    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.edgecolor": muted_c, "axes.labelcolor": text_c, "xtick.color": muted_c, "ytick.color": muted_c,
        "text.color": text_c, "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42,
    })

    def _style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color=grid_c, linewidth=0.6)
        ax.set_axisbelow(True)

    ov = report["overall"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # (a) Phân rã 6 nhóm kết quả & lỗi
    ax = axes[0]
    _style(ax)
    eb = report["error_breakdown"]
    err_specs = [
        ("HasAns_Exact (EM=1)", "HasAns: Đúng (EM=1)", green),
        ("NoAns_CorrectAbstain (từ chối đúng)", "NoAns: Từ chối đúng", blue),
        ("HasAns_Partial (0<F1<1)", "HasAns: Đúng một phần", amber),
        ("HasAns_FalseAbstain (bỏ qua câu có đáp án)", "HasAns: Từ chối sai (FN)", orange),
        ("NoAns_FalseAnswer (trả lời bừa câu NoAns)", "NoAns: Trả lời bừa (FP)", red),
        ("HasAns_WrongSpan (F1=0, pred!='')", "HasAns: Trích sai vùng", "#8e44ad"),
    ]
    labels = [s[1] for s in err_specs][::-1]
    pcts = [eb[s[0]]["ratio_pct"] for s in err_specs][::-1]
    cnts = [eb[s[0]]["count"] for s in err_specs][::-1]
    colors = [s[2] for s in err_specs][::-1]

    y = np.arange(len(labels))
    ax.barh(y, pcts, height=0.62, color=colors, edgecolor="white")
    for yi, p, c in zip(y, pcts, cnts):
        ax.text(p + 0.6, yi, f"{p:.1f}% ({c})", va="center", fontsize=7.2, color=text_c)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(pcts + [1]) * 1.38)
    ax.set_xlabel("Tỉ lệ trên toàn tập Test (%)")
    ax.set_title("(a) Phân rã kết quả & lỗi", fontsize=9, fontweight="bold", loc="left")

    # (b) Hiệu năng theo loại câu hỏi
    ax = axes[1]
    _style(ax)
    qt_items = sorted(report["by_question_type"].items(), key=lambda kv: kv[1]["F1"])
    q_labels = [f"{k.split('/')[0].strip()} (n={v['count']})" for k, v in qt_items]
    q_em = [v["EM"] for _, v in qt_items]
    q_f1 = [v["F1"] for _, v in qt_items]

    y = np.arange(len(q_labels))
    h = 0.36
    ax.barh(y + h / 2, q_f1, height=h, color=blue, label="F1")
    ax.barh(y - h / 2, q_em, height=h, color=orange, label="EM")
    for yi, f1v, emv in zip(y, q_f1, q_em):
        ax.text(f1v + 0.8, yi + h / 2, f"{f1v:.1f}", va="center", fontsize=6.8, color=text_c)
        ax.text(emv + 0.8, yi - h / 2, f"{emv:.1f}", va="center", fontsize=6.8, color=muted_c)
    ax.set_yticks(y, q_labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Điểm (%)")
    ax.set_title("(b) Theo loại câu hỏi", fontsize=9, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    # (c) Hiệu năng theo độ dài đáp án
    ax = axes[2]
    _style(ax)
    order = ["Ngắn (1–3 từ)", "Trung bình (4–10 từ)", "Dài (>10 từ)", "NoAns (0 từ)"]
    al = report["by_answer_length"]
    a_keys = ([k for k in order if k in al] + [k for k in al if k not in order])[::-1]
    a_labels = [f"{k}\n(n={al[k]['count']})" for k in a_keys]
    a_em = [al[k]["EM"] for k in a_keys]
    a_f1 = [al[k]["F1"] for k in a_keys]

    y = np.arange(len(a_labels))
    ax.barh(y + h / 2, a_f1, height=h, color=blue, label="F1")
    ax.barh(y - h / 2, a_em, height=h, color=orange, label="EM")
    for yi, f1v, emv in zip(y, a_f1, a_em):
        ax.text(f1v + 0.8, yi + h / 2, f"{f1v:.1f}", va="center", fontsize=7.2, color=text_c)
        ax.text(emv + 0.8, yi - h / 2, f"{emv:.1f}", va="center", fontsize=7.2, color=muted_c)
    ax.set_yticks(y, a_labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Điểm (%)")
    ax.set_title("(c) Theo độ dài đáp án", fontsize=9, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig.suptitle(
        f"Phân tích lỗi {model_id} trên tập Test UIT-ViQuAD 2.0 "
        f"(n = {ov['count']:,} | EM = {ov['EM']:.2f}% | F1 = {ov['F1']:.2f}%)",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out_p = Path(fig_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    print(f"[DONE] Đã lưu biểu đồ: {out_p}")
    if save_pdf:
        pdf_p = out_p.with_suffix(".pdf")
        fig.savefig(pdf_p, bbox_inches="tight")
        print(f"[DONE] Đã lưu PDF:     {pdf_p}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Phân tích lỗi Extractive QA từ test_predictions.json và xuất cả báo cáo JSON lẫn biểu đồ"
    )
    parser.add_argument("--pred_file", type=str, required=True, help="Đường dẫn tới test_predictions.json")
    parser.add_argument("--out_dir", type=str, default="results/qa", help="Thư mục lưu error_report.json và error_examples.json")
    parser.add_argument("--fig_out", type=str, default="results/figures/qa_error_analysis.png", help="Đường dẫn ảnh biểu đồ đầu ra")
    parser.add_argument("--pdf", action="store_true", help="Xuất thêm file .pdf cạnh .png cho Overleaf")
    parser.add_argument("--model_id", help="Tên checkpoint dùng để tạo predictions")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.pred_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    # 1. Phân tích theo loại câu hỏi
    by_qtype = collections.defaultdict(list)
    for r in records:
        by_qtype[classify_question_type(r["question"])].append(r)

    # 2. Phân tích theo độ dài đáp án
    by_len = collections.defaultdict(list)
    for r in records:
        by_len[answer_length_bucket(r["gold_answers"])].append(r)

    # 3. Ma trận lỗi HasAns vs NoAns
    error_buckets = {
        "HasAns_Exact (EM=1)": [],
        "HasAns_Partial (0<F1<1)": [],
        "HasAns_WrongSpan (F1=0, pred!='')": [],
        "HasAns_FalseAbstain (bỏ qua câu có đáp án)": [],
        "NoAns_CorrectAbstain (từ chối đúng)": [],
        "NoAns_FalseAnswer (trả lời bừa câu NoAns)": [],
    }
    for r in records:
        pred = r["final_pred"].strip()
        if r["is_impossible"]:
            if pred == "":
                error_buckets["NoAns_CorrectAbstain (từ chối đúng)"].append(r)
            else:
                error_buckets["NoAns_FalseAnswer (trả lời bừa câu NoAns)"].append(r)
        else:
            if pred == "":
                error_buckets["HasAns_FalseAbstain (bỏ qua câu có đáp án)"].append(r)
            elif r["em"] == 1.0:
                error_buckets["HasAns_Exact (EM=1)"].append(r)
            elif r["f1"] > 0.0:
                error_buckets["HasAns_Partial (0<F1<1)"].append(r)
            else:
                error_buckets["HasAns_WrongSpan (F1=0, pred!='')"].append(r)

    report = {
        "model_id": args.model_id,
        "overall": summarize_group(records),
        "by_question_type": {k: summarize_group(v) for k, v in sorted(by_qtype.items())},
        "by_answer_length": {k: summarize_group(v) for k, v in by_len.items()},
        "error_breakdown": {
            k: {"count": len(v), "ratio_pct": round(100.0 * len(v) / len(records), 2)}
            for k, v in error_buckets.items()
        },
    }

    print("\n=== TỔNG QUAN ===")
    print(report["overall"])
    print("\n=== THEO LOẠI CÂU HỎI ===")
    for k, v in report["by_question_type"].items():
        print(f"  {k:28s} | n={v['count']:4d} | EM={v['EM']:6.2f} | F1={v['F1']:6.2f}")
    print("\n=== THEO ĐỘ DÀI ĐÁP ÁN ===")
    for k, v in report["by_answer_length"].items():
        print(f"  {k:28s} | n={v['count']:4d} | EM={v['EM']:6.2f} | F1={v['F1']:6.2f}")
    print("\n=== PHÂN RÃ LỖI HASANS / NOANS ===")
    for k, v in report["error_breakdown"].items():
        print(f"  {k:45s} | n={v['count']:4d} ({v['ratio_pct']:5.2f}%)")

    with open(os.path.join(args.out_dir, "error_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    samples_export = {
        k: [
            {
                "id": x["id"],
                "question": x["question"],
                "gold_answers": x["gold_answers"],
                "final_pred": x["final_pred"],
                "raw_span_pred": x["raw_span_pred"],
                "null_score_diff": x["null_score_diff"],
                "f1": x["f1"],
            }
            for x in v[:5]
        ]
        for k, v in error_buckets.items()
    }
    with open(os.path.join(args.out_dir, "error_examples.json"), "w", encoding="utf-8") as f:
        json.dump(samples_export, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Đã lưu kết quả phân tích lỗi tại {args.out_dir}/")

    plot_error_report(report, args.fig_out, save_pdf=args.pdf, model_id=args.model_id or "QA")


if __name__ == "__main__":
    main()
