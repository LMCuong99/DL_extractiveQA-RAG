"""Tái tạo toàn bộ các bảng kết quả Extractive QA & Reader S6 (TV1) -> results/qa/TABLES.md

Chạy từ thư mục gốc của repo:
    python scripts/table.py

Đọc dữ liệu từ:
- data/processed/{train,val,test}.jsonl : (tùy chọn) tự tính thống kê Bảng 1
- results/qa/run/metrics_summary_*.json : các cấu hình huấn luyện XLM-R
- results/qa/error_report.json          : báo cáo phân tích lỗi từ qa/error_analysis.py
- results/rag/s6_*_metrics.json         : kết quả dùng XLM-R làm Extractive Reader trong RAG (S6)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

RUN_ORDER = [
    ("run1_xlmr_lr2e-5_ep4_len384", "Vòng 1 (XLM-R): lr=2e-5, ep=4, len=384"),
    ("run1_xlmr_lr3e-5_ep4_len384", "Vòng 1 (XLM-R): lr=3e-5, ep=4, len=384"),
    ("run1_xlmr_lr5e-5_ep4_len384", "Vòng 1 (XLM-R): lr=5e-5, ep=4, len=384"),
    ("run2_xlmr_lr5e-5_ep4_len512", "Vòng 2 (XLM-R): lr=5e-5, ep=4, len=512"),
    ("run2_xlmr_lr5e-5_ep4_nosw", "Vòng 2 (XLM-R): lr=5e-5, ep=4, len=384 (No SW)"),
    ("run3_xlmr_dual3c", "Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class Window)"),
    ("run4_xlmr_dual3c_rdrop", "Cải tiến (XLM-R): + Span-Aware Dual-Head (3-class) + R-Drop"),
    ("run1_phobert_lr2e-5_ep4_len256", "Vòng 1 (PhoBERT-v2): lr=2e-5, ep=4, len=256"),
    ("run1_phobert_lr3e-5_ep4_len256", "Vòng 1 (PhoBERT-v2): lr=3e-5, ep=4, len=256"),
    ("run1_phobert_lr5e-5_ep4_len256", "Vòng 1 (PhoBERT-v2): lr=5e-5, ep=4, len=256"),
    ("run2_phobert_nosw", "Vòng 2 (PhoBERT-v2): len=256 (No SW)"),
    ("run3_phobert_dual3c", "Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class Window)"),
    ("run4_phobert_dual3c_rdrop", "Cải tiến (PhoBERT-v2): + Span-Aware Dual-Head (3-class) + R-Drop"),
    ("run_phobert_lr3e-5_ep4_len256", "PhoBERT-v2: lr=3e-5, ep=4, len=256"),
    ("run_phobert_lr5e-5_ep4_len256", "PhoBERT-v2: lr=5e-5, ep=4, len=256"),
]

SHORT_TEX_NAMES = {
    "run1_xlmr_lr2e-5_ep4_len384": "XLM-R: lr=2e-5, ep=4, L=384",
    "run1_xlmr_lr3e-5_ep4_len384": "XLM-R: lr=3e-5, ep=4, L=384",
    "run1_xlmr_lr5e-5_ep4_len384": "XLM-R: lr=5e-5, ep=4, L=384",
    "run2_xlmr_lr5e-5_ep4_len512": "XLM-R: lr=5e-5, ep=4, L=512",
    "run2_xlmr_lr5e-5_ep4_nosw": "XLM-R: lr=5e-5, ep=4, L=384 (No SW)",
    "run3_xlmr_dual3c": "XLM-R + Dual-Head (3c)",
    "run4_xlmr_dual3c_rdrop": "XLM-R + Dual-Head (3c) + R-Drop",
    "run1_phobert_lr2e-5_ep4_len256": "PhoBERT-v2: lr=2e-5, ep=4, L=256",
    "run1_phobert_lr3e-5_ep4_len256": "PhoBERT-v2: lr=3e-5, ep=4, L=256",
    "run1_phobert_lr5e-5_ep4_len256": "PhoBERT-v2: lr=5e-5, ep=4, L=256",
    "run2_phobert_nosw": "PhoBERT-v2: L=256 (No SW)",
    "run3_phobert_dual3c": "PhoBERT-v2 + Dual-Head (3c)",
    "run4_phobert_dual3c_rdrop": "PhoBERT-v2 + Dual-Head (3c) + R-Drop",
    "run_phobert_lr3e-5_ep4_len256": "PhoBERT-v2: lr=3e-5, ep=4, L=256",
    "run_phobert_lr5e-5_ep4_len256": "PhoBERT-v2: lr=5e-5, ep=4, L=256",
}

# Thống kê mặc định của bộ taidng/UIT-ViQuAD2.0 sau khi chia theo bài viết (seed=42, 0% rò rỉ)
DEFAULT_DATASET_STATS = [
    ("Train (90% train gốc)", 124, 3588, 24932, 16875, 8057, 32.32, 179.8, 10.1),
    ("Validation (10% train gốc)", 14, 513, 3522, 2363, 1159, 32.91, 186.6, 9.2),
    ("Test (Official Dev, độc lập)", 19, 557, 3814, 2653, 1161, 30.44, 170.7, 9.8),
]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def load_runs(run_dir: Path) -> List[Dict]:
    by_name: Dict[str, Dict] = {}
    for p in sorted(run_dir.glob("metrics_summary_*.json")):
        d = load_json(p)
        if d.get("config", {}).get("eval_only"):
            d["run_name"] = p.stem.removeprefix("metrics_summary_")
        by_name[d["run_name"]] = d

    ordered = []
    for key, label in RUN_ORDER:
        if key in by_name:
            item = dict(by_name.pop(key))
            item["_label"] = label
            ordered.append(item)
    for key, d in sorted(by_name.items()):
        item = dict(d)
        item["_label"] = key
        ordered.append(item)
    return ordered


def _stats_from_jsonl(path: Path, label: str):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    arts = len({r["title"] for r in rows})
    paras = len({r["context"] for r in rows})
    noans = sum(1 for r in rows if r.get("is_impossible"))
    hasans = n - noans
    avg_ctx = round(sum(len(r["context"].split()) for r in rows) / max(1, n), 1)
    ans_lens = [
        len(r["answers"]["text"][0].split())
        for r in rows
        if (not r.get("is_impossible")) and r.get("answers", {}).get("text")
    ]
    avg_ans = round(sum(ans_lens) / max(1, len(ans_lens)), 1)
    pct_no = round(100.0 * noans / max(1, n), 2)
    return (label, arts, paras, n, hasans, noans, pct_no, avg_ctx, avg_ans)


def build_dataset_table(data_dir: Path) -> List[str]:
    """Bảng 1: Thống kê bộ dữ liệu taidng/UIT-ViQuAD2.0 (tự tính từ data/processed nếu có)."""
    split_files = [
        (data_dir / "train.jsonl", "Train (90% train gốc)"),
        (data_dir / "val.jsonl", "Validation (10% train gốc)"),
        (data_dir / "test.jsonl", "Test (Official Dev, độc lập)"),
    ]
    if all(p.exists() for p, _ in split_files):
        stats = [_stats_from_jsonl(p, lbl) for p, lbl in split_files]
    else:
        stats = DEFAULT_DATASET_STATS

    lines = [
        "## Bảng 1. Thống kê bộ dữ liệu `taidng/UIT-ViQuAD2.0` sau khi chia theo bài viết (seed=42)\n",
        "| Tập dữ liệu | Số bài viết | Số đoạn văn | Tổng câu hỏi | Có đáp án (HasAns) | Không đáp án (NoAns) | % NoAns | Dài Context TB (từ) | Dài Đáp án TB (từ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arts, paras, tot, has, no, pct, ctx_w, ans_w in stats:
        lines.append(
            f"| {label} | {arts} | {fmt_int(paras)} | {fmt_int(tot)} | {fmt_int(has)} "
            f"| {fmt_int(no)} | {pct:.2f}% | {ctx_w:.1f} | {ans_w:.1f} |"
        )
    return lines


def build_tuning_tables(runs: List[Dict]) -> List[str]:
    """Bảng 2, Bảng 3 & Bảng 3B: Tinh chỉnh siêu tham số, ngưỡng null và diễn biến theo epoch."""
    if not runs:
        return ["\n## Bảng 2. Tinh chỉnh siêu tham số XLM-R\n", "_Chưa tìm thấy file run trong `results/qa/run/`._"]

    best_run = max(runs, key=lambda r: r.get("val_metrics_tuned", {}).get("F1", 0.0))
    best_name = best_run["run_name"]

    ref_val = best_run.get("val_metrics_tuned", {})
    ref_test = best_run.get("test_metrics", {})
    val_tot = int(ref_val.get("total", 0))
    test_tot = int(ref_test.get("total", 0))
    test_has = int(ref_test.get("HasAns_total", 0))
    test_no = int(ref_test.get("NoAns_total", 0))

    has_phobert = any(
        "phobert" in r["run_name"].lower() or "phobert" in str(r.get("config", {}).get("model_name", "")).lower()
        for r in runs
    )
    title_models = "`xlm-roberta-base` & `vinai/phobert-base-v2`" if has_phobert else "`xlm-roberta-base`"

    lines = [
        f"\n## Bảng 2. Kết quả tinh chỉnh siêu tham số & Ablation {title_models} (Validation & Test)\n",
        f"Tên cấu hình mô tả checkpoint khi train. Các cột độ dài và cửa sổ ghi thiết lập khi chấm. "
        f"Ngưỡng từ chối được chọn trên Validation ({fmt_int(val_tot)} câu) trước khi đánh giá cố định "
        f"trên Test ({fmt_int(test_tot)} câu: {fmt_int(test_has)} HasAns, {fmt_int(test_no)} NoAns).\n",
        "| Cấu hình checkpoint | Nguồn | Cửa sổ khi chấm | max_len khi chấm | γ (Val) | $\\tau_{\\text{null}}$ (Val) | Val EM | Val F1 | Test EM | Test F1 | Test HasAns EM / F1 | Test NoAns Acc (EM) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in runs:
        cfg = r.get("config", {})
        val_t = r.get("val_metrics_tuned", {})
        test = r.get("test_metrics", {})
        thresh = r.get("best_null_threshold", 0.0)
        source = "eval_only" if cfg.get("eval_only") else "lúc train"
        gamma = r.get("best_dual_gamma")
        gamma_label = "—" if gamma is None else f"{gamma:.2f}"
        window = "tắt" if cfg.get("no_sliding_window") else f"stride={cfg.get('stride')}"
        is_best = r["run_name"] == best_name
        b = "**" if is_best else ""
        lbl = f"{r['_label']} (**Best Val F1**)" if is_best else r["_label"]

        lines.append(
            f"| {lbl} | {source} | {window} | {cfg.get('max_len')} | {gamma_label} "
            f"| {thresh:+.4f} | {b}{val_t.get('EM', 0):.2f}{b} | {b}{val_t.get('F1', 0):.2f}{b} "
            f"| {b}{test.get('EM', 0):.2f}{b} | {b}{test.get('F1', 0):.2f}{b} "
            f"| {test.get('HasAns_EM', 0):.2f} / {test.get('HasAns_F1', 0):.2f} "
            f"| {test.get('NoAns_EM', 0):.2f} |"
        )

    # Bảng 3: Ảnh hưởng của tinh chỉnh ngưỡng null trên Validation & Test
    lines += [
        f"\n## Bảng 3. Ảnh hưởng của tinh chỉnh ngưỡng từ chối $\\tau_{{\\text{{null}}}}$ trên tập Validation (n = {fmt_int(val_tot)}) và Test (n = {fmt_int(test_tot)})\n",
        "| Cấu hình | $\\tau_{\\text{null}}^*$ (Val) | Val EM / F1 ($\\tau=0$) | Val EM / F1 ($\\tau^*$) | $\\Delta$ Val (EM / F1) | Test EM / F1 ($\\tau=0$) | Test EM / F1 ($\\tau^*$) | $\\Delta$ Test (EM / F1) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        v0 = r.get("val_metrics_thresh_0", {})
        vt = r.get("val_metrics_tuned", {})
        t0 = r.get("test_metrics_thresh_0", {})
        tt = r.get("test_metrics", {})
        thresh = r.get("best_null_threshold", 0.0)
        dv_em = vt.get("EM", 0.0) - v0.get("EM", 0.0)
        dv_f1 = vt.get("F1", 0.0) - v0.get("F1", 0.0)
        if t0:
            t0_str = f"{t0.get('EM', 0):.2f} / {t0.get('F1', 0):.2f}"
            dt_em = tt.get("EM", 0.0) - t0.get("EM", 0.0)
            dt_f1 = tt.get("F1", 0.0) - t0.get("F1", 0.0)
            dt_str = f"{dt_em:+.2f} / {dt_f1:+.2f}"
        else:
            t0_str = "—"
            dt_str = "—"
        lines.append(
            f"| {r['_label']} | {thresh:+.4f} "
            f"| {v0.get('EM', 0):.2f} / {v0.get('F1', 0):.2f} "
            f"| {vt.get('EM', 0):.2f} / {vt.get('F1', 0):.2f} "
            f"| {dv_em:+.2f} / {dv_f1:+.2f} "
            f"| {t0_str} "
            f"| {tt.get('EM', 0):.2f} / {tt.get('F1', 0):.2f} "
            f"| {dt_str} |"
        )

    # Bảng 3B: Diễn biến eval_loss vs Val EM/F1 qua từng epoch của run tốt nhất
    hist = best_run.get("epoch_history") or []
    if hist:
        lines += [
            f"\n### Bảng 3B. Diễn biến `eval_loss` và Val EM/F1 qua từng epoch (`{best_name}`)\n",
            "| Epoch | Step | `eval_loss` | $\\tau_{\\text{null}}^*$ | Val EM | Val F1 | Val HasAns F1 | Val NoAns Acc |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ep in hist:
            vm = ep.get("val_metrics_tuned", {})
            lines.append(
                f"| {int(ep.get('epoch', 0))} | {ep.get('global_step', '')} | {ep.get('eval_loss', 0):.4f} "
                f"| {ep.get('best_null_threshold', 0):+.4f} | {vm.get('EM', 0):.2f} | {vm.get('F1', 0):.2f} "
                f"| {vm.get('HasAns_F1', 0):.2f} | {vm.get('NoAns_EM', 0):.2f} |"
            )

    return lines


def _match_error_model_name(err_data: Dict, runs: List[Dict]) -> str:
    if err_data.get("model_id"):
        return str(err_data["model_id"])
    ov = err_data.get("overall", {})
    for r in runs:
        tm = r.get("test_metrics", {})
        if tm.get("EM") == ov.get("EM") and tm.get("F1") == ov.get("F1"):
            return r["run_name"]
    return "chưa xác định checkpoint"


def build_error_tables(err_path: Path, runs: List[Dict]) -> List[str]:
    """Bảng 4 & Bảng 5: Đọc trực tiếp error_report.json (đầu ra qa/error_analysis.py)."""
    if not err_path.exists():
        return ["\n## Bảng 4. Phân tích lỗi trên tập Test\n", f"_Chưa có `{err_path}`._"]

    d = load_json(err_path)
    model_id = _match_error_model_name(d, runs)
    ov = d.get("overall", {})
    total = int(ov.get("count") or d.get("total") or 0)
    eb = d.get("error_breakdown", {})

    c_exact = int(eb.get("HasAns_Exact (EM=1)", {}).get("count", 0))
    c_partial = int(eb.get("HasAns_Partial (0<F1<1)", {}).get("count", 0))
    c_wrong = int(eb.get("HasAns_WrongSpan (F1=0, pred!='')", {}).get("count", 0))
    c_fn = int(eb.get("HasAns_FalseAbstain (bỏ qua câu có đáp án)", {}).get("count", 0))
    c_tn = int(eb.get("NoAns_CorrectAbstain (từ chối đúng)", {}).get("count", 0))
    c_fp = int(eb.get("NoAns_FalseAnswer (trả lời bừa câu NoAns)", {}).get("count", 0))

    n_has = c_exact + c_partial + c_wrong + c_fn
    n_no = c_tn + c_fp
    total = total or (n_has + n_no)

    rows_err = [
        ("HasAns (Có đáp án)", "Đúng hoàn toàn (`EM = 1`)", c_exact, n_has, total),
        ("HasAns (Có đáp án)", "Đúng một phần / lệch biên (`0 < F1 < 1`)", c_partial, n_has, total),
        ("HasAns (Có đáp án)", "Trích xuất sai hoàn toàn (`F1 = 0, pred != ''`)", c_wrong, n_has, total),
        ("HasAns (Có đáp án)", "Từ chối sai / bỏ sót đáp án (False Negative)", c_fn, n_has, total),
        ("NoAns (Không đáp án)", "Từ chối đúng (True Negative)", c_tn, n_no, total),
        ("NoAns (Không đáp án)", "Trả lời bừa câu không có đáp án (False Positive)", c_fp, n_no, total),
    ]

    lines = [
        f"\n## Bảng 4. Phân rã kết quả và lỗi trên tập Test (`{model_id}`, EM = {ov.get('EM', 0):.2f}, F1 = {ov.get('F1', 0):.2f})\n",
        "| Nhóm câu hỏi | Phân loại kết quả / lỗi | Số câu | Tỉ lệ trong nhóm (%) | Tỉ lệ toàn tập Test (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for grp, desc, cnt, grp_tot, all_tot in rows_err:
        p_grp = 100.0 * cnt / grp_tot if grp_tot else 0.0
        p_all = 100.0 * cnt / all_tot if all_tot else 0.0
        lines.append(f"| {grp} | {desc} | {cnt:,} | {p_grp:.2f}% | {p_all:.2f}% |")

    qtypes = d.get("by_question_type", {})
    if isinstance(qtypes, dict) and qtypes:
        lines += [
            f"\n## Bảng 5A. Hiệu năng theo loại câu hỏi trên tập Test (n = {fmt_int(total)})\n",
            "| Loại câu hỏi | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for qtype, st in sorted(qtypes.items(), key=lambda kv: kv[1].get("F1", 0), reverse=True):
            cnt = int(st.get("count", 0))
            pct = 100.0 * cnt / total if total else 0.0
            lines.append(f"| {qtype} | {cnt:,} | {pct:.2f}% | {st.get('EM', 0):.2f} | {st.get('F1', 0):.2f} |")

    alens = d.get("by_answer_length", {})
    if isinstance(alens, dict) and alens:
        bucket_order = ["Ngắn (1–3 từ)", "Trung bình (4–10 từ)", "Dài (>10 từ)", "NoAns (0 từ)"]
        ordered_keys = [k for k in bucket_order if k in alens] + [k for k in alens if k not in bucket_order]
        lines += [
            f"\n## Bảng 5B. Hiệu năng theo độ dài đáp án trên tập Test (n = {fmt_int(total)})\n",
            "| Nhóm độ dài đáp án | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for k in ordered_keys:
            st = alens[k]
            cnt = int(st.get("count", 0))
            pct = 100.0 * cnt / total if total else 0.0
            lines.append(
                f"| {k} | {cnt:,} | {pct:.2f}% | {st.get('EM', 0):.2f} | {st.get('F1', 0):.2f} |"
            )

    return lines


def build_s6_table(rag_dir: Path) -> List[str]:
    """Bảng 6: Kết quả Extractive Reader (XLM-R / PhoBERT / Dual-Head) trong RAG (cấu hình S6)."""
    items = []
    for extra_p in sorted(rag_dir.glob("s6*_metrics.json")):
        m = load_json(extra_p)
        ret_lbl = "Dense (`e5-base`)" if m.get("retriever") == "dense" else "BM25 (`pyvi`)"
        cfg_lbl = m.get("config") or extra_p.stem.replace("_metrics", "")
        mdl_lbl = m.get("model_id", "")
        tau_lbl = m.get("null_thresh", 0.0)
        items.append((f"{cfg_lbl} (`{mdl_lbl}`, $\\tau={tau_lbl:+.2f}$) – {ret_lbl}, top-{m['top_k']}", m))

    if not items:
        return ["\n## Bảng 6. Kết quả Extractive Reader XLM-R trong RAG (S6)\n", "_Chưa có file `results/rag/s6_*`._"]

    lines = [
        "\n## Bảng 6. Kết quả Extractive Reader trong RAG (S6)\n",
        "Reader đọc từng chunk, chọn span có `null_score_diff` nhỏ nhất rồi áp ngưỡng từ chối.\n",
        "| Cấu hình Reader + Retriever | Overall Token-F1 | In-corpus Token-F1 | Hit Token-F1 | Miss Token-F1 | Từ chối sai trên câu có đáp án | Từ chối đúng trên câu ngoài kho |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in items:
        ans = m.get("answerable", {})
        hm = m.get("hit_miss", {})
        hit = hm.get("hit", {})
        miss = hm.get("miss", {})
        ooc = m.get("out_of_corpus", {})
        lines.append(
            f"| {label} | **{m.get('overall_token_f1', 0):.2f}** | {ans.get('token_f1', 0):.2f} "
            f"| {hit.get('token_f1', 0):.2f} (n={hit.get('n', 0)}) "
            f"| {miss.get('token_f1', 0):.2f} (n={miss.get('n', 0)}) "
            f"| {ans.get('false_refusal_rate', 0):.2f}% | **{ooc.get('refusal_accuracy', 0):.2f}%** |"
        )

    lines += [
        "\n### Bảng 6B. Phân tích S6 theo loại câu hỏi\n",
        "| Cấu hình Reader + Retriever | Loại câu hỏi | Số câu (n) | Token-F1 | Tỉ lệ từ chối |",
        "|---|---|---:|---:|---:|",
    ]
    type_labels = {
        "fact": "`fact` (Tra cứu sự kiện)",
        "number": "`number` (Con số / Thời hạn)",
        "condition": "`condition` (Điều kiện)",
        "multi": "`multi` (Ghép nhiều Điều)",
        "out_of_corpus": "`out_of_corpus` (Ngoài kho)",
    }
    for label, m in items:
        for t, row in m.get("by_type", {}).items():
            lines.append(
                f"| {label} | {type_labels.get(t, t)} | {row['n']} | {row['token_f1']:.2f} "
                f"| {row['refusal_rate']:.2f}% |"
            )

    return lines


def build_latex_appendix(runs: List[Dict]) -> List[str]:
    """Sinh sẵn mã LaTeX chuẩn ACL (booktabs) cho bảng kết quả chính của TV1."""
    if not runs:
        return []
    best_run = max(runs, key=lambda r: r.get("val_metrics_tuned", {}).get("F1", 0.0))
    best_name = best_run["run_name"]
    val_n = int(best_run.get("val_metrics_tuned", {}).get("total", 3522))
    test_n = int(best_run.get("test_metrics", {}).get("total", 3814))
    val_tex = f"{val_n:,}".replace(",", "{,}")
    test_tex = f"{test_n:,}".replace(",", "{,}")

    has_phobert = any(
        "phobert" in r["run_name"].lower() or "phobert" in str(r.get("config", {}).get("model_name", "")).lower()
        for r in runs
    )
    tex_col_title = "\\textbf{Mô hình / Cấu hình}" if has_phobert else "\\textbf{Cấu hình XLM-R}"
    tex_caption_models = "XLM-RoBERTa-base và PhoBERT-base-v2" if has_phobert else "XLM-RoBERTa-base"

    tex = [
        "\n## Phụ lục: Mã LaTeX chuẩn ACL (`booktabs`) cho Báo cáo Overleaf\n",
        "```latex",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        f"{tex_col_title} & $\\tau_{{\\text{{null}}}}$ & \\textbf{{Val F1}} & \\textbf{{Test EM}} & \\textbf{{Test F1}} & \\textbf{{HasAns F1}} & \\textbf{{NoAns EM}} \\\\",
        "\\midrule",
    ]
    for r in runs:
        raw_name = SHORT_TEX_NAMES.get(r["run_name"], r["run_name"].replace("_", "\\_"))
        cfg = r.get("config", {})
        if cfg.get("eval_only"):
            window = "No SW" if cfg.get("no_sliding_window") else "SW"
            raw_name += f" (eval L={cfg.get('max_len')}, {window})"
        else:
            raw_name += " (train)"
        vt = r.get("val_metrics_tuned", {})
        te = r.get("test_metrics", {})
        th = r.get("best_null_threshold", 0.0)
        if r["run_name"] == best_name:
            tex.append(
                f"\\textbf{{{raw_name}}} & {th:+.2f} & \\textbf{{{vt.get('F1', 0):.2f}}} & "
                f"\\textbf{{{te.get('EM', 0):.2f}}} & \\textbf{{{te.get('F1', 0):.2f}}} & "
                f"{te.get('HasAns_F1', 0):.2f} & {te.get('NoAns_EM', 0):.2f} \\\\"
            )
        else:
            tex.append(
                f"{raw_name} & {th:+.2f} & {vt.get('F1', 0):.2f} & "
                f"{te.get('EM', 0):.2f} & {te.get('F1', 0):.2f} & "
                f"{te.get('HasAns_F1', 0):.2f} & {te.get('NoAns_EM', 0):.2f} \\\\"
            )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Kết quả tinh chỉnh siêu tham số và ablation của {tex_caption_models} trên UIT-ViQuAD 2.0 (Val $n={val_tex}$; Test $n={test_tex}$).}}",
        "\\label{tab:qa-results}",
        "\\end{table}",
        "```",
    ]
    return tex


def main():
    ap = argparse.ArgumentParser(description="Tái tạo bảng kết quả Extractive QA & S6 (TV1)")
    ap.add_argument("--data-dir", default="data/processed", help="Thư mục chứa train/val/test.jsonl")
    ap.add_argument("--run-dir", default="results/qa/run", help="Thư mục chứa metrics_summary_*.json")
    ap.add_argument("--error-file", help="File phân tích lỗi (mặc định tìm theo checkpoint có Val F1 cao nhất)")
    ap.add_argument("--rag-dir", default="results/rag", help="Thư mục chứa kết quả S6")
    ap.add_argument("--out", default="results/qa/TABLES.md", help="File Markdown đầu ra")
    args = ap.parse_args()

    runs = load_runs(Path(args.run_dir))

    md: List[str] = [
        "# Kết quả thực nghiệm Extractive QA & Reader S6 (TV1)\n",
    ]
    md += build_dataset_table(Path(args.data_dir))
    md += build_tuning_tables(runs)
    error_file = Path(args.run_dir).parent / "error_report.json"
    if runs:
        best_run = max(runs, key=lambda r: r["val_metrics_tuned"]["F1"])
        best_error = error_file.with_name(f"error_report_{best_run['run_name']}.json")
        if best_error.is_file():
            error_file = best_error
    md += build_error_tables(Path(args.error_file) if args.error_file else error_file, runs)
    md += build_s6_table(Path(args.rag_dir))
    md += build_latex_appendix(runs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n-> Đã ghi bảng tổng hợp vào: {out_path}")


if __name__ == "__main__":
    main()
