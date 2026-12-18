"""Chấm lại các checkpoint QA cần sửa cấu hình và chạy S6 cho checkpoint tốt nhất."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from table import RUN_ORDER

ROOT = Path(__file__).resolve().parents[1]
# max_len, stride, tắt sliding window
RECHECK = {
    "run2_phobert_nosw": (256, 64, True),
    "run2_xlmr_lr5e-5_ep4_nosw": (384, 128, True),
    "run2_xlmr_lr5e-5_ep4_len512": (512, 128, False),
    "run4_phobert_dual3c_rdrop": (256, 64, False),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True, help="Thư mục chứa các run/best_model")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results/qa_final")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--saved-s6", type=Path,
                        help="Dùng các eval_metrics_summary.json đã chấm và thư mục S6 từ cùng lần chạy")
    parser.add_argument("--plan", action="store_true", help="Chỉ xem các cấu hình cần chấm")
    args = parser.parse_args()
    summaries = {
        p.stem.removeprefix("metrics_summary_"): p
        for p in (ROOT / "results/qa/run").glob("metrics_summary_*.json")
    }
    expected = [key for key, _ in RUN_ORDER if key.startswith(("run1_", "run2_", "run3_", "run4_"))]
    missing = set(expected) - summaries.keys()
    if missing:
        parser.error("Thiếu summary gốc: " + ", ".join(sorted(missing)))
    for name, (length, stride, no_sw) in RECHECK.items():
        print(f"{name}: max_len={length}, stride={stride}, sliding_window={not no_sw}", flush=True)
    if args.plan:
        return
    data, out, checkpoints = args.data.resolve(), args.out.resolve(), args.checkpoints.resolve()
    for split in ("val", "test"):
        if not (data / f"{split}.jsonl").is_file():
            parser.error(f"Thiếu {data / (split + '.jsonl')}")
    checked = set()

    def evaluate(name, length, stride, no_sw):
        directory = checkpoints / name
        if not args.saved_s6:
            if not (directory / "best_model").is_dir():
                parser.error(f"Thiếu checkpoint {directory / 'best_model'}")
            run("qa/train.py", "--eval_only", "--output_dir", directory,
                "--run_name", name, "--log_dir", out / "logs", "--val_file", data / "val.jsonl",
                "--test_file", data / "test.jsonl", "--max_len", length, "--stride", stride,
                "--batch_size", args.batch_size, "--no_save_nbest",
                *(["--no_sliding_window"] if no_sw else []),
                *(["--dual_head"] if "dual3c" in name else []))
        summary = directory / "eval_metrics_summary.json"
        metrics = read(summary)
        cfg = metrics["config"]
        if (cfg["max_len"], cfg["stride"], cfg["no_sliding_window"]) != (length, stride, no_sw):
            raise ValueError(f"{name}: cấu hình thực tế khác cấu hình yêu cầu")
        if not cfg["eval_only"] or Path(cfg["model_name"]).parent.name != name:
            raise ValueError(f"{name}: sai checkpoint đánh giá")
        summaries[name] = summary
        checked.add(name)

    for name, settings in RECHECK.items():
        evaluate(name, *settings)

    while True:
        ordered = expected + sorted(summaries.keys() - set(expected))
        winner = max(ordered, key=lambda name: read(summaries[name])["val_metrics_tuned"]["F1"])
        cfg = read(summaries[winner])["config"]
        if winner in checked:
            break
        evaluate(winner, cfg["max_len"], cfg["stride"], cfg["no_sliding_window"])

    print(f"Checkpoint được chọn theo Val F1: {winner}", flush=True)
    best = read(summaries[winner])
    for name, path in summaries.items():
        metrics = read(path)
        for key in ("val_metrics_tuned", "test_metrics"):
            if not metrics[key]["total"] or metrics[key]["total"] != best[key]["total"]:
                raise ValueError(f"{name}: số mẫu {key} không khớp")
    final_runs = out / "run"
    final_runs.mkdir(parents=True, exist_ok=True)
    for name, path in summaries.items():
        shutil.copyfile(path, final_runs / f"metrics_summary_{name}.json")
    checkpoint = checkpoints / winner
    analysis = out / winner
    run("qa/error_analysis.py", "--pred_file", checkpoint / "eval_test_predictions.json",
        "--model_id", winner, "--out_dir", analysis, "--fig_out", analysis / "error_analysis.png", "--pdf")
    overall = read(analysis / "error_report.json")["overall"]
    if (overall["count"] != best["test_metrics"]["total"] or
            any(overall[key] != best["test_metrics"][key] for key in ("EM", "F1"))):
        raise ValueError("Dự đoán test không khớp với summary của checkpoint được chọn")
    rag_dir = analysis / "s6"
    rag_dir.mkdir(exist_ok=True)
    for retriever in ("dense", "bm25"):
        if args.saved_s6:
            matches = list(args.saved_s6.glob(f"s6_*_{retriever}_k3_metrics.json"))
            if len(matches) != 1:
                parser.error(f"Cần đúng một kết quả S6 top-3 cho {retriever}")
            source = matches[0]
            s6 = read(source)
            if (s6["model_id"] != winner or s6["retriever"] != retriever or s6["top_k"] != 3
                    or s6["null_thresh"] != best["best_null_threshold"]
                    or s6["best_dual_gamma"] != best["best_dual_gamma"]
                    or any(s6[key] != cfg[key] for key in ("max_len", "stride", "no_sliding_window"))):
                parser.error(f"S6 {retriever} không khớp cấu hình QA đã chọn")
            predictions = source.with_name(source.stem.removesuffix("_metrics") + ".jsonl")
            for path in (source, predictions):
                if path.resolve().parent != rag_dir:
                    shutil.copyfile(path, rag_dir / path.name)
            continue
        run("scripts/run_s6_extractive.py", "--model_dir", checkpoint / "best_model",
            "--model_id", winner, "--retriever", retriever, "--output_dir", rag_dir,
            "--max_len", cfg["max_len"], "--stride", cfg["stride"], "--batch_size", args.batch_size,
            *(["--no_sliding_window"] if cfg["no_sliding_window"] else []))
    run("scripts/table.py", "--run-dir", final_runs, "--error-file", analysis / "error_report.json",
        "--rag-dir", rag_dir, "--data-dir", data, "--out", out / "TABLES.md")


if __name__ == "__main__":
    main()
