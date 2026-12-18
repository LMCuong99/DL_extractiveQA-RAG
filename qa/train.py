import argparse
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from qa.modeling import (
    SpanAwareDualHeadQA,
    is_dual_head_checkpoint,
    load_qa_model,
    symmetric_kl_loss,
)
from qa.postprocess import (
    apply_null_threshold,
    compute_fused_null_diffs,
    postprocess_qa_predictions,
)
from qa.preprocess import ViQuADDataset, convert_samples_to_features, is_phobert_tokenizer
from qa.qa_metrics import (
    compute_exact,
    compute_f1,
    evaluate_qa,
    find_best_dual_fusion_and_threshold,
    find_best_null_threshold,
    metric_max_over_ground_truths,
    extract_gold_answers,
)


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _unwrap_model(model):
    """Bóc lớp bọc DataParallel / DistributedDataParallel (nếu chạy máy nhiều GPU như Kaggle T4x2)."""
    return model.module if hasattr(model, "module") else model


class RDropTrainer(Trainer):
    """Hỗ trợ R-Drop ngay cả khi dùng backbone đơn nhánh `AutoModelForQuestionAnswering`."""

    def __init__(self, *args, rdrop_alpha: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rdrop_alpha = float(rdrop_alpha)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        raw_model = _unwrap_model(model)
        if (
            model.training
            and self.rdrop_alpha > 0.0
            and not isinstance(raw_model, SpanAwareDualHeadQA)
        ):
            out1 = model(**inputs)
            out2 = model(**inputs)
            ce_loss = 0.5 * (out1.loss + out2.loss)
            attn_mask = inputs.get("attention_mask")
            kl_s = symmetric_kl_loss(out1.start_logits, out2.start_logits, mask=attn_mask)
            kl_e = symmetric_kl_loss(out1.end_logits, out2.end_logits, mask=attn_mask)
            loss = ce_loss + self.rdrop_alpha * 0.5 * (kl_s + kl_e)
            return (loss, out1) if return_outputs else loss
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)


def predict_logits(
    model, dataset: ViQuADDataset, batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[float]]:
    """
    Suy luận lấy (start_logits, end_logits, window_logits, avg_loss) trong 1 lần forward duy nhất.
    - Hỗ trợ cả `SpanAwareDualHeadQA` (trả thêm `window_logits` 3 lớp) và `AutoModelForQuestionAnswering`.
    - Nếu dataset có `start_positions`/`end_positions`, tính kèm luôn `avg_loss`.
    """
    was_training = model.training
    raw_model = _unwrap_model(model)
    is_dual_model = isinstance(raw_model, SpanAwareDualHeadQA)
    device = next(raw_model.parameters()).device
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    starts, ends, wins = [], [], []
    loss_sum, n_samples = 0.0, 0

    with torch.no_grad():
        for batch in loader:
            model_inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }
            if "token_type_ids" in batch and getattr(raw_model.config, "type_vocab_size", 1) > 1:
                model_inputs["token_type_ids"] = batch["token_type_ids"].to(device)
            if is_dual_model:
                for key in ("context_mask", "cls_index", "window_labels"):
                    if key in batch:
                        model_inputs[key] = batch[key].to(device)
            if "start_positions" in batch and "end_positions" in batch:
                model_inputs["start_positions"] = batch["start_positions"].to(device)
                model_inputs["end_positions"] = batch["end_positions"].to(device)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = model(**model_inputs)

            starts.append(out.start_logits.float().cpu().numpy())
            ends.append(out.end_logits.float().cpu().numpy())
            if getattr(out, "window_logits", None) is not None:
                wins.append(out.window_logits.float().cpu().numpy())
            if out.loss is not None:
                bs = int(model_inputs["input_ids"].size(0))
                loss_sum += float(out.loss.item()) * bs
                n_samples += bs

    if was_training:
        model.train()

    avg_loss = round(loss_sum / n_samples, 4) if n_samples > 0 else None
    win_arr = np.concatenate(wins, axis=0) if wins else None
    return np.concatenate(starts, axis=0), np.concatenate(ends, axis=0), win_arr, avg_loss


class SaveBestByValF1Callback(TrainerCallback):
    """
    Cuối mỗi epoch: chạy 1 lần forward duy nhất lấy cả eval_loss lẫn logits,
    chấm Val EM / F1 + chọn ngưỡng null và lưu `best_model/` khi Val F1 đạt đỉnh mới.
    """

    def __init__(self, tokenizer, val_samples, val_features, val_dataset, output_dir, tb_dir, args):
        self.tokenizer = tokenizer
        self.val_samples = val_samples
        self.val_features = val_features
        self.val_dataset = val_dataset
        self.best_model_dir = os.path.join(output_dir, "best_model")
        self.history_path = os.path.join(output_dir, "epoch_history.json")
        self.tb_dir = tb_dir
        self.args = args
        self.best_f1 = -1.0
        self.best_epoch = 0.0
        self.history: List[Dict] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return control

        raw_model = _unwrap_model(model)
        start_l, end_l, win_l, eval_loss = predict_logits(
            model, self.val_dataset, batch_size=self.args.batch_size * 2
        )
        win_rank_w = getattr(
            raw_model,
            "win_rank_weight",
            self.args.win_rank_weight if self.args.win_rank_weight is not None else 0.5,
        )
        preds, diffs, nbest = postprocess_qa_predictions(
            self.val_samples,
            self.val_features,
            (start_l, end_l),
            n_best_size=self.args.n_best_size,
            max_answer_length=self.args.max_answer_length,
            window_logits=win_l,
            win_rank_weight=win_rank_w,
        )
        win3_acc = None
        best_gamma = None
        if win_l is not None:
            best_gamma, best_th, _, diffs = find_best_dual_fusion_and_threshold(
                self.val_samples, preds, nbest
            )
            if self.val_features and "window_labels" in self.val_features[0]:
                gold_w = np.array([f["window_labels"] for f in self.val_features], dtype=np.int64)
                pred_w = np.argmax(win_l, axis=-1)
                win3_acc = round(100.0 * float(np.mean(gold_w == pred_w)), 2)
        else:
            best_th, _ = find_best_null_threshold(self.val_samples, preds, diffs)
        val_m = evaluate_qa(self.val_samples, preds, diffs, null_threshold=best_th)

        epoch = round(float(state.epoch or 0.0), 2)
        step = int(state.global_step)
        is_best = val_m["F1"] > self.best_f1
        extra_str = ""
        if win_l is not None:
            extra_str = f" | gamma={best_gamma:.2f}"
            if win3_acc is not None:
                extra_str += f" | Win3_Acc={win3_acc:.2f}%"
        print(
            f"\n[Epoch {epoch:.1f}] eval_loss={eval_loss} | "
            f"Val EM={val_m['EM']:.2f} | Val F1={val_m['F1']:.2f} | "
            f"HasAns_F1={val_m.get('HasAns_F1', 0):.2f} | NoAns_EM={val_m.get('NoAns_EM', 0):.2f} | "
            f"tau={best_th:+.4f}{extra_str}" + (" *BEST*" if is_best else "")
        )

        # Ghi trực tiếp eval_loss & các chỉ số Val QA lên TensorBoard
        writer = SummaryWriter(log_dir=self.tb_dir)
        if eval_loss is not None:
            writer.add_scalar("val/eval_loss", eval_loss, step)
        for key in ("EM", "F1", "HasAns_F1", "NoAns_EM"):
            if key in val_m:
                writer.add_scalar(f"val/{key}", val_m[key], step)
        writer.add_scalar("val/tau", float(best_th), step)
        if best_gamma is not None:
            writer.add_scalar("val/gamma", float(best_gamma), step)
        if win3_acc is not None:
            writer.add_scalar("val/win3_acc", float(win3_acc), step)
        writer.close()

        hist_row = {
            "epoch": epoch,
            "global_step": step,
            "eval_loss": eval_loss,
            "best_null_threshold": round(best_th, 6),
            "val_metrics_tuned": val_m,
        }
        if best_gamma is not None:
            hist_row["best_gamma"] = best_gamma
        if win3_acc is not None:
            hist_row["win3_acc"] = win3_acc
        self.history.append(hist_row)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

        if is_best:
            self.best_f1 = val_m["F1"]
            self.best_epoch = epoch
            if isinstance(raw_model, SpanAwareDualHeadQA) and best_gamma is not None:
                raw_model.best_gamma = float(best_gamma)
            os.makedirs(self.best_model_dir, exist_ok=True)
            raw_model.save_pretrained(self.best_model_dir)
            self.tokenizer.save_pretrained(self.best_model_dir)
            print(f"[INFO] Đã lưu best_model (Val F1={self.best_f1:.2f}) -> {self.best_model_dir}")

        return control


def save_nbest_predictions(nbest_predictions: Dict[str, List[Dict]], output_path: str) -> None:
    """Làm tròn số thực và lưu danh sách n-best ứng viên từng câu (phục vụ Ensemble XLM-R + PhoBERT)."""
    compact: Dict[str, List[Dict]] = {}
    for qid, cands in nbest_predictions.items():
        rows = []
        for c in cands:
            rows.append(
                {
                    k: (round(v, 5) if isinstance(v, float) else v)
                    for k, v in c.items()
                }
            )
        compact[qid] = rows
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False)


def save_detailed_predictions(samples, raw_preds, final_preds, null_diffs, output_path: str) -> None:
    """Lưu dự đoán từng câu trên tập Test để chạy qa/error_analysis.py."""
    records = []
    for s in samples:
        qid = str(s["id"])
        golds = extract_gold_answers(s)
        pred = final_preds.get(qid, "")
        records.append({
            "id": qid,
            "question": s["question"],
            "context": s["context"],
            "is_impossible": not golds,
            "gold_answers": golds,
            "raw_span_pred": raw_preds.get(qid, ""),
            "final_pred": pred,
            "null_score_diff": round(null_diffs.get(qid, 0.0), 4),
            "em": metric_max_over_ground_truths(compute_exact, pred, golds),
            "f1": round(metric_max_over_ground_truths(compute_f1, pred, golds), 4),
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def resolve_safe_max_len_and_stride(
    model, tokenizer, max_len: int, stride: int, model_name: str
) -> Tuple[int, int]:
    """
    Kiểm tra giới hạn vị trí của backbone (vd: PhoBERT có max_position_embeddings=258 -> tối đa 256 token)
    để tự động hạ `max_len` và `stride`, tránh lỗi tràn bảng position embedding trên GPU.
    """
    max_pos = getattr(model.config, "max_position_embeddings", None)
    model_type = getattr(model.config, "model_type", "")
    limit = max_len
    if max_pos is not None and max_pos > 0:
        if model_type in ("roberta", "xlm-roberta", "camembert"):
            pad_id = getattr(model.config, "pad_token_id", 1)
            pad_id = 1 if pad_id is None else int(pad_id)
            limit = int(max_pos) - (pad_id + 1)
        else:
            limit = int(max_pos)
    if is_phobert_tokenizer(tokenizer):
        limit = min(limit, 256)

    if max_len > limit:
        new_stride = 64 if stride >= limit // 2 else stride
        print(
            f"[WARN] Mô hình '{model_name}' chỉ hỗ trợ tối đa {limit} token "
            f"(max_position_embeddings={max_pos}); tự động hạ --max_len {max_len} -> {limit}"
            + (f" và --stride {stride} -> {new_stride}." if new_stride != stride else ".")
        )
        return limit, new_stride
    return max_len, stride


def main():
    parser = argparse.ArgumentParser(description="Fine-tune XLM-R / PhoBERT cho Extractive QA (UIT-ViQuAD 2.0)")
    parser.add_argument("--model_name", type=str, default=None, help="Mặc định xlm-roberta-base (hoặc best_model khi --eval_only)")
    parser.add_argument("--train_file", type=str, default="data/processed/train.jsonl")
    parser.add_argument("--val_file", type=str, default="data/processed/val.jsonl")
    parser.add_argument("--test_file", type=str, default="data/processed/test.jsonl")
    parser.add_argument("--output_dir", type=str, help="Thư mục kết quả (mặc định tách theo cấu hình)")
    parser.add_argument("--log_dir", type=str, default="logs/tensorboard")
    parser.add_argument("--run_name", type=str, default=None)

    # Siêu tham số huấn luyện
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2, help="Batch hiệu dụng = batch_size * grad_accum (8*2=16)")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--seed", type=int, default=42)

    # Kiến trúc mở rộng: Span-Aware Dual-Head (3-class Window) + R-Drop
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--baseline", action="store_true", help="Chạy QA một đầu, tắt R-Drop (mặc định)")
    variants.add_argument(
        "--dual_head",
        action="store_true",
        help="Bật kiến trúc tự cài Span-Aware Dual-Head (Start-Conditioned End + 3-class Window Verifier)",
    )
    variants.add_argument("--rdrop", action="store_true", help="Chạy QA một đầu với R-Drop (alpha mặc định 0.5)")
    parser.add_argument(
        "--win_loss_weight",
        type=float,
        help="Trọng số hàm loss 3-class Window Verifier (lambda_win, mặc định 0.5)",
    )
    parser.add_argument(
        "--win_rank_weight",
        type=float,
        default=None,
        help="Trọng số phạt cửa sổ OutOfWindow/Impossible khi xếp hạng span (mặc định 0.5 khi train; giữ theo checkpoint khi --eval_only)",
    )
    parser.add_argument(
        "--rdrop_alpha",
        type=float,
        help="Hệ số phạt R-Drop. Giá trị dương cũng bật R-Drop cho lệnh cũ.",
    )
    parser.add_argument(
        "--no_save_nbest",
        action="store_true",
        help="Tắt lưu val_nbest.json và test_nbest.json (mặc định luôn lưu để phục vụ Ensemble)",
    )

    # Hậu xử lý & ablation
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--max_answer_length", type=int, default=80)
    parser.add_argument("--no_sliding_window", action="store_true", help="Tắt cửa sổ trượt (Ablation E2)")
    parser.add_argument("--grad_checkpointing", action="store_true", help="Tiết kiệm VRAM khi chạy bản large")
    parser.add_argument("--debug_fraction", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_only", action="store_true")
    args = parser.parse_args()

    if args.rdrop_alpha is None and args.rdrop:
        args.rdrop_alpha = 0.5
    if args.dual_head and not args.eval_only and args.rdrop_alpha is None:
        args.rdrop_alpha = 0.0
    alpha = args.rdrop_alpha or 0.0
    if not math.isfinite(alpha) or alpha < 0:
        parser.error("--rdrop_alpha phải là số hữu hạn và không âm")
    if args.baseline and alpha > 0:
        parser.error("--baseline yêu cầu --rdrop_alpha bằng 0")
    if args.rdrop and args.rdrop_alpha == 0:
        parser.error("--rdrop yêu cầu --rdrop_alpha lớn hơn 0")

    checkpoint_is_dual = bool(args.model_name and is_dual_head_checkpoint(args.model_name))
    default_output_dir = args.output_dir is None
    if default_output_dir and args.eval_only and args.model_name and Path(args.model_name).name == "best_model":
        args.output_dir = str(Path(args.model_name).parent)
    elif default_output_dir:
        suffix = "_dual_head" if args.dual_head or checkpoint_is_dual else ""
        if alpha > 0:
            suffix += "_rdrop"
        args.output_dir = f"outputs/xlmr_v2{suffix}"
    set_seed(args.seed)
    best_model_dir = os.path.join(args.output_dir, "best_model")

    # Tránh đánh giá nhầm backbone gốc chưa fine-tune khi chạy --eval_only
    if args.model_name is None:
        if args.eval_only:
            if not os.path.isdir(best_model_dir):
                raise ValueError(
                    f"Chế độ --eval_only không tìm thấy {best_model_dir}. "
                    "Hãy truyền rõ --model_name tới thư mục checkpoint cần đánh giá."
                )
            args.model_name = best_model_dir
            checkpoint_is_dual = is_dual_head_checkpoint(best_model_dir)
            print(f"[INFO] --eval_only: tự động nạp checkpoint tại {best_model_dir}")
        else:
            args.model_name = "xlm-roberta-base"

    use_sw = not args.no_sliding_window
    if checkpoint_is_dual and (args.baseline or args.rdrop):
        parser.error("--baseline và --rdrop cần checkpoint QA một đầu")
    if args.eval_only and args.dual_head and not checkpoint_is_dual:
        parser.error("--eval_only --dual_head cần checkpoint dual-head đã huấn luyện")
    is_dual = args.dual_head or checkpoint_is_dual
    if not args.eval_only and not is_dual and is_dual_head_checkpoint(best_model_dir):
        parser.error("Thư mục đầu ra đã chứa checkpoint dual-head. Hãy chọn --output_dir khác cho QA một đầu.")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = load_qa_model(
        args.model_name,
        dual_head=is_dual,
        win_loss_weight=args.win_loss_weight,
        rdrop_alpha=args.rdrop_alpha,
    )
    if isinstance(model, SpanAwareDualHeadQA):
        if default_output_dir and not args.eval_only and alpha == 0 and model.rdrop_alpha > 0:
            args.output_dir += "_rdrop"
            best_model_dir = os.path.join(args.output_dir, "best_model")
        args.win_loss_weight = model.win_loss_weight
        args.rdrop_alpha = model.rdrop_alpha
        if args.win_rank_weight is not None:
            model.win_rank_weight = float(args.win_rank_weight)
        elif not args.eval_only:
            model.win_rank_weight = 0.5
        args.win_rank_weight = float(model.win_rank_weight)
        args.dual_head = True
        is_dual = True
    else:
        args.rdrop_alpha = alpha
        if args.win_rank_weight is None:
            args.win_rank_weight = 0.5
    os.makedirs(args.output_dir, exist_ok=True)

    args.max_len, args.stride = resolve_safe_max_len_and_stride(
        model, tokenizer, args.max_len, args.stride, args.model_name
    )
    is_phobert = is_phobert_tokenizer(tokenizer)
    model_tag = "phobert" if is_phobert else "xlmr"
    arch_tag = ("_dual3c" if is_dual else "") + (f"_rdrop{args.rdrop_alpha:g}" if args.rdrop_alpha > 0 else "")
    run_name = args.run_name or f"{model_tag}{arch_tag}_lr{args.lr}_ep{args.epochs}_len{args.max_len}"
    tb_dir = os.path.join(args.log_dir, run_name)
    os.makedirs(tb_dir, exist_ok=True)
    if is_phobert:
        print(
            f"[INFO] Đã bật pipeline PhoBERT (tách từ pyvi + ánh xạ offset BPE tự cài, "
            f"max_len={args.max_len}, stride={args.stride})."
        )
    print(
        f"[INFO] Kiến trúc: {'Span-Aware Dual-Head (3-class Window)' if is_dual else 'Single-Head HF'} | "
        f"win_loss_weight={args.win_loss_weight if is_dual else 0.0} | rdrop_alpha={args.rdrop_alpha}"
    )

    # 1. Nạp dữ liệu
    train_samples = load_jsonl(args.train_file) if not args.eval_only else []
    val_samples = load_jsonl(args.val_file)
    test_samples = load_jsonl(args.test_file) if os.path.exists(args.test_file) else []
    if 0.0 < args.debug_fraction < 1.0:
        train_samples = train_samples[: max(10, int(len(train_samples) * args.debug_fraction))]
        val_samples = val_samples[: max(10, int(len(val_samples) * args.debug_fraction))]
        test_samples = test_samples[: max(10, int(len(test_samples) * args.debug_fraction))]

    # 2. Tiền xử lý sliding window
    # Lưu ý: qa/preprocess.py luôn mask offset_mapping của câu hỏi về (-1, -1) và sinh cùng số cửa sổ
    # ở cả is_training=True/False; tách rõ val_ds_eval (is_training=False) cho suy luận cuối cùng.
    val_features = convert_samples_to_features(
        val_samples, tokenizer, max_len=args.max_len, stride=args.stride,
        use_sliding_window=use_sw, is_training=(not args.eval_only),
    )
    val_ds_callback = ViQuADDataset(
        val_features, is_training=(not args.eval_only), include_dual_head_fields=is_dual
    )
    val_ds_pred = ViQuADDataset(
        val_features, is_training=False, include_dual_head_fields=is_dual
    )

    callback = SaveBestByValF1Callback(
        tokenizer, val_samples, val_features, val_ds_callback, args.output_dir, tb_dir, args
    )

    # 3. Huấn luyện (tắt eval_strategy của Trainer để tránh forward tập Val 2 lần mỗi epoch)
    global_step = 0
    if not args.eval_only:
        train_features = convert_samples_to_features(
            train_samples, tokenizer, max_len=args.max_len, stride=args.stride,
            use_sliding_window=use_sw, is_training=True,
        )
        train_ds = ViQuADDataset(
            train_features, is_training=True, include_dual_head_fields=is_dual
        )
        print(f"[INFO] Features: train={len(train_features)}, val={len(val_features)}")

        os.environ["TENSORBOARD_LOGGING_DIR"] = tb_dir
        ta_kwargs = dict(
            output_dir=args.output_dir,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            fp16=torch.cuda.is_available(),
            gradient_checkpointing=args.grad_checkpointing,
            save_strategy="no",
            logging_steps=args.logging_steps,
            report_to=["tensorboard"],
            run_name=run_name,
            dataloader_num_workers=2 if torch.cuda.is_available() else 0,
            seed=args.seed,
        )
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        ta_kwargs["eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"] = "no"
        if args.grad_checkpointing and "gradient_checkpointing_kwargs" in ta_params:
            ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if "logging_dir" in ta_params:
            ta_kwargs["logging_dir"] = tb_dir
        if "warmup_ratio" in ta_params:
            ta_kwargs["warmup_ratio"] = args.warmup_ratio
        elif args.warmup_ratio > 0:
            total_steps = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)) * args.epochs
            ta_kwargs["warmup_steps"] = max(1, round(args.warmup_ratio * total_steps))

        trainer = RDropTrainer(
            model=model,
            args=TrainingArguments(**ta_kwargs),
            train_dataset=train_ds,
            callbacks=[callback],
            rdrop_alpha=args.rdrop_alpha,
        )
        train_result = trainer.train()
        global_step = int(train_result.global_step)

        if callback.best_f1 < 0:
            _unwrap_model(model).save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_model = load_qa_model(best_model_dir, dual_head=is_dual).to(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_model = model.to(device)

    # 4. Đánh giá Validation & chốt ngưỡng null (cùng trọng số gamma nếu là Dual-Head) tối ưu
    val_s, val_e, val_w, _ = predict_logits(eval_model, val_ds_pred, batch_size=args.batch_size * 2)
    win_rank_w = getattr(eval_model, "win_rank_weight", args.win_rank_weight)
    val_preds, val_diffs, val_nbest = postprocess_qa_predictions(
        val_samples,
        val_features,
        (val_s, val_e),
        n_best_size=args.n_best_size,
        max_answer_length=args.max_answer_length,
        window_logits=val_w,
        win_rank_weight=win_rank_w,
    )
    best_gamma = None
    if val_w is not None:
        best_gamma, best_th, _, val_diffs = find_best_dual_fusion_and_threshold(
            val_samples, val_preds, val_nbest
        )
        compute_fused_null_diffs(val_nbest, best_gamma, update_inplace=True)
        if not args.eval_only and isinstance(eval_model, SpanAwareDualHeadQA):
            eval_model.best_gamma = float(best_gamma)
            eval_model.save_pretrained(best_model_dir)
    else:
        best_th, _ = find_best_null_threshold(val_samples, val_preds, val_diffs)

    val_nbest_name = "eval_val_nbest.json" if args.eval_only else "val_nbest.json"
    if not args.no_save_nbest:
        save_nbest_predictions(val_nbest, os.path.join(args.output_dir, val_nbest_name))

    val_m0 = evaluate_qa(val_samples, val_preds, val_diffs, null_threshold=0.0)
    val_mt = evaluate_qa(val_samples, val_preds, val_diffs, null_threshold=best_th)
    gamma_msg = f" (gamma={best_gamma:.2f})" if best_gamma is not None else ""
    print(f"[VAL  tau=0.0]{gamma_msg}     {val_m0}")
    print(f"[VAL  tau={best_th:+.4f}]{gamma_msg} {val_mt}")

    summary = {
        "run_name": run_name,
        "tb_log_dir": tb_dir,
        "config": vars(args),
        "best_epoch": callback.best_epoch if not args.eval_only else None,
        "best_null_threshold": best_th,
        "best_dual_gamma": best_gamma,
        "val_metrics_thresh_0": val_m0,
        "val_metrics_tuned": val_mt,
        "epoch_history": callback.history if not args.eval_only else [],
    }

    # 5. Đánh giá Test (dùng cố định best_gamma và ngưỡng null đã chốt trên Validation)
    summary_name = "eval_metrics_summary.json" if args.eval_only else "metrics_summary.json"
    pred_name = "eval_test_predictions.json" if args.eval_only else "test_predictions.json"

    if test_samples:
        test_features = convert_samples_to_features(
            test_samples, tokenizer, max_len=args.max_len, stride=args.stride,
            use_sliding_window=use_sw, is_training=False,
        )
        test_s, test_e, test_w, _ = predict_logits(
            eval_model,
            ViQuADDataset(test_features, is_training=False, include_dual_head_fields=is_dual),
            batch_size=args.batch_size * 2,
        )
        test_preds, test_diffs, test_nbest = postprocess_qa_predictions(
            test_samples,
            test_features,
            (test_s, test_e),
            n_best_size=args.n_best_size,
            max_answer_length=args.max_answer_length,
            window_logits=test_w,
            win_rank_weight=win_rank_w,
            noans_gamma=(best_gamma if best_gamma is not None else 0.35),
        )

        test_nbest_name = "eval_test_nbest.json" if args.eval_only else "test_nbest.json"
        if not args.no_save_nbest:
            save_nbest_predictions(test_nbest, os.path.join(args.output_dir, test_nbest_name))
        test_m0 = evaluate_qa(test_samples, test_preds, test_diffs, null_threshold=0.0)
        test_m = evaluate_qa(test_samples, test_preds, test_diffs, null_threshold=best_th)
        print(f"[TEST tau=0.0]     {test_m0}")
        print(f"[TEST tau={best_th:+.4f}] {test_m}")
        summary["test_metrics_thresh_0"] = test_m0
        summary["test_metrics"] = test_m

        writer = SummaryWriter(log_dir=tb_dir)
        for key in ("EM", "F1", "HasAns_F1", "NoAns_EM"):
            if key in test_m:
                writer.add_scalar(f"test/{key}", test_m[key], global_step)
        writer.close()

        final_test_preds = apply_null_threshold(test_preds, test_diffs, best_th)
        save_detailed_predictions(
            test_samples, test_preds, final_test_preds, test_diffs,
            os.path.join(args.output_dir, pred_name),
        )

    out_summary = os.path.join(args.output_dir, summary_name)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Đã lưu kết quả tại: {out_summary}")


if __name__ == "__main__":
    main()
