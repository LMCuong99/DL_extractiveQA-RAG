import collections
from typing import Dict, List, Optional, Tuple
import numpy as np


def _masked_log_softmax(logits: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Chuẩn hóa log-softmax chỉ trên các vị trí hợp lệ (CLS + context)."""
    masked = np.where(valid_mask, logits.astype(np.float64), -1e9)
    shifted = masked - np.max(masked)
    log_z = np.log(np.sum(np.where(valid_mask, np.exp(shifted), 0.0)) + 1e-12)
    return shifted - log_z


def _log_softmax_1d(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    shifted = v - np.max(v)
    return shifted - np.log(np.sum(np.exp(shifted)) + 1e-12)


def postprocess_qa_predictions(
    examples: List[Dict],
    features: List[Dict],
    raw_predictions: Tuple[np.ndarray, ...],
    n_best_size: int = 20,
    max_answer_length: int = 80,
    window_logits: Optional[np.ndarray] = None,
    win_rank_weight: float = 0.5,
    noans_gamma: float = 0.35,
) -> Tuple[Dict[str, str], Dict[str, float], Dict[str, List[Dict]]]:
    """
    Hậu xử lý start_logits, end_logits (và tùy chọn 3-class `window_logits` của Dual-Head):
    - Chuẩn hóa log-softmax trên (CLS + context) để so sánh công bằng giữa các cửa sổ trượt.
    - Nếu có `window_logits` (3 lớp: 0=HasSpan, 1=OutOfWindow, 2=Impossible):
      * Xếp hạng ứng viên giữa các cửa sổ bằng `span_null_diff + win_rank_weight * log((p1 + p2) / p0)`
        để ngăn cửa sổ `OutOfWindow` cướp dự đoán của cửa sổ chứa đáp án.
      * Kết hợp điểm từ chối cấp câu hỏi `null_score_diff = (1 - gamma) * span_null_diff + gamma * cls_imp_diff`,
        với `cls_imp_diff = log(mean_w p2_w) - log(p0_best_win)`.
    """
    if n_best_size < 1 or max_answer_length < 1:
        raise ValueError("n_best_size và max_answer_length phải lớn hơn 0")
    if len(raw_predictions) == 3 and window_logits is None:
        all_start_logits, all_end_logits, all_window_logits = raw_predictions
    else:
        all_start_logits, all_end_logits = raw_predictions[0], raw_predictions[1]
        all_window_logits = window_logits

    assert len(features) == len(all_start_logits) == len(all_end_logits), (
        "Số lượng features và logits không khớp nhau!"
    )
    if all_window_logits is not None:
        assert len(features) == len(all_window_logits), (
            "Số lượng features và window_logits không khớp nhau!"
        )

    features_per_example = collections.defaultdict(list)
    for feat_idx, feat in enumerate(features):
        features_per_example[str(feat["example_id"])].append(feat_idx)

    best_non_null_predictions: Dict[str, str] = {}
    null_score_diffs: Dict[str, float] = {}
    nbest_predictions: Dict[str, List[Dict]] = {}

    for example in examples:
        qid = str(example["id"])
        context = example["context"]
        valid_answers = []
        p_imp_list: List[float] = []

        for feat_idx in features_per_example.get(qid, []):
            start_logits = np.asarray(all_start_logits[feat_idx], dtype=np.float64)
            end_logits = np.asarray(all_end_logits[feat_idx], dtype=np.float64)
            offsets = features[feat_idx]["offset_mapping"]
            cls_index = int(features[feat_idx]["cls_index"])

            ctx_mask = np.array([o[0] >= 0 for o in offsets], dtype=bool)
            valid_mask = ctx_mask.copy()
            valid_mask[cls_index] = True

            s_scores = _masked_log_softmax(start_logits, valid_mask)
            e_scores = _masked_log_softmax(end_logits, valid_mask)
            feature_null_score = float(s_scores[cls_index] + e_scores[cls_index])

            lp_has = 0.0
            win_non_span_diff = 0.0
            if all_window_logits is not None:
                w_lp = _log_softmax_1d(all_window_logits[feat_idx])
                lp_has, lp_oow, lp_imp = float(w_lp[0]), float(w_lp[1]), float(w_lp[2])
                lp_non_span = float(np.logaddexp(lp_oow, lp_imp))
                win_non_span_diff = lp_non_span - lp_has
                p_imp_list.append(float(np.exp(lp_imp)))

            # Chấm mọi span hợp lệ trong dải độ dài cho phép trước khi lấy n-best.
            ctx_indices = np.flatnonzero(ctx_mask)
            if ctx_indices.size == 0:
                continue
            width = min(max_answer_length, len(offsets))
            ends = ctx_indices[:, None] + np.arange(width)
            start_rows, lengths_minus_one = np.nonzero(
                (ends < len(offsets)) & ctx_mask[ends.clip(max=len(offsets) - 1)]
            )
            starts = ctx_indices[start_rows]
            ends = starts + lengths_minus_one
            scores = s_scores[starts] + e_scores[ends]
            seen_in_window = set()
            for idx in np.argsort(-scores, kind="stable"):
                start_char, end_char = offsets[starts[idx]][0], offsets[ends[idx]][1]
                text = context[start_char:end_char].strip()
                if not text or text in seen_in_window:
                    continue
                span_null_diff = float(feature_null_score - scores[idx])
                valid_answers.append({
                    "score": float(scores[idx]),
                    "span_null_diff": span_null_diff,
                    "lp_has": lp_has,
                    "window_null_diff": span_null_diff + win_rank_weight * win_non_span_diff,
                    "text": text,
                    "start_char": start_char,
                    "end_char": end_char,
                })
                seen_in_window.add(text)
                if len(seen_in_window) == n_best_size:
                    break

        # Sắp xếp ứng viên theo window_null_diff tăng dần (tự tin nhất lên đầu) và lọc trùng
        valid_answers.sort(key=lambda x: x["window_null_diff"])
        unique_answers, seen = [], set()
        for ans in valid_answers:
            if ans["text"] not in seen:
                seen.add(ans["text"])
                unique_answers.append(ans)
            if len(unique_answers) >= n_best_size:
                break

        if unique_answers:
            best_non_null_predictions[qid] = unique_answers[0]["text"]
            if all_window_logits is not None:
                mean_p_imp = float(np.mean(p_imp_list)) if p_imp_list else 0.5
                lp_imp_passage = float(np.log(np.clip(mean_p_imp, 1e-12, 1.0)))
                for ans in unique_answers:
                    ans["cls_imp_diff"] = float(lp_imp_passage - ans["lp_has"])
                    ans["fused_null_diff"] = float(
                        (1.0 - noans_gamma) * ans["span_null_diff"] + noans_gamma * ans["cls_imp_diff"]
                    )
                null_score_diffs[qid] = unique_answers[0]["fused_null_diff"]
            else:
                null_score_diffs[qid] = unique_answers[0]["window_null_diff"]
        else:
            best_non_null_predictions[qid] = ""
            null_score_diffs[qid] = 1e6

        nbest_predictions[qid] = unique_answers

    return best_non_null_predictions, null_score_diffs, nbest_predictions


def compute_fused_null_diffs(
    nbest_predictions: Dict[str, List[Dict]],
    gamma: float,
    update_inplace: bool = False,
) -> Dict[str, float]:
    """
    Tính lại `null_score_diff` theo hệ số kết hợp `gamma` giữa Span Head và 3-Class Window Head.
    Nếu `update_inplace=True`, cập nhật đồng nhất trường `fused_null_diff` cho mọi ứng viên trong `nbest_predictions`
    (giữ nguyên `window_null_diff` là `rank_diff` để phục vụ Ensemble n-best về sau).
    """
    fused: Dict[str, float] = {}
    for qid, cands in nbest_predictions.items():
        if not cands:
            fused[qid] = 1e6
        else:
            if update_inplace:
                for c in cands:
                    if "span_null_diff" in c and "cls_imp_diff" in c:
                        c["fused_null_diff"] = float(
                            (1.0 - gamma) * float(c["span_null_diff"]) + gamma * float(c["cls_imp_diff"])
                        )
            top = cands[0]
            s_diff = float(top.get("span_null_diff", top.get("window_null_diff", 0.0)))
            c_diff = float(top.get("cls_imp_diff", s_diff))
            fused[qid] = float((1.0 - gamma) * s_diff + gamma * c_diff)
    return fused


def apply_null_threshold(
    predictions: Dict[str, str],
    null_score_diffs: Dict[str, float],
    null_threshold: float,
) -> Dict[str, str]:
    """Ép dự đoán về chuỗi rỗng '' nếu null_score_diff vượt ngưỡng đã chọn trên validation."""
    return {
        qid: ("" if null_score_diffs.get(qid, -1e9) > null_threshold else pred)
        for qid, pred in predictions.items()
    }
