import collections
import string
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple


def normalize_answer(text: str) -> str:
    """Chuẩn hóa tiếng Việt: Unicode NFC -> chữ thường -> bỏ dấu câu -> gộp khoảng trắng."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    cleaned = [
        " " if (ch in string.punctuation or unicodedata.category(ch).startswith("P")) else ch
        for ch in text
    ]
    return " ".join("".join(cleaned).split())


def get_tokens(text: str) -> List[str]:
    return normalize_answer(text).split() if text else []


def compute_exact(a_gold: str, a_pred: str) -> float:
    return float(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)

    num_same = sum((collections.Counter(gold_toks) & collections.Counter(pred_toks)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    if not ground_truths:
        return metric_fn("", prediction)
    return max(metric_fn(gt, prediction) for gt in ground_truths)


def extract_gold_answers(sample: Dict) -> List[str]:
    if sample.get("is_impossible", False):
        return []
    raw_ans = sample.get("answers", {})
    if isinstance(raw_ans, dict):
        return [t for t in raw_ans.get("text", []) if normalize_answer(t)]
    if isinstance(raw_ans, list):
        return [a["text"] for a in raw_ans if normalize_answer(a.get("text", ""))]
    return []


def evaluate_qa(
    samples: List[Dict],
    predictions: Dict[str, str],
    null_score_diff: Optional[Dict[str, float]] = None,
    null_threshold: float = 0.0,
) -> Dict[str, float]:
    """Tính EM và F1 cho toàn tập (All), HasAns và NoAns."""
    exact_scores, f1_scores = {}, {}
    has_ans_qids, no_ans_qids = [], []

    for sample in samples:
        qid = str(sample["id"])
        golds = extract_gold_answers(sample)
        (no_ans_qids if not golds else has_ans_qids).append(qid)

        pred = predictions.get(qid, "")
        if null_score_diff is not None and null_score_diff.get(qid, -1e9) > null_threshold:
            pred = ""

        exact_scores[qid] = metric_max_over_ground_truths(compute_exact, pred, golds)
        f1_scores[qid] = metric_max_over_ground_truths(compute_f1, pred, golds)

    total = len(exact_scores)
    if total == 0:
        return {"EM": 0.0, "F1": 0.0, "total": 0}

    results = {
        "EM": round(100.0 * sum(exact_scores.values()) / total, 2),
        "F1": round(100.0 * sum(f1_scores.values()) / total, 2),
        "total": total,
    }
    if has_ans_qids:
        n = len(has_ans_qids)
        results["HasAns_EM"] = round(100.0 * sum(exact_scores[q] for q in has_ans_qids) / n, 2)
        results["HasAns_F1"] = round(100.0 * sum(f1_scores[q] for q in has_ans_qids) / n, 2)
        results["HasAns_total"] = n
    if no_ans_qids:
        n = len(no_ans_qids)
        results["NoAns_EM"] = round(100.0 * sum(exact_scores[q] for q in no_ans_qids) / n, 2)
        results["NoAns_F1"] = round(100.0 * sum(f1_scores[q] for q in no_ans_qids) / n, 2)
        results["NoAns_total"] = n

    return results


def _scan_best_threshold_from_rows(
    rows: Sequence[Tuple[float, float, float]],
) -> Tuple[float, float]:
    """
    Quét chính xác ngưỡng null tối ưu trên danh sách `(diff, s_span, s_null)` trong O(N log N):
    - Đặt ứng viên ngưỡng tại TRUNG ĐIỂM `0.5 * (d + next_d)` giữa hai giá trị liên tiếp để tạo lề an toàn.
    - Không làm tròn sớm `best_f1` trong quá trình so sánh.
    - Nếu có đoạn phẳng (plateau) nhiều ngưỡng cùng đạt đỉnh `max_f1` (sai khác <= 1e-12),
      chọn phần tử ở GIỮA đoạn đỉnh (phá hòa theo giá trị gần 0.0 nhất) thay vì bám biên trái gây lệch sang NoAns.
    """
    if not rows:
        return 0.0, 0.0

    sorted_rows = sorted(rows, key=lambda x: x[0])
    total = len(sorted_rows)

    # Khởi đầu: ngưỡng < min(diff) nên mọi câu đều có diff > thresh -> dự đoán "" (NoAns)
    cur_sum = sum(r[2] for r in sorted_rows)
    candidates: List[Tuple[float, float]] = [
        (sorted_rows[0][0] - 1.0, 100.0 * cur_sum / total)
    ]

    # Quét tăng dần: khi ngưỡng đi qua d, các câu có diff == d chuyển từ NoAns sang span
    i = 0
    while i < total:
        d = sorted_rows[i][0]
        while i < total and sorted_rows[i][0] == d:
            cur_sum += sorted_rows[i][1] - sorted_rows[i][2]
            i += 1
        cand_th = 0.5 * (d + sorted_rows[i][0]) if i < total else (d + 1.0)
        candidates.append((cand_th, 100.0 * cur_sum / total))

    max_f1 = max(f1 for _, f1 in candidates)
    peak_ths = [th for th, f1 in candidates if f1 >= max_f1 - 1e-12]
    m = len(peak_ths)
    if m % 2 == 1:
        best_thresh = peak_ths[m // 2]
    else:
        # Chẵn phần tử trên đỉnh: lấy điểm giữa gần 0.0 hơn (luôn nằm đúng trên đỉnh, không rơi xuống thung lũng)
        left_mid, right_mid = peak_ths[(m - 1) // 2], peak_ths[m // 2]
        best_thresh = left_mid if abs(left_mid) <= abs(right_mid) else right_mid

    return float(best_thresh), float(max_f1)


def find_best_null_threshold(
    val_samples: List[Dict],
    predictions: Dict[str, str],
    null_score_diff: Dict[str, float],
) -> Tuple[float, float]:
    """Quét chính xác toàn bộ ngưỡng null trên tập Validation trong O(N log N) để tối ưu F1 (không làm tròn sớm)."""
    if not val_samples or not null_score_diff:
        return 0.0, 0.0

    rows: List[Tuple[float, float, float]] = []
    for sample in val_samples:
        qid = str(sample["id"])
        golds = extract_gold_answers(sample)
        s_span = metric_max_over_ground_truths(compute_f1, predictions.get(qid, ""), golds)
        s_null = 1.0 if not golds else 0.0
        # Đồng bộ fallback -1e9 với evaluate_qa (mặc định giữ span nếu thiếu qid)
        rows.append((float(null_score_diff.get(qid, -1e9)), s_span, s_null))

    return _scan_best_threshold_from_rows(rows)


def find_best_dual_fusion_and_threshold(
    val_samples: List[Dict],
    predictions: Dict[str, str],
    nbest_predictions: Dict[str, List[Dict]],
    gammas: Optional[List[float]] = None,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Chọn gamma và ngưỡng từ chối đạt F1 cao nhất trên toàn bộ tập validation."""
    from qa.postprocess import compute_fused_null_diffs

    if not val_samples:
        return 0.0, 0.0, 0.0, {}

    if gammas is None:
        gammas = [round(0.1 * k, 2) for k in range(11)]

    # Tiền tính điểm F1 span và F1 null cho từng mẫu 1 lần duy nhất (vì top-1 span độc lập với gamma)
    scores = []
    for sample in val_samples:
        qid = str(sample["id"])
        golds = extract_gold_answers(sample)
        span_f1 = metric_max_over_ground_truths(compute_f1, predictions.get(qid, ""), golds)
        scores.append((qid, span_f1, float(not golds)))

    best_gamma = 0.0
    best_thresh = 0.0
    best_f1 = -1.0
    best_diffs: Dict[str, float] = {}

    for g in gammas:
        diffs_g = compute_fused_null_diffs(nbest_predictions, g)
        rows = [(diffs_g.get(qid, -1e9), span_f1, null_f1) for qid, span_f1, null_f1 in scores]
        th_g, f1_g = _scan_best_threshold_from_rows(rows)

        # So sánh số thực không làm tròn; nếu hòa trong ngưỡng 1e-12 thì ưu tiên gamma gần 0.5 hơn
        is_better = (f1_g > best_f1 + 1e-12) or (
            abs(f1_g - best_f1) <= 1e-12 and abs(float(g) - 0.5) < abs(best_gamma - 0.5)
        )
        if is_better:
            best_f1 = float(f1_g)
            best_thresh = float(th_g)
            best_gamma = float(g)
            best_diffs = diffs_g

    return best_gamma, best_thresh, best_f1, best_diffs
