import unittest
import unicodedata
import numpy as np
from qa.postprocess import postprocess_qa_predictions
from qa.qa_metrics import (
    normalize_answer,
    compute_exact,
    compute_f1,
    evaluate_qa,
    find_best_null_threshold,
)


class TestQAMetrics(unittest.TestCase):
    def test_unicode_nfc_normalization(self):
        s_nfc = unicodedata.normalize("NFC", "Đại học Quốc gia Hà Nội")
        s_nfd = unicodedata.normalize("NFD", "Đại học Quốc gia Hà Nội")
        self.assertNotEqual(s_nfc, s_nfd)
        self.assertEqual(normalize_answer(s_nfc), normalize_answer(s_nfd))
        self.assertEqual(compute_exact(s_nfc, s_nfd), 1.0)

    def test_punctuation_and_case(self):
        gold = "“Quyết định số 3626/QĐ-ĐHQGHN”."
        pred = "quyết định số 3626 qđ đhqghn"
        self.assertEqual(compute_exact(gold, pred), 1.0)
        self.assertEqual(compute_f1(gold, pred), 1.0)

    def test_hand_calculated_f1(self):
        gold = "Đại học Quốc gia Hà Nội"
        pred = "trường Đại học Quốc gia"
        self.assertEqual(compute_exact(gold, pred), 0.0)
        self.assertAlmostEqual(compute_f1(gold, pred), 8.0 / 11.0, places=5)

    def test_no_answer_handling(self):
        self.assertEqual(compute_exact("", ""), 1.0)
        self.assertEqual(compute_f1("", ""), 1.0)
        self.assertEqual(compute_exact("", "20 tín chỉ"), 0.0)
        self.assertEqual(compute_f1("", "20 tín chỉ"), 0.0)

    def test_evaluate_qa_and_threshold(self):
        samples = [
            {"id": "q1", "is_impossible": False, "answers": {"text": ["Hà Nội"]}},
            {"id": "q2", "is_impossible": True, "answers": {"text": []}},
        ]
        preds = {"q1": "hà nội.", "q2": "đáp án bừa"}
        diffs = {"q1": -1.5, "q2": 1.2}

        best_th, best_f1 = find_best_null_threshold(samples, preds, diffs)
        self.assertEqual(best_f1, 100.0)
        # Ngưỡng phải đặt tại trung điểm 0.5 * (-1.5 + 1.2) = -0.15 thay vì đè lên mẫu biên trái -1.5
        self.assertAlmostEqual(best_th, -0.15, places=6)
        res = evaluate_qa(samples, preds, null_score_diff=diffs, null_threshold=best_th)
        self.assertEqual(res["EM"], 100.0)
        self.assertEqual(res["F1"], 100.0)

    def test_plateau_center_and_unrounded_f1_and_missing_qid(self):
        # Đoạn phẳng 3 điểm ngưỡng (-2.5, -0.5, +1.5) do 2 câu HasAns ở giữa dự đoán sai (s_span = s_null = 0)
        samples = [
            {"id": "q1", "is_impossible": False, "answers": {"text": ["Hà Nội"]}},
            {"id": "q2", "is_impossible": False, "answers": {"text": ["1993"]}},
            {"id": "q3", "is_impossible": False, "answers": {"text": ["ĐHQGHN"]}},
            {"id": "q4", "is_impossible": True, "answers": {"text": []}},
        ]
        preds = {"q1": "Hà Nội", "q2": "sai hoàn toàn", "q3": "lạc đề", "q4": "trả lời bừa"}
        diffs = {"q1": -3.0, "q2": -2.0, "q3": 1.0, "q4": 2.0}

        best_th, best_f1 = find_best_null_threshold(samples, preds, diffs)
        # Phải chọn điểm giữa đoạn đỉnh (-0.5) thay vì biên trái (-2.5)
        self.assertAlmostEqual(best_th, -0.5, places=6)
        self.assertEqual(best_f1, 50.0)

        # Kiểm tra không làm tròn sớm F1 (1/3 = 33.333333... != 33.33)
        samples_3 = samples[:3]
        _, f1_unrounded = find_best_null_threshold(samples_3, preds, diffs)
        self.assertNotEqual(f1_unrounded, 33.33)
        self.assertAlmostEqual(f1_unrounded, 100.0 / 3.0, places=8)

        # Kiểm tra đồng bộ fallback -1e9 khi thiếu qid trong null_score_diff
        partial_diffs = {"q4": 2.0}  # thiếu q1 -> mặc định -1e9 (giữ span "Hà Nội")
        th_miss, f1_miss = find_best_null_threshold([samples[0], samples[3]], preds, partial_diffs)
        ev_miss = evaluate_qa([samples[0], samples[3]], preds, partial_diffs, null_threshold=th_miss)
        self.assertEqual(f1_miss, 100.0)
        self.assertEqual(ev_miss["F1"], 100.0)

    def test_valid_span_outside_independent_top_endpoints(self):
        # Top-20 end đều đứng trước top-20 start. Span tốt nhất nằm ở token cuối.
        context = "a" * 39 + "b"
        features = [{"example_id": "q", "cls_index": 0,
                     "offset_mapping": [(-1, -1)] + [(i, i + 1) for i in range(40)]}]
        start = np.array([[0] + [-2] * 20 + [10] * 19 + [12]])
        end = np.array([[0] + [11] * 20 + [3] * 20])
        preds, diffs, nbest = postprocess_qa_predictions(
            [{"id": "q", "context": context}], features, (start, end), max_answer_length=1
        )
        self.assertEqual(preds["q"], "b")
        self.assertAlmostEqual(diffs["q"], -15.0)
        self.assertEqual([row["text"] for row in nbest["q"]], ["b", "a"])

    def test_postprocess_multi_window(self):
        context = "Đại học Quốc gia Hà Nội thành lập năm 1993."
        s_1993 = context.index("1993")
        examples = [{"id": "q1", "context": context}]
        features = [
            {"example_id": "q1", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (0, 7), (8, 16)]},
            {"example_id": "q1", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (s_1993, s_1993 + 4), (s_1993 + 4, s_1993 + 5)]},
        ]
        # Cửa sổ 0 có CLS > span (dù raw logit lớn hơn), cửa sổ 1 có span "1993" > CLS
        logits = np.array([[12.0, 20.0, 8.0, 7.0], [-2.0, 15.0, 4.0, -3.0]])
        preds, diffs, _ = postprocess_qa_predictions(examples, features, (logits, logits), n_best_size=5, max_answer_length=10)
        self.assertEqual(preds["q1"], "1993")
        self.assertLess(diffs["q1"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
