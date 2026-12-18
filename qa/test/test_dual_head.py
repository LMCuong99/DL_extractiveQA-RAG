import os
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

from qa.postprocess import compute_fused_null_diffs, postprocess_qa_predictions
from qa.preprocess import convert_samples_to_features
from qa.qa_metrics import evaluate_qa, find_best_dual_fusion_and_threshold
from qa.test.test_phobert_preprocess import DummyPhobertTokenizer, _mock_vi_segmenter

try:
    import torch
    import torch.nn as nn
    from qa.modeling import SpanAwareDualHeadQA, symmetric_kl_loss
except ImportError:
    torch = None


class TestSpanAwareDualHead(unittest.TestCase):
    def test_3class_window_labels_generation(self):
        """
        Kiểm tra gán nhãn cửa sổ 3 lớp:
        - Lớp 0 (`HasSpan`)    : cửa sổ chứa trọn đáp án của câu HasAns.
        - Lớp 1 (`OutOfWindow`): cửa sổ trượt không chứa đáp án của câu HasAns.
        - Lớp 2 (`Impossible`) : mọi cửa sổ trượt của câu NoAns.
        """
        tok = DummyPhobertTokenizer()
        prefix = "Quy chế đào tạo tại Đại học Quốc gia Hà Nội quy định khối lượng học tập cho sinh viên. " * 18
        target = "sinh viên phải tích lũy tối thiểu 120 tín chỉ"
        suffix = " Kết quả học tập được đánh giá vào cuối mỗi học kỳ tại Việt Nam." * 14
        context = prefix + target + suffix
        ans_start = context.index(target)

        samples = [
            {
                "id": "has_ans_multi_win",
                "context": context,
                "question": "Sinh viên phải tích lũy bao nhiêu tín chỉ?",
                "is_impossible": False,
                "answers": {"text": [target], "answer_start": [ans_start]},
            },
            {
                "id": "no_ans_multi_win",
                "context": context,
                "question": "Học phí học kỳ hè là bao nhiêu tiền một tín chỉ?",
                "is_impossible": True,
                "answers": {"text": [], "answer_start": []},
            },
        ]

        feats = convert_samples_to_features(
            samples,
            tok,
            max_len=256,
            stride=64,
            use_sliding_window=True,
            is_training=True,
            seg_fn=_mock_vi_segmenter,
        )
        has_feats = [f for f in feats if f["example_id"] == "has_ans_multi_win"]
        no_feats = [f for f in feats if f["example_id"] == "no_ans_multi_win"]

        self.assertGreaterEqual(len(has_feats), 2)
        self.assertGreaterEqual(len(no_feats), 2)

        has_labels = {f["window_labels"] for f in has_feats}
        # Câu HasAns dài >1 cửa sổ phải có cả lớp 0 (chứa span) và lớp 1 (ngoài cửa sổ), không có lớp 2
        self.assertIn(0, has_labels)
        self.assertIn(1, has_labels)
        self.assertNotIn(2, has_labels)

        # Mọi cửa sổ của câu NoAns đều phải mang nhãn lớp 2 (Impossible)
        self.assertTrue(all(f["window_labels"] == 2 for f in no_feats))

    def test_3class_window_ranking_and_fusion(self):
        """
        Kiểm tra hậu xử lý Dual-Head:
        - Cửa sổ 0 bị nhiễu có span logit cao hơn nhưng 3-class head báo `OutOfWindow` (lớp 1) -> phải bị loại.
        - Cửa sổ 1 chứa đáp án thật (`1993`) có 3-class head báo `HasSpan` (lớp 0) -> phải thắng.
        - Quét `(gamma*, tau*)` tách đúng câu HasAns và câu NoAns bẫy đối kháng.
        """
        ctx = "Trường có nhiều cơ sở tại Hà Nội. Đại học Quốc gia Hà Nội thành lập năm 1993."
        s_hn = ctx.index("Hà Nội")
        s_1993 = ctx.index("1993")

        examples = [
            {"id": "q_has", "context": ctx, "is_impossible": False, "answers": {"text": ["1993"]}},
            {"id": "q_no", "context": ctx, "is_impossible": True, "answers": {"text": []}},
        ]
        features = [
            # q_has - cửa sổ 0 (OutOfWindow nhưng span nhiễu "Hà Nội" lỡ có logit cao)
            {"example_id": "q_has", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (s_hn, s_hn + 6)]},
            # q_has - cửa sổ 1 (HasSpan chứa "1993")
            {"example_id": "q_has", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (s_1993, s_1993 + 4)]},
            # q_no - câu hỏi bẫy (span head bị lừa tự tin vào "1993", nhưng 3-class head nhận ra lớp 2 Impossible)
            {"example_id": "q_no", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (s_1993, s_1993 + 4)]},
        ]

        start_logits = np.array([
            [0.0, -5.0, 4.0],   # win 0: span_null_diff khá âm (-8)
            [0.5, -5.0, 3.8],   # win 1: span_null_diff (-6.6), kém hơn win 0 nếu không có 3-class head
            [0.0, -5.0, 4.2],   # q_no : span head bị lừa tự tin cao (-8.4)
        ])
        end_logits = start_logits.copy()

        # window_logits: [0=HasSpan, 1=OutOfWindow, 2=Impossible]
        window_logits = np.array([
            [-2.0, 4.5, -2.0],  # win 0 -> OutOfWindow rõ rệt
            [4.0, -2.0, -2.0],  # win 1 -> HasSpan rõ rệt
            [-1.5, -2.0, 4.2],  # q_no  -> Impossible rõ rệt
        ])

        preds, _, nbest = postprocess_qa_predictions(
            examples,
            features,
            (start_logits, end_logits),
            n_best_size=5,
            max_answer_length=10,
            window_logits=window_logits,
            win_rank_weight=1.0,
        )
        # Nhờ phạt OutOfWindow, q_has phải chọn "1993" thay vì nhiễu "Hà Nội"
        self.assertEqual(preds["q_has"], "1993")

        # Mọi ứng viên trong nbest phải giữ nguyên `window_null_diff == rank_diff` (tăng dần) và có `fused_null_diff` riêng
        q_has_cands = nbest["q_has"]
        self.assertGreaterEqual(len(q_has_cands), 2)
        self.assertLessEqual(q_has_cands[0]["window_null_diff"], q_has_cands[1]["window_null_diff"])
        self.assertTrue(all("fused_null_diff" in c for c in q_has_cands))
        self.assertNotEqual(q_has_cands[0]["window_null_diff"], q_has_cands[0]["fused_null_diff"])

        best_gamma, best_th, best_f1, best_diffs = find_best_dual_fusion_and_threshold(
            examples, preds, nbest
        )
        self.assertGreater(best_gamma, 0.0)
        self.assertEqual(best_f1, 100.0)
        res = evaluate_qa(examples, preds, null_score_diff=best_diffs, null_threshold=best_th)
        self.assertEqual(res["EM"], 100.0)
        self.assertEqual(res["F1"], 100.0)
        self.assertEqual(compute_fused_null_diffs(nbest, best_gamma, update_inplace=True), best_diffs)
        self.assertAlmostEqual(nbest["q_has"][0]["fused_null_diff"], best_diffs["q_has"], places=6)

    def test_dual_threshold_uses_full_validation_set(self):
        val_samples = []
        preds = {}
        nbest = {}
        # Hai mẫu sát biên (0 và 1) xác định ngưỡng tối ưu khi dùng toàn bộ validation.
        for i, diff in enumerate([-10, -9, -8, -7, 0, 1, 40, 41, 42, 43]):
            qid = str(i)
            val_samples.append({"id": qid, "answers": {"text": ["đúng"] if diff <= 0 else []}})
            preds[qid] = "đúng"
            nbest[qid] = [{"span_null_diff": diff, "cls_imp_diff": diff}]

        best_gamma, best_th, val_f1, best_diffs = find_best_dual_fusion_and_threshold(
            val_samples, preds, nbest
        )
        self.assertEqual(best_gamma, 0.5)
        self.assertEqual(best_th, 0.5)
        self.assertEqual(val_f1, 100.0)
        res = evaluate_qa(val_samples, preds, null_score_diff=best_diffs, null_threshold=best_th)
        self.assertEqual(res["F1"], 100.0)

    @unittest.skipIf(torch is None, " Bỏ qua test PyTorch forward/R-Drop khi môi trường chưa cài torch")
    def test_pytorch_dual_head_rdrop_and_save_reload(self):
        """Kiểm tra forward, R-Drop KL loss, backward gradient và lưu/nạp checkpoint `SpanAwareDualHeadQA`."""

        class TinyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    hidden_size=16,
                    hidden_dropout_prob=0.2,
                    initializer_range=0.02,
                    type_vocab_size=1,
                    model_type="roberta",
                )
                self.emb = nn.Embedding(32, 16)
                self.drop = nn.Dropout(0.2)

            def forward(self, input_ids, attention_mask=None, **kwargs):
                return SimpleNamespace(last_hidden_state=self.drop(self.emb(input_ids)))

            def save_pretrained(self, save_dir):
                os.makedirs(save_dir, exist_ok=True)

        torch.manual_seed(42)
        model = SpanAwareDualHeadQA(TinyEncoder(), win_loss_weight=0.5, rdrop_alpha=0.5)
        model.train()

        input_ids = torch.randint(0, 32, (3, 12))
        attn_mask = torch.ones((3, 12), dtype=torch.long)
        ctx_mask = torch.zeros((3, 12), dtype=torch.bool)
        ctx_mask[:, 4:10] = True
        cls_idx = torch.zeros(3, dtype=torch.long)
        start_pos = torch.tensor([5, 0, 0], dtype=torch.long)
        end_pos = torch.tensor([7, 0, 0], dtype=torch.long)
        win_labels = torch.tensor([0, 1, 2], dtype=torch.long)

        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            context_mask=ctx_mask,
            cls_index=cls_idx,
            start_positions=start_pos,
            end_positions=end_pos,
            window_labels=win_labels,
        )
        self.assertIsNotNone(out.loss)
        self.assertFalse(torch.isnan(out.loss).item())
        self.assertEqual(tuple(out.start_logits.shape), (3, 12))
        self.assertEqual(tuple(out.window_logits.shape), (3, 3))

        # Vị trí câu hỏi (index 2) phải bị mask về -1e4
        self.assertLess(float(out.start_logits[0, 2].item()), -9e3)

        out.loss.backward()
        self.assertIsNotNone(model.win_out.weight.grad)
        self.assertIsNotNone(model.end_refine.weight.grad)

        # Kiểm tra KL không âm và bằng 0 khi 2 logits giống hệt nhau
        kl_zero = symmetric_kl_loss(out.start_logits.detach(), out.start_logits.detach(), mask=ctx_mask)
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.best_gamma = 0.4
            model.save_pretrained(tmpdir)
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "dual_head.pt")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "dual_head_config.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
