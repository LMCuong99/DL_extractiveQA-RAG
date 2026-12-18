import json
import os
import re
import unittest
import numpy as np

from qa.postprocess import postprocess_qa_predictions
from qa.preprocess import (
    align_segmented_words,
    convert_samples_to_features,
    is_phobert_tokenizer,
    tokenize_phobert_with_offsets,
)


def _mock_vi_segmenter(text: str) -> str:
    """
    Giả lập hành vi tách từ của `pyvi.ViTokenizer.tokenize`:
    - Tách dấu câu ra bằng khoảng trắng.
    - Nối các cụm từ ghép tiếng Việt tiêu biểu bằng dấu gạch dưới `_`.
    """
    t = re.sub(r"([(),.;:?!“”\"'/-])", r" \1 ", text)
    t = " ".join(t.split())
    compounds = [
        ("Đại học Quốc gia", "Đại_học_Quốc_gia"),
        ("Hà Nội", "Hà_Nội"),
        ("Thủ tướng", "Thủ_tướng"),
        ("Chính phủ", "Chính_phủ"),
        ("Việt Nam", "Việt_Nam"),
        ("Phạm Văn Đồng", "Phạm_Văn_Đồng"),
        ("Lâm Bá Kiệt", "Lâm_Bá_Kiệt"),
        ("Phó chủ nhiệm", "Phó_chủ_nhiệm"),
        ("tín chỉ", "tín_chỉ"),
        ("sinh viên", "sinh_viên"),
        ("tốt nghiệp", "tốt_nghiệp"),
        ("ngoại ngữ", "ngoại_ngữ"),
        ("Do Thái", "Do_Thái"),
        ("La Mã", "La_Mã"),
    ]
    for src, dst in compounds:
        t = t.replace(src, dst)
    return t


class DummyPhobertTokenizer:
    """
    Mô phỏng chính xác `PhobertTokenizer` (slow tokenizer, `is_fast = False`, fairseq BPE `@@`,
    cặp câu `<s> Q </s> </s> C </s>`, giới hạn 256 token, không có `return_offsets_mapping`).
    """

    is_fast = False
    cls_token_id = 0
    pad_token_id = 1
    sep_token_id = 2
    unk_token_id = 3
    unk_token = "<unk>"
    name_or_path = "vinai/phobert-base-v2"

    def __init__(self):
        self._vocab = {
            "<s>": 0,
            "<pad>": 1,
            "</s>": 2,
            "<unk>": 3,
            "Việt_Nam": 4,
            "sinh_viên": 5,
            "Hà_Nội": 6,
            "Lâm_Bá_Kiệt": 7,
            "Phạm_Văn_Đồng": 8,
        }
        self._next_id = 100

    def get_vocab(self):
        return self._vocab

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [self.cls_token_id] + list(token_ids_0) + [self.sep_token_id]
        return (
            [self.cls_token_id]
            + list(token_ids_0)
            + [self.sep_token_id, self.sep_token_id]
            + list(token_ids_1)
            + [self.sep_token_id]
        )

    def tokenize(self, text: str):
        out = []
        for word in text.split():
            if "🐉" in word:
                out.append(self.unk_token)
            elif word in self._vocab or len(word) <= 4:
                out.append(word)
            elif "_" in word:
                # Cắt BPE tại dấu '_' để kiểm thử trường hợp mảnh BPE kết thúc bằng `_@@` (vd: `Thủ_@@` + `tướng`)
                parts = word.split("_")
                for i, p in enumerate(parts):
                    if not p:
                        continue
                    if i < len(parts) - 1:
                        out.append(p + "_@@")
                    else:
                        out.append(p)
            else:
                # Cắt BPE thành các mảnh 3 ký tự nối bằng `@@`
                chunks = [word[i : i + 3] for i in range(0, len(word), 3)]
                for i, c in enumerate(chunks):
                    out.append(c + "@@" if i < len(chunks) - 1 else c)
        return out

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._tok_to_id(tokens)
        return [self._tok_to_id(t) for t in tokens]

    def _tok_to_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._next_id += 1
        return self._vocab[tok]


class TestPhobertPreprocess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dummy_tok = DummyPhobertTokenizer()

    def test_detect_phobert_tokenizer(self):
        self.assertTrue(is_phobert_tokenizer(self.dummy_tok))
        # Kể cả khi nạp từ thư mục checkpoint `outputs/best_model` (không có chữ phobert trong đường dẫn)
        saved_tok = DummyPhobertTokenizer()
        saved_tok.name_or_path = "/content/drive/MyDrive/checkpoint/best_model"
        saved_tok.__class__.__name__  # DummyPhobertTokenizer vẫn chứa 'phobert'
        self.assertTrue(is_phobert_tokenizer(saved_tok))

    def test_word_segmentation_and_bpe_offset_edge_cases(self):
        """
        Kiểm tra các ca khó:
        - Ký tự vô hình `\\ufeff` (GPS Wikipedia) và `\\u200e` (chữ Ả Rập)
        - Dấu gạch dưới `_` có sẵn trong văn bản gốc (`vnu_3626`, `Do Thái_ La Mã`)
        - Ký tự lạ rơi vào `<unk>` (`🐉`) không làm trôi offset các từ phía sau
        - Tách BPE `@@` giữa từ ghép `Thủ_@@` + `tướng`
        """
        raw = "Ông\ufeff là Thủ tướng (ký hiệu vnu_3626, biểu tượng 🐉, کتاب\u200e\u200e) tại Hà Nội."
        aligned = align_segmented_words(raw, seg_fn=_mock_vi_segmenter)
        self.assertTrue(len(aligned) > 0)

        ids, offsets = tokenize_phobert_with_offsets(raw, self.dummy_tok, seg_fn=_mock_vi_segmenter)
        self.assertEqual(len(ids), len(offsets))

        # Offset phải tăng đơn điệu, không rỗng và nằm trong phạm vi chuỗi gốc
        prev_end = 0
        for s, e in offsets:
            self.assertGreaterEqual(s, prev_end)
            self.assertLess(s, e)
            self.assertLessEqual(e, len(raw))
            prev_end = e

        # Ghép span của "Hà_Nội" ở cuối câu (sau cả \ufeff, _, 🐉 và \u200e\u200e) phải khớp đúng "Hà Nội" gốc
        ha_noi_start = raw.index("Hà Nội")
        ha_noi_end = ha_noi_start + len("Hà Nội")
        self.assertIn((ha_noi_start, ha_noi_end), offsets)
        self.assertEqual(raw[ha_noi_start:ha_noi_end], "Hà Nội")

    def test_20_real_viquad_samples_and_auto_256_clamp(self):
        """Kiểm tra trên 20 mẫu thực tế UIT-ViQuAD 2.0 + tự động ép max_len từ 384 xuống 256 cho PhoBERT."""
        train_path = "data/processed/train.jsonl"
        if not os.path.exists(train_path):
            self.skipTest("Không tìm thấy data/processed/train.jsonl")

        samples = []
        has_c, no_c = 0, 0
        with open(train_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not row["is_impossible"] and has_c < 15:
                    samples.append(row)
                    has_c += 1
                elif row["is_impossible"] and no_c < 5:
                    samples.append(row)
                    no_c += 1
                if has_c == 15 and no_c == 5:
                    break

        # Cố tình truyền max_len=384 để kiểm tra tự động hạ xuống 256 cho PhoBERT
        feats = convert_samples_to_features(
            samples,
            self.dummy_tok,
            max_len=384,
            stride=64,
            use_sliding_window=True,
            is_training=True,
            seg_fn=_mock_vi_segmenter,
        )

        by_id = {}
        for feat in feats:
            self.assertEqual(len(feat["input_ids"]), 256)
            self.assertEqual(len(feat["attention_mask"]), 256)
            self.assertEqual(len(feat["offset_mapping"]), 256)
            self.assertNotIn("token_type_ids", feat)
            by_id.setdefault(feat["example_id"], []).append(feat)

        for s in samples:
            qid = str(s["id"])
            wfs = by_id[qid]
            if s["is_impossible"]:
                for wf in wfs:
                    self.assertEqual(wf["start_positions"], wf["cls_index"])
                    self.assertEqual(wf["end_positions"], wf["cls_index"])
            else:
                gold = s["answers"]["text"][0].strip()
                recovered = []
                for wf in wfs:
                    sp, ep = wf["start_positions"], wf["end_positions"]
                    if sp != wf["cls_index"] or ep != wf["cls_index"]:
                        cs, ce = wf["offset_mapping"][sp][0], wf["offset_mapping"][ep][1]
                        recovered.append(s["context"][cs:ce])
                self.assertGreaterEqual(len(recovered), 1, f"Không tìm thấy span cho id={qid}")
                self.assertIn(gold, recovered[0])

    def test_sliding_window_256_and_postprocess_end_to_end(self):
        """Kiểm tra đoạn văn dài >256 token: chia cửa sổ trượt + hậu xử lý lấy lại đúng đáp án gốc (không dính `_`)."""
        prefix = "Quy chế đào tạo tại Đại học Quốc gia Hà Nội quy định khối lượng học tập cho sinh viên. " * 18
        target = "sinh viên phải tích lũy tối thiểu 120 tín chỉ và đạt chuẩn ngoại ngữ"
        suffix = " Kết quả học tập được đánh giá vào cuối mỗi học kỳ chính thức tại Việt Nam." * 14
        context = prefix + target + suffix
        ans_start = context.index(target)

        sample = {
            "id": "phobert_long_1",
            "context": context,
            "question": "Điều kiện để sinh viên được xét tốt nghiệp là gì?",
            "is_impossible": False,
            "answers": {"text": [target], "answer_start": [ans_start]},
        }
        feats = convert_samples_to_features(
            [sample],
            self.dummy_tok,
            max_len=256,
            stride=64,
            use_sliding_window=True,
            is_training=True,
            seg_fn=_mock_vi_segmenter,
        )
        self.assertGreaterEqual(len(feats), 2)

        # Giả lập logits đặt điểm cao đúng vào (start_positions, end_positions) của từng cửa sổ
        n_win = len(feats)
        start_logits = np.full((n_win, 256), -5.0, dtype=np.float32)
        end_logits = np.full((n_win, 256), -5.0, dtype=np.float32)
        for i, wf in enumerate(feats):
            sp, ep = wf["start_positions"], wf["end_positions"]
            if sp == 0 and ep == 0:
                start_logits[i, 0] = 6.0
                end_logits[i, 0] = 6.0
            else:
                start_logits[i, 0] = 1.0
                end_logits[i, 0] = 1.0
                start_logits[i, sp] = 10.0
                end_logits[i, ep] = 10.0

        preds, diffs, _ = postprocess_qa_predictions(
            [{"id": "phobert_long_1", "context": context}],
            feats,
            (start_logits, end_logits),
            n_best_size=10,
            max_answer_length=80,
        )
        self.assertEqual(preds["phobert_long_1"], target)
        self.assertNotIn("_", preds["phobert_long_1"])
        self.assertLess(diffs["phobert_long_1"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
