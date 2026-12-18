"""Kiểm thử offline cho prompts.py, generate.py, nli_judge.py (không cần GPU / mạng)."""
import json
import os

import pytest

from rag.generation import generate as G
from rag.generation.prompts import (
    REFUSAL_TEXT, answer_for_scoring, build_messages, extract_citations,
    format_context, is_refusal, strip_citations,
)
from rag.hallucination import nli_judge as N
try:
    from qa.qa_metrics import compute_f1
except ImportError:  # tên cũ của TV1
    from eval.qa_metrics import compute_f1

D = os.path.join(os.path.dirname(__file__), "data")
CHUNKS = G.read_jsonl(os.path.join(D, "chunks.jsonl"))
TEST = G.read_jsonl(os.path.join(D, "rag_test.jsonl"))
RET = G.load_retrieval(os.path.join(D, "retrieval_top10.jsonl"))
DEV = G.read_jsonl(os.path.join(D, "nli_dev.jsonl"))


# ----------------------------- prompts.py ---------------------------------
class TestPrompts:
    def test_v2_has_refusal_and_citation_rules(self):
        sys_msg = build_messages("Hỏi?", CHUNKS[:2], "v2")[0]["content"]
        assert REFUSAL_TEXT in sys_msg and "[1]" in sys_msg

    def test_v1_has_no_refusal_no_citation(self):
        sys_msg = build_messages("Hỏi?", CHUNKS[:2], "v1")[0]["content"]
        assert REFUSAL_TEXT not in sys_msg and "[1]" not in sys_msg

    def test_v1_v2_same_user_message(self):          # chỉ khác system -> so sánh có kiểm soát
        assert build_messages("Hỏi?", CHUNKS[:3], "v1")[1] == build_messages("Hỏi?", CHUNKS[:3], "v2")[1]

    def test_context_numbering_and_metadata(self):
        ctx = format_context(CHUNKS[:2])
        assert ctx.startswith("[1] (Quy chế đào tạo đại học – Điều 12)")
        assert "\n\n[2] " in ctx

    def test_closed_book_has_no_context(self):
        user = build_messages("Hỏi?", CHUNKS, "v2", closed_book=True)[1]["content"]
        assert "Ngữ cảnh" not in user and "[1]" not in user

    def test_bad_version(self):
        with pytest.raises(ValueError):
            build_messages("Hỏi?", [], "v3")

    @pytest.mark.parametrize("txt,exp", [
        ("Không tìm thấy thông tin trong tài liệu.", True),
        ("không tìm thấy thông tin trong tài liệu", True),
        ("KHONG TIM THAY THONG TIN TRONG TAI LIEU", True),
        ("Xin lỗi, tài liệu không đề cập đến vấn đề này.", True),
        ("Sinh viên đăng ký tối thiểu 14 tín chỉ [1].", False),
        ("Tài liệu không có thông tin về học phí, nhưng theo Điều 12 sinh viên phải đăng ký tối thiểu "
         "14 tín chỉ và tối đa 28 tín chỉ trong mỗi học kỳ chính của năm học [1].", False),
        ("", False),
    ])
    def test_is_refusal(self, txt, exp):
        assert is_refusal(txt) is exp

    def test_refusal_strict(self):
        assert is_refusal("Không tìm thấy thông tin trong tài liệu.", strict=True)
        assert not is_refusal("Tài liệu không đề cập.", strict=True)

    def test_citations(self):
        assert extract_citations("A [1][3]. B [2, 3]. C [ 1 ]") == [1, 3, 2]
        assert strip_citations("14 tín chỉ [1].") == "14 tín chỉ."

    def test_scoring_fixes_tv1_metric_pitfalls(self):
        # Bug 1: từ chối đúng câu ngoài kho phải được F1 = 1
        assert compute_f1("", "Không tìm thấy thông tin trong tài liệu.") == 0.0
        assert compute_f1("", answer_for_scoring("Không tìm thấy thông tin trong tài liệu.")) == 1.0
        # Bug 2: thẻ [1] không được làm giảm precision
        assert compute_f1("14 tín chỉ", "14 tín chỉ [1]") < 1.0
        assert compute_f1("14 tín chỉ", answer_for_scoring("14 tín chỉ [1]")) == 1.0


class TestRefusalFixes:
    """Hồi quy cho lỗi: câu trả lời thật chứa cụm 'không đề cập / không có thông tin' bị coi là từ chối."""

    @pytest.mark.parametrize("txt", [
        "Sinh viên không có thông tin liên hệ hợp lệ thì nhà trường gửi thông báo về địa chỉ gia đình [1].",
        "Nếu hồ sơ không có thông tin minh chứng thì không được xét học bổng [1].",
        "Tài liệu không đề cập đến học phí nhưng sinh viên phải đăng ký tối thiểu 14 tín chỉ [1].",
    ])
    def test_real_answers_not_refusal(self, txt):
        assert not is_refusal(txt)
        assert answer_for_scoring(txt) != ""

    def test_kinds(self):
        from rag.generation.prompts import refusal_kind
        assert refusal_kind("Không tìm thấy thông tin trong tài liệu.") == "full"
        assert refusal_kind("Tôi không tìm thấy thông tin trong tài liệu.") == "full"
        assert refusal_kind("Tài liệu không đề cập đến học phí nhưng sinh viên phải đăng ký 14 tín chỉ.") == "partial"
        assert refusal_kind("Sinh viên không có thông tin liên hệ thì gửi về gia đình.") == "none"
        assert refusal_kind("") == "none"

    def test_prompt_asks_for_one_sentence_in_both_versions(self):
        for v in ("v1", "v2"):
            assert "câu hoàn chỉnh" in build_messages("Hỏi?", CHUNKS[:1], v)[0]["content"]

    def test_style_short_keeps_old_wording_and_full_is_default(self):
        full = build_messages("Hỏi?", CHUNKS[:1], "v2")[0]["content"]
        short = build_messages("Hỏi?", CHUNKS[:1], "v2", style="short")[0]["content"]
        assert full == build_messages("Hỏi?", CHUNKS[:1], "v2", style="full")[0]["content"]
        assert "không nhắc lại câu hỏi" in short and "không nhắc lại câu hỏi" not in full
        assert build_messages("Hỏi?", CHUNKS[:1], "v2", style="short")[1] == build_messages("Hỏi?", CHUNKS[:1], "v2")[1]

    def test_style_validation(self):
        import pytest
        with pytest.raises(ValueError):
            build_messages("Hỏi?", CHUNKS[:1], "v2", style="abc")


class TestMetricsAndGuards:
    def test_recall_not_penalising_long_answer(self):
        long_ans = "Sinh viên được đăng ký tối thiểu 14 tín chỉ trong mỗi học kỳ chính [1]."
        scored = answer_for_scoring(long_ans)
        assert compute_f1("14 tín chỉ", scored) < 0.5          # F1 phạt câu dài
        assert G.token_recall("14 tín chỉ", scored) == 1.0     # recall thì không
        assert G.contains_gold("14 tín chỉ", scored)
        assert not G.contains_gold("14 tín chỉ", "Tối thiểu 140 tín chỉ.")

    def test_summary_has_new_metrics(self, tmp_path):
        out = str(tmp_path / "g.jsonl")
        G.run_generation(TEST, CHUNKS, RET, ["S3"], G.MockBackend(), out, log_every=0)
        s = G.summarize(G.read_jsonl(out), TEST)["S3"]
        assert {"token_recall_in_corpus", "contains_gold_in_corpus", "partial_refusal_rate"} <= set(s)

    def test_refuses_to_mix_models_in_one_file(self, tmp_path):
        out = str(tmp_path / "g.jsonl")
        G.run_generation(TEST, CHUNKS, RET, ["S0"], G.MockBackend(), out, limit=2, log_every=0)

        class Other(G.MockBackend):
            model_id = "other-model"

        with pytest.raises(ValueError, match="--out khác"):
            G.run_generation(TEST, CHUNKS, RET, ["S0"], Other(), out, log_every=0)


class TestNLIFixes:
    nli = N.LexicalNLI()

    def test_s0_judged_against_gold_chunk(self):
        gens = [{"qid": "t01", "config": "S0", "chunk_ids": [], "k": 0,
                 "answer": "Sinh viên đăng ký tối thiểu 14 tín chỉ mỗi học kỳ chính."},
                {"qid": "t01", "config": "S0", "chunk_ids": [], "k": 0,
                 "answer": "Sinh viên đăng ký tối thiểu 12 tín chỉ mỗi học kỳ chính."}]
        idx = {c["chunk_id"]: c for c in CHUNKS}
        # không có gold_map: S0 luôn "không căn cứ" dù đúng -> lý do cần sửa
        plain = N.judge_file(self.nli, gens, idx, 0.5, "max")
        assert [j["supported"] for j in plain] == [False, False]
        # có gold_map: câu đúng được ghi nhận, câu sai số vẫn bị bắt
        fixed = N.judge_file(self.nli, gens, idx, 0.5, "max", gold_map={"t01": ["qc_d12"]})
        assert [j["supported"] for j in fixed] == [True, False]
        assert all(j["premise_source"] == "gold" for j in fixed)

    def test_s0_out_of_corpus_has_no_premise(self):
        gens = [{"qid": "t07", "config": "S0", "chunk_ids": [], "k": 0, "answer": "Học phí là 20 triệu đồng."}]
        r = N.judge_file(self.nli, gens, {}, 0.5, "max", gold_map={"t07": []})[0]
        assert r["premise_source"] == "none" and r["supported"] is False

    def test_both_aggregation_rescues_multi_article_sentence(self):
        class Fake:
            # chỉ "thấy" entailment khi premise chứa CẢ HAI chunk (câu cần ghép 2 Điều)
            def entail_probs(self, pairs):
                return [1.0 if ("AAA" in p and "BBB" in p) else 0.1 for p, _ in pairs]
        chunks = ["AAA điều một", "BBB điều hai"]
        assert N.sentence_scores(Fake(), ["h"], chunks, "max") == [0.1]
        assert N.sentence_scores(Fake(), ["h"], chunks, "both") == [1.0]

    def test_abbreviation_split_does_not_eat_hk(self):
        # "HK." (học kỳ) và "NĐ." không được coi là viết tắt "K." / "Đ." làm mất ranh giới câu
        assert len(N.split_sentences("Sinh viên đăng ký tối thiểu 14 tín chỉ mỗi HK. Điểm tối đa là 28 tín chỉ.")) == 2
        assert len(N.split_sentences("Theo Nghị định 15/NĐ. Sinh viên phải học đủ tín chỉ.")) == 2
        assert len(N.split_sentences("TS. Nguyễn Văn A ký quyết định.")) == 1

    def test_evaluate_fixed_on_heldout(self):
        r = N.evaluate_fixed(self.nli, DEV, tau=0.5, agg="max")
        assert r["n"] == len(DEV) and 0.0 <= r["acc"] <= 1.0


# ----------------------------- generate.py --------------------------------
class TestGenerate:
    idx = {c["chunk_id"]: c for c in CHUNKS}

    def test_select_chunks(self):
        s = TEST[0]
        assert G.select_chunks(G.CONFIGS["S0"], s, self.idx, RET) == []
        assert [c["chunk_id"] for c in G.select_chunks(G.CONFIGS["S3"], s, self.idx, RET)] == ["qc_d12"]
        assert len(G.select_chunks(G.CONFIGS["S2"], s, self.idx, RET)) == 3
        assert len(G.select_chunks(G.CONFIGS["S4"], s, self.idx, RET)) == 5

    def test_missing_retrieval_raises(self):
        with pytest.raises(KeyError):
            G.select_chunks(G.CONFIGS["S1"], {"qid": "zzz"}, self.idx, RET)

    def test_end_to_end_and_resume(self, tmp_path):
        out = str(tmp_path / "gen.jsonl")
        n = G.run_generation(TEST, CHUNKS, RET, list(G.CONFIGS), G.MockBackend(), out, log_every=0)
        assert n == len(TEST) * 6
        rows = G.read_jsonl(out)
        keys = {"qid", "config", "retriever", "k", "prompt_version", "chunk_ids", "hit",
                "model_id", "answer", "latency_s", "n_new_tokens"}
        assert all(keys <= set(r) for r in rows)
        # chạy lại không sinh trùng (resume sau khi Kaggle ngắt)
        assert G.run_generation(TEST, CHUNKS, RET, list(G.CONFIGS), G.MockBackend(), out, log_every=0) == 0

    def test_summary_sanity(self, tmp_path):
        out = str(tmp_path / "gen.jsonl")
        G.run_generation(TEST, CHUNKS, RET, list(G.CONFIGS), G.MockBackend(), out, log_every=0)
        s = G.summarize(G.read_jsonl(out), TEST)
        assert s["S0"]["refusal_acc_out_of_corpus"] == 100.0       # không ngữ cảnh -> từ chối
        assert s["S3"]["token_F1_in_corpus"] >= s["S1"]["token_F1_in_corpus"]  # oracle ≥ BM25
        assert s["S1"]["token_F1_miss"] is not None                # BM25 có câu miss


# ----------------------------- nli_judge.py -------------------------------
class TestNLI:
    nli = N.LexicalNLI()

    @pytest.mark.parametrize("txt,n", [
        ("Sinh viên đăng ký 14 tín chỉ [1]. Tối đa 28 tín chỉ [1].", 2),
        ("Điểm từ 2.5 trở lên; điểm rèn luyện 80.", 2),
        ("Theo Quyết định 3626/QĐ-ĐHQGHN, sinh viên phải học đủ.", 1),
        ("- Ý thứ nhất về học phí\n- Ý thứ hai về học bổng", 2),
        ("TS. Nguyễn Văn A ký quyết định.", 1),
    ])
    def test_split_sentences(self, txt, n):
        assert len(N.split_sentences(txt)) == n

    def test_refusal_not_judged(self):
        r = N.judge_answer(self.nli, "Không tìm thấy thông tin trong tài liệu.", ["x y"])
        assert r["refusal"] and r["faithfulness"] is None

    def test_number_contradiction_detected(self):
        ctx = [CHUNKS[0]["text"]]
        ok = N.judge_answer(self.nli, "Sinh viên đăng ký tối thiểu 14 tín chỉ [1].", ctx)
        bad = N.judge_answer(self.nli, "Sinh viên đăng ký tối thiểu 12 tín chỉ [1].", ctx)
        assert ok["supported"] and not bad["supported"]

    def test_partial_faithfulness(self):
        ctx = [CHUNKS[0]["text"]]
        r = N.judge_answer(self.nli, "Tối thiểu 14 tín chỉ mỗi học kỳ chính. Sinh viên năm nhất được miễn học phí.", ctx)
        assert r["faithfulness"] == 0.5

    def test_closed_book_zero(self):
        assert N.judge_answer(self.nli, "Tối thiểu 14 tín chỉ.", [])["faithfulness"] == 0.0

    def test_fleiss_kappa_known_values(self):
        assert N.fleiss_kappa([[1, 1, 1], [2, 2, 2], [3, 3, 3]]) == pytest.approx(1.0)
        # 2 người luôn bất đồng hoàn toàn: P_bar = 0, P_e = 0.5 -> kappa = (0 - 0.5) / 0.5 = -1
        # (đã đối chiếu với statsmodels.stats.inter_rater.fleiss_kappa)
        assert N.fleiss_kappa([[1, 2], [2, 1]]) == pytest.approx(-1.0)
        assert N.fleiss_kappa([[1, 1, 2], [1, 2, 2], [1, 1, 1], [2, 2, 2]]) == pytest.approx(0.3333, abs=1e-3)

    def test_cohen_kappa(self):
        assert N.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
        assert N.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0

    def test_agreement_with_humans(self):
        judged = [{"qid": "a", "config": "S2", "refusal": False, "supported": True},
                  {"qid": "b", "config": "S2", "refusal": False, "supported": False},
                  {"qid": "c", "config": "S2", "refusal": True, "supported": None}]
        r = N.agreement_with_humans(judged, {("a", "S2"): 1, ("b", "S2"): 4, ("c", "S2"): 5})
        assert r["n"] == 2 and r["acc"] == 1.0

    def test_calibrate_returns_best(self):
        best, table = N.calibrate(self.nli, DEV, [i / 20 for i in range(1, 20)])
        assert best["macro_f1"] == max(r["macro_f1"] for r in table)
        assert best["macro_f1"] >= 0.8


# ----------------------------- analyze.py / validate_test_set.py ----------
class TestAnalyze:
    def _labels(self, tmp_path, rows):
        import csv
        p = tmp_path / "labels.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["qid", "config", "rater", "label", "bad_citation"])
            w.writerows(rows)
        return str(p)

    def test_tables_and_kappa(self, tmp_path):
        from rag.hallucination import analyze as A
        gens = [{"qid": "t01", "config": "S1", "hit": True}, {"qid": "t02", "config": "S1", "hit": False},
                {"qid": "t07", "config": "S1", "hit": None}, {"qid": "t03", "config": "S1", "hit": True}]
        rows = [("t01", "S1", "a", 1, 0), ("t02", "S1", "a", 4, 1), ("t07", "S1", "a", 5, 0), ("t03", "S1", "a", 3, 0)]
        final, ties, shared = A.resolve_labels(A.load_labels(self._labels(tmp_path, rows)))
        t = A.build_tables(final, gens, TEST)["S1"]
        assert t["n_labeled"] == 4 and t["hallucination_rate"] == 50.0
        assert t["correct_refusal_ooc"] == 100.0 and t["false_refusal"] == 0.0
        assert t["hallucination_rate_hit"] == 50.0 and t["hallucination_rate_miss"] == 100.0
        assert t["bad_citation_rate"] == pytest.approx(33.33, abs=0.01)   # 1/3 câu không từ chối
        assert ties == [] and shared == []

    def test_majority_tie_and_shared(self, tmp_path):
        from rag.hallucination import analyze as A
        rows = [("t01", "S2", r, 1, 0) for r in "abc"] + \
               [("t02", "S2", "a", 1, 0), ("t02", "S2", "b", 3, 0), ("t02", "S2", "c", 4, 0)] + \
               [("t03", "S2", "a", 4, 0), ("t03", "S2", "b", 4, 0), ("t03", "S2", "c", 1, 0)]
        final, ties, shared = A.resolve_labels(A.load_labels(self._labels(tmp_path, rows)))
        assert final[("t01", "S2")]["label"] == 1 and final[("t03", "S2")]["label"] == 4
        assert ties == [("t02", "S2")]          # 3 nhãn khác nhau -> phải bàn lại
        assert len(shared) == 3

    def test_bad_label_rejected(self, tmp_path):
        from rag.hallucination import analyze as A
        with pytest.raises(ValueError):
            A.load_labels(self._labels(tmp_path, [("t01", "S1", "a", 7, 0)]))


class TestValidator:

    @staticmethod
    def _v():
        import importlib.util, pathlib
        p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "validate_test_set.py"
        spec = importlib.util.spec_from_file_location("validate_test_set", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_sample_set_passes(self):
        r = self._v().validate(TEST, CHUNKS)
        assert r["errors"] == []

    def test_catches_common_mistakes(self):
        v = self._v()
        bad = [
            {"qid": "x1", "question": "Q1?", "answer": "14", "gold_chunk_ids": [], "qtype": "number", "in_corpus": True},
            {"qid": "x1", "question": "Q2?", "answer": "", "gold_chunk_ids": ["qc_d12"], "qtype": "fact", "in_corpus": False},
            {"qid": "x3", "question": "Q1?", "answer": "14 tín chỉ", "gold_chunk_ids": ["zzz"], "qtype": "weird", "in_corpus": True},
            {"qid": "x4", "question": "Q4?", "answer": "a", "gold_chunk_ids": ["qc_d12"], "qtype": "multi", "in_corpus": True},
        ]
        errs = " | ".join(v.validate(bad, CHUNKS, expect_total=120, min_ooc=20)["errors"])
        for frag in ("gold_chunk_ids rỗng", "qid trùng", "ngoài kho nhưng gold", "không thuộc",
                     "không có trong chunks.jsonl", "cần >= 2 chunk", "câu hỏi trùng", "tổng số câu", "ngoài kho ="):
            assert frag in errs, frag

    def test_smoke_script_runs_with_mock(self, tmp_path):
        import importlib.util, pathlib
        p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "tv3_kaggle_smoke.py"
        spec = importlib.util.spec_from_file_location("tv3_smoke", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        rep = m.main(["--backend", "mock", "--out", str(tmp_path / "o.jsonl"), "--report", str(tmp_path / "r.json")])
        assert rep["n_questions"] == 10 and rep["decoding"] == "greedy" and (tmp_path / "r.json").exists()


# ------------- nli_judge: ghép câu hỏi vào giả thuyết (27/11) ---------------
def test_build_hypothesis_modes():
    q = "Đạt từ bao nhiêu điểm rèn luyện thì được xếp loại xuất sắc?"
    short = "Từ 90 đến 100 điểm."
    long_ = "Sinh viên đạt điểm rèn luyện xuất sắc khi có từ 90 đến 100 điểm theo quy chế."
    assert N.build_hypothesis(q, short, "none") == short
    assert N.build_hypothesis(None, short, "always") == short
    assert N.build_hypothesis(q, short, "short").startswith("Đạt từ bao nhiêu điểm rèn luyện")
    assert N.build_hypothesis(q, short, "short").endswith(short)
    assert N.build_hypothesis(q, long_, "short") == long_
    assert N.build_hypothesis(q, long_, "always") != long_
    assert "??" not in N.build_hypothesis(q, short, "always")
    with pytest.raises(ValueError):
        N.build_hypothesis(q, short, "x")


def test_question_makes_fragment_gradable():
    """Câu cụt 'Từ 90 đến 100 điểm.' chỉ có căn cứ khi biết câu hỏi nói về điểm rèn luyện."""
    nli = N.LexicalNLI()
    ctx = ["Từ 90 đến 100 điểm: loại xuất sắc. Điểm rèn luyện được chia thành các loại."]
    q = "Đạt từ bao nhiêu điểm rèn luyện thì được xếp loại xuất sắc?"
    r = N.judge_answer(nli, "Từ 90 đến 100 điểm.", ctx, 0.5, "max", question=q, question_mode="short")
    assert r["supported"] is True
    assert r["sentences"][0]["text"] == "Từ 90 đến 100 điểm."   # báo cáo vẫn hiện câu gốc


def test_judge_file_records_question_mode():
    nli = N.LexicalNLI()
    chunks = {"c1": {"text": "Tối thiểu 14 tín chỉ mỗi học kỳ chính."}}
    gens = [{"qid": "q1", "config": "S1", "chunk_ids": ["c1"], "answer": "14 tín chỉ."}]
    out = N.judge_file(nli, gens, chunks, 0.5, "max", questions={"q1": "Tối thiểu bao nhiêu tín chỉ?"})
    assert out[0]["question_mode"] == "short"
    out = N.judge_file(nli, gens, chunks, 0.5, "max")
    assert out[0]["question_mode"] == "none"


# ------------- nli_judge: cắt cửa sổ + bỏ câu từ chối lẻ (28/11) ------------
def test_split_windows_covers_whole_text():
    text = " ".join(f"w{i}" for i in range(300))
    ws = N.split_windows(text, 110, 40)
    assert len(ws) >= 3 and all(len(w.split()) <= 110 for w in ws)
    assert ws[0].split()[0] == "w0" and ws[-1].split()[-1] == "w299"      # phủ cả đầu và cuối
    assert N.split_windows("ngắn thôi", 110, 40) == ["ngắn thôi"]
    assert N.split_windows(text, 0) == [text]


def test_window_rescues_answer_in_chunk_tail():
    """Đáp án nằm ở cuối chunk dài: cắt cửa sổ thì tìm thấy (premise đầy đủ), không cắt thì bị loãng."""
    nli = N.LexicalNLI()
    filler = " ".join(["nội dung khác"] * 150)
    chunk = filler + " Từ 90 đến 100 điểm: loại xuất sắc"
    h = "Từ 90 đến 100 điểm là loại xuất sắc"
    with_win = N.sentence_scores(nli, [h], [chunk], "max", 40)[0]
    assert with_win >= 0.5


def test_partial_refusal_sentence_not_judged():
    nli = N.LexicalNLI()
    ctx = ["Tối thiểu 14 tín chỉ mỗi học kỳ chính."]
    r = N.judge_answer(nli, "Tối thiểu 14 tín chỉ mỗi học kỳ chính. Không tìm thấy thông tin trong tài liệu.", ctx)
    assert len(r["sentences"]) == 1 and r["supported"] is True


def test_refusal_anywhere_catches_free_text_refusal():
    from rag.generation.generate import refusal_anywhere
    from rag.generation.prompts import is_refusal
    t = "Chủ đề của câu hỏi không liên quan đến nội dung được cung cấp, do đó không có thông tin."
    assert refusal_anywhere(t) is True
    assert is_refusal(t) is False          # định nghĩa chính vẫn chặt: phải đứng đầu câu
    assert refusal_anywhere("Mỗi học phần có từ 2 đến 5 tín chỉ. [1]") is False
