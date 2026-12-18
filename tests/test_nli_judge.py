"""Kiểm thử logic tách câu, nhận diện từ chối, giả thuyết NLI và độ đồng thuận trong nli_judge.py."""
import json
import pytest

from rag.hallucination.nli_judge import (
    LexicalNLI,
    agreement_with_humans,
    build_hypothesis,
    cohen_kappa,
    fleiss_kappa,
    judge_answer,
    judge_file,
    main,
    split_sentences,
)


def test_split_sentences_preserves_decimals_abbr_and_single_word_answers():
    text = "Điểm tối thiểu là 2.5 theo 3626/QĐ-ĐHQGHN [1]. TS. Nguyễn Văn A ký duyệt [2]."
    assert split_sentences(text) == [
        "Điểm tối thiểu là 2.5 theo 3626/QĐ-ĐHQGHN.",
        "TS. Nguyễn Văn A ký duyệt.",
    ]
    # Đáp án 1 từ / con số (extractive QA hoặc câu trả lời ngắn) không bị xóa mất
    assert split_sentences("100") == ["100"]
    assert split_sentences("8%") == ["8%"]
    assert split_sentences("Giỏi") == ["Giỏi"]
    assert split_sentences("Không") == ["Không"]
    # Câu đầu chỉ có 1 từ ("Có." / "Không.") vẫn được giữ để kiểm chứng mệnh đề khẳng định/phủ định
    assert split_sentences("Không. Đây là học phần điều kiện.") == [
        "Không.",
        "Đây là học phần điều kiện.",
    ]


def test_split_sentences_strips_empty_and_list_markers():
    assert split_sentences("") == []
    assert split_sentences("   ...  ") == []
    assert split_sentences("1.\n- Học lực loại Giỏi\n2) Rèn luyện loại Tốt") == [
        "Học lực loại Giỏi",
        "Rèn luyện loại Tốt",
    ]


def test_judge_answer_distinguishes_refusal_from_short_extractive_span():
    nli = LexicalNLI()
    chunks = ["Điểm rèn luyện được đánh giá theo thang điểm 100."]
    q = "Điểm rèn luyện được chấm theo thang điểm bao nhiêu?"

    ref = judge_answer(nli, "Không tìm thấy thông tin trong tài liệu.", chunks, tau=0.5, question=q)
    assert ref["refusal"] is True and ref["faithfulness"] is None

    empty = judge_answer(nli, "", chunks, tau=0.5, question=q)
    assert empty["refusal"] is True and empty["faithfulness"] is None

    short_ok = judge_answer(nli, "100", chunks, tau=0.5, question=q, question_mode="short")
    assert short_ok["refusal"] is False
    assert len(short_ok["sentences"]) == 1 and short_ok["sentences"][0]["text"] == "100"

    short_wrong_num = judge_answer(nli, "8%", chunks, tau=0.5, question=q, question_mode="short")
    assert short_wrong_num["refusal"] is False
    assert short_wrong_num["supported"] is False


def test_judge_answer_skips_trailing_discourse_refusal_clause():
    nli = LexicalNLI()
    chunks = ["Tiêu chí xét danh hiệu yêu cầu kết quả rèn luyện đạt loại Tốt trở lên."]
    ans = ("Theo quy định, kết quả rèn luyện đạt loại Tốt trở lên. "
           "Do đó, không tìm thấy thông tin trong tài liệu.")
    res = judge_answer(nli, ans, chunks, tau=0.5)
    assert res["refusal"] is False
    assert len(res["sentences"]) == 1
    assert "loại Tốt trở lên" in res["sentences"][0]["text"]


def test_build_hypothesis_modes():
    q = "Đạt bao nhiêu điểm?"
    assert build_hypothesis(q, "100", mode="short") == "Đạt bao nhiêu điểm? 100"
    assert build_hypothesis(q, "100", mode="none") == "100"
    long_sent = "Sinh viên cần đạt tối thiểu từ chín mươi điểm rèn luyện trở lên."
    assert build_hypothesis(q, long_sent, mode="short") == long_sent
    assert build_hypothesis(q, long_sent, mode="always") == f"Đạt bao nhiêu điểm? {long_sent}"


def test_agreement_excludes_gold_premise_by_default():
    judged = [
        {"qid": "q1", "config": "S0", "premise_source": "gold", "refusal": False, "supported": True},
        {"qid": "q1", "config": "S2", "premise_source": "retrieved", "refusal": False, "supported": True},
        {"qid": "q2", "config": "S2", "premise_source": "retrieved", "refusal": False, "supported": False},
    ]
    human = {("q1", "S0"): 2, ("q1", "S2"): 1, ("q2", "S2"): 4}
    m = agreement_with_humans(judged, human)
    assert m["n"] == 2 and m["acc"] == 1.0


def test_kappa_validation_and_cli_glob(tmp_path):
    with pytest.raises(ValueError):
        cohen_kappa([1, 0], [1])
    assert fleiss_kappa([[1, 1, 1], [4, 4, 4]]) == 1.0

    chunks_p = tmp_path / "chunks.jsonl"
    q_p = tmp_path / "q_1.jsonl"
    gen_p = tmp_path / "gen.jsonl"
    out_p = tmp_path / "sub" / "out.jsonl"
    chunks_p.write_text(json.dumps({"id": "c1", "text": "Thang điểm rèn luyện là 100 điểm."}, ensure_ascii=False) + "\n", encoding="utf-8")
    q_p.write_text(json.dumps({"id": "q1", "question": "Thang điểm rèn luyện là bao nhiêu?", "gold_chunks": ["c1"]}, ensure_ascii=False) + "\n", encoding="utf-8")
    gen_p.write_text(json.dumps({"qid": "q1", "config": "S6", "chunk_ids": ["c1"], "answer": "100"}, ensure_ascii=False) + "\n", encoding="utf-8")

    main(["judge", "--gen", str(gen_p), "--chunks", str(chunks_p), "--test", str(tmp_path / "q_*.jsonl"),
          "--out", str(out_p), "--backend", "lexical", "--tau", "0.3"])
    out_rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_rows) == 1 and out_rows[0]["refusal"] is False
