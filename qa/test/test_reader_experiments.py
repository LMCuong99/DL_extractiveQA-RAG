import json
import sys

import pytest
from transformers import BertConfig, BertModel

from qa.modeling import SpanAwareDualHeadQA, load_qa_model
from qa.train import save_detailed_predictions
from scripts import run_s6_extractive as s6


def test_checkpoint_settings_and_calibration(tmp_path):
    config = BertConfig(vocab_size=24, hidden_size=8, num_hidden_layers=1,
                        intermediate_size=16, num_attention_heads=2)
    model = SpanAwareDualHeadQA(BertModel(config, add_pooling_layer=False),
                                win_loss_weight=0.7, rdrop_alpha=0.5, best_gamma=0.2)
    checkpoint = tmp_path / "best_model"
    model.save_pretrained(checkpoint)
    loaded = load_qa_model(checkpoint)
    assert (loaded.rdrop_alpha, loaded.win_loss_weight) == (0.5, 0.7)
    loaded.save_pretrained(checkpoint)
    overrides = load_qa_model(checkpoint, rdrop_alpha=0.0, win_loss_weight=0.3)
    assert (overrides.rdrop_alpha, overrides.win_loss_weight) == (0.0, 0.3)

    train_summary = {"run_name": "reader", "best_null_threshold": 0.1, "best_dual_gamma": 0.2}
    eval_summary = {"best_null_threshold": -0.8, "best_dual_gamma": 0.0,
                    "config": {"model_name": str(checkpoint), "win_rank_weight": 0.4}}
    (tmp_path / "metrics_summary.json").write_text(json.dumps(train_summary))
    eval_path = tmp_path / "eval_metrics_summary.json"
    eval_path.write_text(json.dumps(eval_summary))
    assert s6.reader_settings(checkpoint, loaded) == ("reader", -0.8, 0.0, 0.4)
    assert s6.reader_settings(checkpoint, loaded, null_thresh=0.0) == ("reader", 0.0, 0.0, 0.4)
    del eval_summary["best_dual_gamma"]
    eval_path.write_text(json.dumps(eval_summary))
    assert s6.reader_settings(checkpoint, loaded) == ("reader", 0.1, 0.2, 0.5)
    name = s6.output_stem(checkpoint, "reader", "S6", "dense", 3)
    assert name != s6.output_stem(tmp_path / "other" / "best_model", "reader", "S6", "dense", 3)

    (tmp_path / "metrics_summary.json").unlink()
    eval_summary.update(run_name="generated_eval_name", best_dual_gamma=0.0)
    eval_path.write_text(json.dumps(eval_summary))
    assert s6.reader_settings(checkpoint, loaded) == (tmp_path.name, -0.8, 0.0, 0.4)


@pytest.mark.parametrize("retrieval, error", [
    ([], "qid=q"),
    ([{"qid": "q", "retriever": "dense", "chunk_ids": ["missing"]}], "chunk_id=missing"),
])
def test_incomplete_retrieval_fails_before_inference(tmp_path, monkeypatch, retrieval, error):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"id": "q", "question": "?"}))
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("")
    results = tmp_path / "retrieval.jsonl"
    results.write_text("\n".join(map(json.dumps, retrieval)))
    monkeypatch.setattr(sys, "argv", ["s6", "--questions_glob", str(questions),
                                      "--chunks_file", str(chunks), "--retrieval_file", str(results)])
    with pytest.raises(ValueError, match=error):
        s6.main()


def test_detailed_predictions_support_both_answer_formats(tmp_path):
    samples = [
        {"id": "q1", "answers": [{"text": "x", "answer_start": 0}]},
        {"id": "q2", "answers": {"text": ["x"], "answer_start": [0]}},
        {"id": "q3", "answers": [], "is_impossible": True},
    ]
    preds = {"q1": "x", "q2": "x", "q3": ""}
    path = tmp_path / "predictions.json"
    save_detailed_predictions([dict(q, question="?", context="x") for q in samples],
                              preds, preds, {}, path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert [r["gold_answers"] for r in rows] == [["x"], ["x"], []]
    assert all(r["em"] == r["f1"] == 1 for r in rows)
