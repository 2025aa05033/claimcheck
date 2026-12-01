import pytest

from claimcheck.metrics import percentile, prf, rate, recall_at_k, reciprocal_rank, set_scores, slot_scores


def test_percentile_matches_linear_interpolation():
    xs = [10, 20, 30, 40, 50]
    assert percentile(xs, 50) == 30
    assert percentile(xs, 95) == pytest.approx(48.0)
    assert percentile([7], 95) == 7 and percentile([], 50) is None


def test_prf_edge_cases():
    assert prf(0, 0, 0) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert prf(0, 2, 0)["precision"] == 0.0
    assert prf(3, 1, 1)["f1"] == pytest.approx(0.75)


def test_slot_scores_compare_name_value_pairs():
    gold = [{"claim_type": "motor.theft", "police_report_filed": False}, {}]
    pred = [{"claim_type": "motor.theft", "police_report_filed": True}, {"incident_date": "2026-12-05"}]
    s = slot_scores(gold, pred)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 2, 1)
    assert s["precision"] == pytest.approx(1 / 3) and s["recall"] == pytest.approx(0.5)


def test_set_scores():
    assert set_scores([["a", "b"]], [["a"]]) == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3)}


def test_retrieval_metrics():
    ranked = ["X", "A", "B"]
    assert recall_at_k({"A"}, ranked, 1) == 0.0 and recall_at_k({"A"}, ranked, 3) == 1.0
    assert reciprocal_rank({"A", "B"}, ranked) == 0.5 and reciprocal_rank({"Z"}, ranked) == 0.0


def test_rate():
    assert rate([True, False, True, True]) == 0.75 and rate([]) is None
