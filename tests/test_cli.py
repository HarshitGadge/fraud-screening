import json

from fraud_screening.cli import main


def test_train_end_to_end_on_synthetic_data(tmp_path, raw_postings, capsys):
    data = tmp_path / "postings.csv"
    raw_postings.to_csv(data, index=False)
    out = tmp_path / "results"
    rc = main(
        [
            "train",
            "--data",
            str(data),
            "--out",
            str(out),
            "--no-verify",
            "--folds",
            "3",
            "--n-estimators",
            "30",
            "--save-model",
        ]
    )
    assert rc == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["selected_model"] in ("logistic_regression", "lightgbm")
    assert set(m["budgets"]) == {"top_2pct", "top_5pct", "top_10pct"}
    assert m["data"]["postings"] == len(raw_postings)
    assert m["data"]["train_postings"] + m["data"]["test_postings"] == len(raw_postings)
    for model in ("logistic_regression", "lightgbm"):
        # average precision can land a float ulp above 1.0 on a perfect ranking (seen with Python 3.10 in CI)
        assert 0 <= m["test"][model]["pr_auc"] <= 1 + 1e-9
    # the synthetic scams are easy, so a working pipeline ranks them well
    assert m["test"][m["selected_model"]]["roc_auc"] > 0.9
    assert (out / "model.joblib").exists()
    assert "top 5% queue" in capsys.readouterr().out


def test_export_writes_a_scorer(tmp_path, raw_postings, capsys):
    data = tmp_path / "postings.csv"
    raw_postings.to_csv(data, index=False)
    out = tmp_path / "models" / "scorer.joblib"
    rc = main(["export", "--data", str(data), "--out", str(out), "--no-verify", "--n-estimators", "30"])
    assert rc == 0
    assert out.exists()
    assert "review cutoff" in capsys.readouterr().out
