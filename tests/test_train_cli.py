import json

import pytest

from predmaint import __main__ as cli


def test_report(trained):
    result, root = trained
    test = result.report["test"]
    assert test["model"]["failures"] > 0
    assert result.report["pr_auc"]["model"] > result.report["pr_auc"]["rules"]
    saved = json.loads((root / "reports" / "metrics.json").read_text())
    assert saved["threshold"] == round(result.threshold, 4)
    card = (root / "reports" / "model_card.md").read_text()
    assert "| Gradient boosting |" in card
    assert any((root / "reports").glob("asset_*.png"))


def test_scored_rows_cover_validation_and_test(trained):
    result, _ = trained
    s = result.scored
    assert s["risk"].between(0, 1).all()
    assert s["date"].min().strftime("%Y-%m") == "2026-01"
    assert not s["failed"].any()


def test_rank_command(trained, capsys):
    _, root = trained
    assert cli.main(["rank", "--date", "2026-06-01", "--artifacts", str(root / "artifacts")]) == 0
    assert "above the threshold" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["rank", "--date", "2019-01-01", "--artifacts", str(root / "artifacts")])


def test_train_command(tmp_path, capsys):
    assert (
        cli.main(["train", "--assets", "60", "--artifacts", str(tmp_path / "a"), "--reports", str(tmp_path / "r")]) == 0
    )
    assert (tmp_path / "a" / "model.joblib").exists()
    assert '"model"' in capsys.readouterr().out
