"""Verify the archived baseline metrics using only Python's standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent / "artifacts" / "baseline_seed42"
MODELS = ("mlp", "cnn", "cnn_aug")
SIGMAS = (0., .05, .1, .2, .3)


def verify(root=ROOT):
    config = json.loads((root / "config.json").read_text())
    with (root / "test_metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = {(r["model"], float(r["sigma"])): float(r["accuracy"]) for r in rows}
    assert len(rows) == len(metrics) == 15
    assert set(metrics) == {(m, s) for m in MODELS for s in SIGMAS}
    assert all(0 <= v <= 1 for v in metrics.values())
    with (root / "history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))
    for model in MODELS:
        with (root / f"confusion_{model}.csv").open(newline="") as f:
            matrix = [[int(x) for x in row] for row in csv.reader(f)]
        assert len(matrix) == 10 and all(len(row) == 10 for row in matrix)
        assert all(x >= 0 for row in matrix for x in row)
        assert sum(map(sum, matrix)) == config["test_samples"]
        acc = sum(matrix[i][i] for i in range(10)) / config["test_samples"]
        assert math.isclose(acc, metrics[model, 0.])
        epochs = [r for r in history if r["model"] == model]
        assert [int(r["epoch"]) for r in epochs] == list(range(1, config["epochs"]+1))
        print(f"{model:8} clean={acc:.2%}, sigma=.30={metrics[model,.3]:.2%}")
    print("Archive consistency verified (not a model retraining).")


if __name__ == "__main__":
    verify()
