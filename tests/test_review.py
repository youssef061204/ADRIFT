"""Published comparisons must be reproducible without the private data cache."""
import json
from pathlib import Path

import numpy as np
import pytest

from adrift.evaluation import interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v2"


def read(path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("split,count", [("confirm", 512), ("extra", 128)])
def test_summary_links_to_unique_paired_rows(split, count):
    summary = read(OUT / f"{split}-results.json")
    run = OUT / "runs" / summary["run"]
    assert summary == read(run / "results.json")
    assert summary == read(ROOT / "web/public/bundles" / f"{split}-results.json")
    frozen = read(run / "freeze.json")
    rows = [read(run / f"{i}.json") for i in frozen["indices"]]
    assert len(rows) == len({r["wmo"] for r in rows}) == count
    difference = [r["planning"]["adaptive_coherent"]["score"] -
                  r["planning"]["fixed_coherent"]["score"] for r in rows]
    assert interval(difference) == pytest.approx(summary["primary"])


def test_exploratory_sample_is_separate_and_paired():
    result = read(OUT / "review/single-pass.json")
    rows = result["rows"]
    assert result["exploratory"]
    assert len(rows) == len({r["wmo"] for r in rows}) == 512
    scores = np.array([[r["adaptive"], r["fixed"]] for r in rows])
    assert np.all((0 <= scores) & (scores <= 1))
    assert interval(scores[:, 0] - scores[:, 1]) == pytest.approx(result["difference"])
