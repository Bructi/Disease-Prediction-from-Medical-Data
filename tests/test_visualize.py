"""Tests for Seaborn clinical trend and diagnostic chart generation."""

from ml.datasets import DISEASE_IDS
from ml.visualize import generate_all_charts


def test_generate_all_charts_creates_pngs(tmp_path):
    outputs = generate_all_charts(charts_dir=tmp_path)
    assert set(outputs.keys()) == set(DISEASE_IDS)
    for disease_id, paths in outputs.items():
        assert len(paths) == 6
        for p in paths:
            assert p.exists(), f"Missing chart for {disease_id}: {p}"
            assert p.stat().st_size > 5_000
