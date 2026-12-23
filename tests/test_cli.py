import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from stock_forecast import cli, config

runner = CliRunner()


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    """Fake prices instead of Yahoo Finance, and write everything to a temp folder."""
    rng = np.random.default_rng(0)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, size=200))
    prices = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1_000_000},
        index=pd.bdate_range("2023-01-02", periods=200, name="Date"),
    )
    monkeypatch.setattr(cli, "fetch_price_history", lambda *args, **kwargs: prices)
    for name in ("RAW_DIR", "PROCESSED_DIR", "FIGURES_DIR", "RUNS_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    return tmp_path / "runs_dir"


def _run(*extra: str):
    args = ["run", "--ticker", "TEST", "--start", "2023-01-01", "--end", "2023-12-31", "--model", "naive"]
    return runner.invoke(cli.app, [*args, *extra])


def test_run_writes_a_report_with_the_requested_forecast(runs_dir):
    result = _run("--future-days", "3")

    assert result.exit_code == 0, result.output
    report = json.loads(next(runs_dir.glob("*/report.json")).read_text())
    assert report["horizon_days"] == 1
    assert len(report["forecast"]) == 3


def test_run_scales_the_forecast_band_to_the_backtest_horizon(runs_dir):
    result = _run("--horizon", "5", "--future-days", "5")

    assert result.exit_code == 0, result.output
    report = json.loads(next(runs_dir.glob("*/report.json")).read_text())
    day_5 = report["forecast"][4]
    spread = day_5["upper_bound"] / day_5["predicted_close"] - 1
    assert spread == pytest.approx(report["metrics"]["mae"], rel=1e-3)


def test_run_rejects_an_unknown_model(runs_dir):
    result = _run("--model", "crystal_ball")

    assert result.exit_code != 0
    assert not runs_dir.exists()
