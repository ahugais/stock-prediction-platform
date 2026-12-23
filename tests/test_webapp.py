from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from stock_forecast import config, fetch

WEBAPP = Path(__file__).parents[1] / "src" / "stock_forecast" / "webapp.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The dashboard with fake prices, writing its files to a temp folder."""
    rng = np.random.default_rng(0)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, size=200))
    prices = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1_000_000},
        index=pd.bdate_range("2023-01-02", periods=200, name="Date"),
    )
    monkeypatch.setattr(fetch, "fetch_price_history", lambda *args, **kwargs: prices)
    for name in ("RAW_DIR", "PROCESSED_DIR", "FIGURES_DIR", "RUNS_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    return AppTest.from_file(str(WEBAPP), default_timeout=60).run()


def test_dashboard_waits_for_predict(app):
    assert not app.exception
    assert "click **Predict**" in app.info[0].value


def test_dashboard_shows_a_forecast(app):
    app.selectbox[0].select("naive")
    app.button[0].click().run()

    assert not app.exception
    assert app.success[0].value == "Done predicting AAPL"
    assert "Predicted price in 7 days" in [metric.label for metric in app.metric]


def test_dashboard_asks_for_a_symbol(app):
    app.text_input[0].set_value("")
    app.button[0].click().run()

    assert not app.exception
    assert app.error[0].value == "Enter a stock symbol."
