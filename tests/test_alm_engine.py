import pytest
from fastapi.testclient import TestClient
from data_pipeline import build_etl_pipeline, load_table
from ml_forecaster import LiquidityForecastEngine
from ftp_engine import evaluate_balance_sheet, calculate_ftp_rate, optimize_deposit_rate
from backend_api import app

client = TestClient(app)

@pytest.fixture(scope="module")
def setup_data():
    build_etl_pipeline(force_reset=True)
    pos_df = load_table("internal_positions")
    yield_df = load_table("market_yield_curve")
    hist_df = load_table("historical_liquidity_flows")
    forecaster = LiquidityForecastEngine()
    forecaster.train(hist_df)
    return pos_df, yield_df, forecaster

def test_ftp_interpolation(setup_data):
    _, yield_df, _ = setup_data
    ftp = calculate_ftp_rate(yield_df, target_tenor_days=32, shock_bps=0)
    assert ftp["final_ftp_rate_pct"] == pytest.approx(48.80, abs=0.05)

def test_ml_guardrail_ood_warning(setup_data):
    _, _, forecaster = setup_data
    res = forecaster.predict_and_validate(policy_rate=48.0, spread=5.0, is_month_end=0, is_tax_week=0)
    assert res["confidence_score_pct"] < 80.0
    assert any("UYARI" in note for note in res["validation_notes"])

def test_critical_lcr_alert_trigger(setup_data):
    pos_df, yield_df, _ = setup_data
    res = evaluate_balance_sheet(pos_df, yield_df, deposit_rate_32d=42.0, shock_bps=0, forecasted_daily_flow=-2000.0)
    assert res["lcr_pct"] < 100.0
    assert "YÜKSEK" in res["risk_level"]

def test_rate_optimizer_respects_lcr_constraint(setup_data):
    pos_df, yield_df, forecaster = setup_data
    opt = optimize_deposit_rate(
        pos_df, yield_df, forecaster,
        market_avg_rate=47.5, shock_bps=0, is_month_end=0, is_tax_week=0, min_target_lcr=115.0
    )
    assert opt["achieved_lcr_pct"] >= 114.5
    assert 38.0 <= opt["optimal_deposit_rate_32d"] <= 58.0

def test_api_endpoints():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "active"

    sim = client.post("/simulate", json={
        "deposit_rate_32d": 48.0,
        "market_avg_rate": 47.5,
        "shock_bps": 100,
        "is_month_end": 1,
        "is_tax_week": 0
    })
    assert sim.status_code == 200
    data = sim.json()
    assert "ml_liquidity_forecast" in data
    assert "alm_decision_report" in data