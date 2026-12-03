from fastapi import FastAPI
from pydantic import BaseModel, Field
from data_pipeline import build_etl_pipeline, load_table, insert_audit_log
from ml_forecaster import LiquidityForecastEngine
from ftp_engine import evaluate_balance_sheet, calculate_ftp_rate, optimize_deposit_rate

app = FastAPI(
    title="TreasuryMind ALM & FTP Enterprise API",
    description="Hazine Bilanço Yönetimi için Monte Carlo CFaR, Scipy Optimizasyon ve FTP servisi.",
    version="2.0.0"
)

build_etl_pipeline()
forecaster = LiquidityForecastEngine()
forecaster.train(load_table("historical_liquidity_flows"))

class SimulationRequest(BaseModel):
    deposit_rate_32d: float = Field(47.0, ge=20.0, le=80.0)
    market_avg_rate: float = Field(47.5, ge=20.0, le=80.0)
    shock_bps: int = Field(0, ge=-1000, le=1000)
    is_month_end: int = Field(0, ge=0, le=1)
    is_tax_week: int = Field(0, ge=0, le=1)

class OptimizationRequest(BaseModel):
    market_avg_rate: float = Field(47.5, ge=20.0, le=80.0)
    shock_bps: int = Field(0, ge=-1000, le=1000)
    is_month_end: int = Field(0, ge=0, le=1)
    is_tax_week: int = Field(0, ge=0, le=1)
    min_target_lcr: float = Field(115.0, ge=100.0, le=200.0)

class AuditLogCreateRequest(BaseModel):
    approved_by: str = Field("Hazine_API_Servisi")
    deposit_rate_32d: float
    market_avg_rate: float
    shock_bps: int
    nim_pct: float
    lcr_pct: float
    worst_case_lcr_99_pct: float
    ml_confidence_pct: float
    decision_note: str

@app.get("/health")
def health_check():
    return {
        "status": "active",
        "ml_model_trained": forecaster.is_trained,
        "model_mae_mn_tl": round(forecaster.mae, 2)
    }

@app.get("/ftp/{tenor_days}")
def get_ftp_quote(tenor_days: int, shock_bps: int = 0):
    yield_df = load_table("market_yield_curve")
    return calculate_ftp_rate(yield_df, tenor_days, shock_bps)

@app.post("/simulate")
def run_full_simulation(req: SimulationRequest):
    pos_df = load_table("internal_positions")
    yield_df = load_table("market_yield_curve")

    spread = req.deposit_rate_32d - req.market_avg_rate
    ml_output = forecaster.predict_and_validate(
        policy_rate=48.0 + (req.shock_bps / 100.0),
        spread=spread,
        is_month_end=req.is_month_end,
        is_tax_week=req.is_tax_week
    )
    ml_summary = {k: v for k, v in ml_output.items() if k != "simulated_distribution"}

    alm_output = evaluate_balance_sheet(
        pos_df=pos_df,
        yield_df=yield_df,
        deposit_rate_32d=req.deposit_rate_32d,
        shock_bps=req.shock_bps,
        forecasted_daily_flow=ml_output["validated_forecast_mn_tl"],
        cfar_99_daily_flow=ml_output["cfar_99_daily_mn_tl"]
    )
    alm_output["updated_positions"] = alm_output["updated_positions"].to_dict(orient="records")

    return {
        "ml_liquidity_forecast": ml_summary,
        "alm_decision_report": alm_output
    }

@app.post("/optimize")
def run_rate_optimization(req: OptimizationRequest):
    pos_df = load_table("internal_positions")
    yield_df = load_table("market_yield_curve")
    return optimize_deposit_rate(
        pos_df=pos_df,
        yield_df=yield_df,
        forecaster=forecaster,
        market_avg_rate=req.market_avg_rate,
        shock_bps=req.shock_bps,
        is_month_end=req.is_month_end,
        is_tax_week=req.is_tax_week,
        min_target_lcr=req.min_target_lcr
    )

@app.get("/audit-logs")
def get_audit_logs():
    logs_df = load_table("decision_audit_log")
    return logs_df.to_dict(orient="records")

@app.post("/audit-logs")
def create_audit_log(req: AuditLogCreateRequest):
    insert_audit_log(
        approved_by=req.approved_by,
        deposit_rate_32d=req.deposit_rate_32d,
        market_avg_rate=req.market_avg_rate,
        shock_bps=req.shock_bps,
        nim_pct=req.nim_pct,
        lcr_pct=req.lcr_pct,
        worst_case_lcr_99_pct=req.worst_case_lcr_99_pct,
        ml_confidence_pct=req.ml_confidence_pct,
        decision_note=req.decision_note
    )
    return {"status": "saved"}