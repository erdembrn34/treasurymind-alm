import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar

def calculate_ftp_rate(yield_df: pd.DataFrame, target_tenor_days: int, shock_bps: int = 0) -> dict:
    shock_pct = shock_bps / 100.0
    tenors = yield_df["tenor_days"].values
    base_rates = yield_df["benchmark_rate"].values + shock_pct
    liq_spreads = yield_df["liquidity_spread"].values

    interp_base = float(np.interp(target_tenor_days, tenors, base_rates))
    interp_liq = float(np.interp(target_tenor_days, tenors, liq_spreads))
    total_ftp = interp_base + interp_liq

    return {
        "tenor_days": target_tenor_days,
        "base_yield_pct": round(interp_base, 2),
        "liquidity_premium_pct": round(interp_liq, 2),
        "final_ftp_rate_pct": round(total_ftp, 2)
    }

def _compute_lcr_only(pos_df: pd.DataFrame, daily_flow: float) -> float:
    df = pos_df.copy()
    monthly_flow_impact = daily_flow * 12.0

    dep_idx = df[df["position_id"] == "POS-202"].index[0]
    df.loc[dep_idx, "balance_mn_tl"] = max(10000.0, df.loc[dep_idx, "balance_mn_tl"] + monthly_flow_impact)

    cash_idx = df[df["position_id"] == "POS-101"].index[0]
    df.loc[cash_idx, "balance_mn_tl"] = max(2000.0, df.loc[cash_idx, "balance_mn_tl"] + monthly_flow_impact)

    assets = df[df["book_type"] == "Asset"]
    liabs = df[df["book_type"] == "Liability"]

    hqla = (assets["balance_mn_tl"] * assets["hqla_factor"]).sum()
    net_outflows = (liabs["balance_mn_tl"] * liabs["hqla_factor"]).sum()
    return float((hqla / net_outflows) * 100.0)

def evaluate_balance_sheet(
    pos_df: pd.DataFrame,
    yield_df: pd.DataFrame,
    deposit_rate_32d: float,
    shock_bps: int,
    forecasted_daily_flow: float,
    cfar_99_daily_flow: float = None
) -> dict:
    df = pos_df.copy()
    shock_pct = shock_bps / 100.0
    monthly_flow_impact = forecasted_daily_flow * 12.0

    dep_idx = df[df["position_id"] == "POS-202"].index[0]
    df.loc[dep_idx, "contract_rate"] = deposit_rate_32d
    df.loc[dep_idx, "balance_mn_tl"] = max(10000.0, df.loc[dep_idx, "balance_mn_tl"] + monthly_flow_impact)

    cash_idx = df[df["position_id"] == "POS-101"].index[0]
    df.loc[cash_idx, "balance_mn_tl"] = max(2000.0, df.loc[cash_idx, "balance_mn_tl"] + monthly_flow_impact)

    reprice_mask = df["repricing_days"] <= 90
    df.loc[reprice_mask & (df["contract_rate"] > 0), "contract_rate"] += shock_pct

    assets = df[df["book_type"] == "Asset"]
    liabs = df[df["book_type"] == "Liability"]

    total_assets = assets["balance_mn_tl"].sum()
    total_liabs = liabs["balance_mn_tl"].sum()

    interest_income = (assets["balance_mn_tl"] * (assets["contract_rate"] / 100.0)).sum()
    interest_expense = (liabs["balance_mn_tl"] * (liabs["contract_rate"] / 100.0)).sum()
    nii = interest_income - interest_expense
    nim = (nii / total_assets) * 100.0

    hqla = (assets["balance_mn_tl"] * assets["hqla_factor"]).sum()
    net_outflows = (liabs["balance_mn_tl"] * liabs["hqla_factor"]).sum()
    lcr = (hqla / net_outflows) * 100.0

    if cfar_99_daily_flow is not None:
        worst_case_lcr_99 = _compute_lcr_only(pos_df, cfar_99_daily_flow)
    else:
        worst_case_lcr_99 = lcr

    asset_reprice_days = (assets["balance_mn_tl"] * assets["repricing_days"]).sum() / total_assets
    liab_reprice_days = (liabs["balance_mn_tl"] * liabs["repricing_days"]).sum() / total_liabs
    repricing_gap = asset_reprice_days - liab_reprice_days

    ftp_32d = calculate_ftp_rate(yield_df, 32, shock_bps)
    ftp_365d = calculate_ftp_rate(yield_df, 365, shock_bps)

    actions = []
    risk_level = "DÜŞÜK (OPTIMAL)"

    if lcr < 100.0 or worst_case_lcr_99 < 100.0:
        risk_level = "YÜKSEK (YASAL SINIR İHLALİ)"
        actions.append(
            f"Beklenen LCR %{lcr:.1f}, %99 Stres Senaryosu LCR %{worst_case_lcr_99:.1f}. "
            f"Stres altında yasal sınır (%100) riski mevcut; 32G mevduat faizini FTP tabanı olan %{ftp_32d['final_ftp_rate_pct']:.2f} üzerine çekin."
        )
    elif lcr < 115.0:
        risk_level = "ORTA (TAMPON DARALMASI)"
        actions.append(f"LCR %{lcr:.1f} ile iç tampon (%115) altında. Kurumsal mevduat yenileme oranlarını yakından izleyin.")

    if nim < 4.0:
        risk_level = "YÜKSEK (MARJ ERİMESİ)" if "YÜKSEK" not in risk_level else risk_level
        actions.append(
            f"NIM %{nim:.2f} seviyesine düştü. Ticari kredi fiyatlamasında 1 yıl vadeli FTP oranını "
            f"(%{ftp_365d['final_ftp_rate_pct']:.2f}) minimum maliyet eşiği olarak uygulayın."
        )

    if repricing_gap > 140 and shock_bps > 0:
        actions.append(f"Yeniden fiyatlama vade farkı {repricing_gap:.0f} gün. Faiz artış ortamında sabit getirili uzun vadeli kredi tahsisini sınırlayın.")

    if not actions:
        actions.append(
            f"Bilanço dengesi sağlıklı. 32G iç kaynak maliyeti (FTP) %{ftp_32d['final_ftp_rate_pct']:.2f}, "
            f"1Y kredi taban maliyeti %{ftp_365d['final_ftp_rate_pct']:.2f} olarak uygulanabilir."
        )

    return {
        "updated_positions": df,
        "total_assets_mn_tl": round(float(total_assets), 1),
        "nii_mn_tl": round(float(nii), 1),
        "nim_pct": round(float(nim), 2),
        "lcr_pct": round(float(lcr), 1),
        "worst_case_lcr_99_pct": round(float(worst_case_lcr_99), 1),
        "repricing_gap_days": round(float(repricing_gap), 0),
        "ftp_32d": ftp_32d,
        "ftp_365d": ftp_365d,
        "risk_level": risk_level,
        "recommended_actions": actions
    }

def optimize_deposit_rate(
    pos_df: pd.DataFrame,
    yield_df: pd.DataFrame,
    forecaster,
    market_avg_rate: float,
    shock_bps: int,
    is_month_end: int,
    is_tax_week: int,
    min_target_lcr: float = 115.0
) -> dict:
    policy_rate = 48.0 + (shock_bps / 100.0)

    def objective(candidate_rate: float) -> float:
        spread = candidate_rate - market_avg_rate
        ml_out = forecaster.predict_and_validate(policy_rate, spread, is_month_end, is_tax_week, n_simulations=200)
        res = evaluate_balance_sheet(
            pos_df, yield_df, candidate_rate, shock_bps,
            ml_out["validated_forecast_mn_tl"], ml_out["cfar_99_daily_mn_tl"]
        )
        lcr_penalty = 0.0
        if res["lcr_pct"] < min_target_lcr:
            lcr_penalty += (min_target_lcr - res["lcr_pct"]) * 5.0
        if res["worst_case_lcr_99_pct"] < 100.0:
            lcr_penalty += (100.0 - res["worst_case_lcr_99_pct"]) * 10.0

        return -res["nim_pct"] + lcr_penalty

    opt_result = minimize_scalar(objective, bounds=(38.0, 58.0), method="bounded")
    best_rate = round(float(opt_result.x), 2)

    spread = best_rate - market_avg_rate
    final_ml = forecaster.predict_and_validate(policy_rate, spread, is_month_end, is_tax_week, n_simulations=1000)
    final_alm = evaluate_balance_sheet(
        pos_df, yield_df, best_rate, shock_bps,
        final_ml["validated_forecast_mn_tl"], final_ml["cfar_99_daily_mn_tl"]
    )

    return {
        "optimal_deposit_rate_32d": best_rate,
        "achieved_nim_pct": final_alm["nim_pct"],
        "achieved_lcr_pct": final_alm["lcr_pct"],
        "achieved_worst_case_lcr_99_pct": final_alm["worst_case_lcr_99_pct"],
        "expected_daily_flow_mn_tl": final_ml["validated_forecast_mn_tl"]
    }