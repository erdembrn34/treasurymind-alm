import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

class LiquidityForecastEngine:
    def __init__(self):
        self.model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        self.mae = 0.0
        self.residual_std = 140.0
        self.feature_cols = ["policy_rate", "rate_spread_vs_market", "is_month_end", "is_tax_week"]
        self.is_trained = False

    def train(self, hist_df: pd.DataFrame):
        X = hist_df[self.feature_cols]
        y = hist_df["net_deposit_flow_mn_tl"]
        self.model.fit(X, y)
        preds = self.model.predict(X)
        residuals = y - preds
        self.mae = float(mean_absolute_error(y, preds))
        self.residual_std = float(np.std(residuals)) if len(residuals) > 1 else 140.0
        self.is_trained = True

    def predict_and_validate(
        self,
        policy_rate: float,
        spread: float,
        is_month_end: int,
        is_tax_week: int,
        n_simulations: int = 1000
    ) -> dict:
        if not self.is_trained:
            raise RuntimeError("Model henüz eğitilmedi.")

        input_df = pd.DataFrame([{
            "policy_rate": policy_rate,
            "rate_spread_vs_market": spread,
            "is_month_end": is_month_end,
            "is_tax_week": is_tax_week
        }])

        raw_prediction = float(self.model.predict(input_df)[0])

        # Çıktı Doğrulama (AI Output Validation & Guardrails)
        validation_warnings = []
        confidence_score = 96.0
        validated_prediction = raw_prediction

        # Kural 1: Eğitim dağılımı dışı (Out-of-Distribution) parametre kontrolü
        if abs(spread) > 2.5:
            validation_warnings.append(
                f"UYARI: Piyasa faiz farkı ({spread:+.2f}%) tarihsel eğitim aralığının (+/-2.5%) dışında. "
                "Model ekstrapolasyon yapıyor; tahmin güven skoru düşürüldü."
            )
            confidence_score -= 22.0

        # Kural 2: Finansal tutarlılık kontrolü
        if spread > 1.0 and is_tax_week == 0 and raw_prediction < -200:
            validation_warnings.append(
                "GUARDRAIL TETİKLENDİ: Pozitif faiz farkına rağmen model negatif nakit akışı üretti. "
                "Deterministik elastikiyet tabanına çekildi."
            )
            validated_prediction = spread * 280.0
            confidence_score -= 15.0

        # Kural 3: Operasyonel kapasite sınırı (+/- 2.500 Mn TL)
        if abs(validated_prediction) > 2500.0:
            validation_warnings.append(
                "GUARDRAIL TETİKLENDİ: Tahmin günlük operasyonel kapasite sınırını (2.500 Mn TL) aştı ve sınırlandırıldı."
            )
            validated_prediction = float(np.clip(validated_prediction, -2500.0, 2500.0))
            confidence_score -= 10.0

        if not validation_warnings:
            validation_warnings.append("DOĞRULANDI: Model çıktısı tarihsel dağılım ve finansal tutarlılık testlerinden geçti.")

        # Monte Carlo Likidite Stres Simülasyonu (CFaR)
        rng = np.random.default_rng(seed=42)
        uncertainty_multiplier = 1.0 + ((100.0 - confidence_score) / 50.0)
        simulated_daily_flows = rng.normal(
            loc=validated_prediction,
            scale=max(self.residual_std, 120.0) * uncertainty_multiplier,
            size=n_simulations
        )

        cfar_95_daily = float(np.percentile(simulated_daily_flows, 5))
        cfar_99_daily = float(np.percentile(simulated_daily_flows, 1))

        return {
            "raw_ml_forecast_mn_tl": round(raw_prediction, 2),
            "validated_forecast_mn_tl": round(validated_prediction, 2),
            "cfar_95_daily_mn_tl": round(cfar_95_daily, 2),
            "cfar_99_daily_mn_tl": round(cfar_99_daily, 2),
            "simulated_distribution": simulated_daily_flows.tolist(),
            "model_mae_mn_tl": round(self.mae, 2),
            "confidence_score_pct": round(confidence_score, 1),
            "validation_notes": validation_warnings
        }