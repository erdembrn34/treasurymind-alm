import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from data_pipeline import build_etl_pipeline, load_table, insert_audit_log
from ml_forecaster import LiquidityForecastEngine
from ftp_engine import evaluate_balance_sheet, calculate_ftp_rate, optimize_deposit_rate

st.set_page_config(page_title="TreasuryMind ALM & FTP Enterprise", layout="wide")

@st.cache_resource
def initialize_system():
    build_etl_pipeline(force_reset=False)
    hist_df = load_table("historical_liquidity_flows")
    engine = LiquidityForecastEngine()
    engine.train(hist_df)
    return engine

forecaster = initialize_system()
pos_df = load_table("internal_positions")
yield_df = load_table("market_yield_curve")
hist_df = load_table("historical_liquidity_flows")

st.title("TreasuryMind ALM — Akıllı Bilanço Yönetimi & FTP Karar Platformu")
st.caption("Monte Carlo CFaR Likidite Stres Testi | Scipy Optimal Fiyat Çözücü | Denetim İzi (Audit Log)")

# Yan Panel Kontrolleri
st.sidebar.header("Hazine Masası Senaryo Kontrolleri")
mkt_rate = st.sidebar.slider("Rakip Bankalar Ortalama Faizi (%)", 35.0, 60.0, 47.5, 0.25)
shock_bps = st.sidebar.select_slider("Piyasa Faiz Şoku (Baz Puan)", [-500, -250, -100, 0, 100, 250, 500], value=0)

st.sidebar.subheader("Takvimsel Likidite Faktörleri")
is_month_end = 1 if st.sidebar.checkbox("Ay Sonu Bilanço Dönemi") else 0
is_tax_week = 1 if st.sidebar.checkbox("Kurumlar / KDV Vergi Haftası") else 0

st.sidebar.divider()
st.sidebar.subheader("Otomatik Fiyatlama Optimizasyonu")
target_lcr = st.sidebar.slider("Minimum Hedef LCR Sınırı (%)", 105.0, 140.0, 115.0, 1.0)

if "selected_dep_rate" not in st.session_state:
    st.session_state.selected_dep_rate = 47.0

if st.sidebar.button("Optimal Mevduat Faizini Hesapla (Solver)", type="primary"):
    opt_res = optimize_deposit_rate(
        pos_df, yield_df, forecaster, mkt_rate, shock_bps, is_month_end, is_tax_week, target_lcr
    )
    st.session_state.selected_dep_rate = opt_res["optimal_deposit_rate_32d"]
    st.sidebar.success(
        f"Optimal Faiz: %{opt_res['optimal_deposit_rate_32d']:.2f} "
        f"(Beklenen NIM: %{opt_res['achieved_nim_pct']:.2f} | LCR: %{opt_res['achieved_lcr_pct']:.1f})"
    )

dep_rate = st.sidebar.slider(
    "32 Günlük TL Mevduat Teklif Faizi (%)",
    min_value=35.0,
    max_value=60.0,
    value=float(st.session_state.selected_dep_rate),
    step=0.05
)
st.session_state.selected_dep_rate = dep_rate

# Hesaplamaları Çalıştır
spread = dep_rate - mkt_rate
ml_res = forecaster.predict_and_validate(48.0 + shock_bps / 100.0, spread, is_month_end, is_tax_week)
base_res = evaluate_balance_sheet(pos_df, yield_df, 47.0, 0, 0.0)
sim_res = evaluate_balance_sheet(
    pos_df, yield_df, dep_rate, shock_bps,
    ml_res["validated_forecast_mn_tl"], ml_res["cfar_99_daily_mn_tl"]
)

# Üst KPI Şeridi
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Net Faiz Marjı (NIM)", f"%{sim_res['nim_pct']:.2f}", f"{sim_res['nim_pct'] - base_res['nim_pct']:+.2f}%")
k2.metric("Beklenen LCR", f"%{sim_res['lcr_pct']:.1f}", f"{sim_res['lcr_pct'] - base_res['lcr_pct']:+.1f}%")
k3.metric("%99 Stres LCR (CFaR)", f"%{sim_res['worst_case_lcr_99_pct']:.1f}")
k4.metric("32G İç Maliyet (FTP)", f"%{sim_res['ftp_32d']['final_ftp_rate_pct']:.2f}")
k5.metric("ML Günlük Nakit Akışı", f"{ml_res['validated_forecast_mn_tl']:+,.0f} Mn TL")

# 4 Sekmeli Yapı
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Bilanço & Karar Onayı",
    "2. Getiri Eğrisi & FTP Matrisi",
    "3. Monte Carlo CFaR & AI Guardrails",
    "4. Denetim Kayıtları (Audit Log)"
])

with tab1:
    st.subheader(f"Hazine Karar Destek Raporu — Risk Durumu: {sim_res['risk_level']}")
    for act in sim_res["recommended_actions"]:
        if "YÜKSEK" in sim_res["risk_level"]:
            st.error(act)
        elif "ORTA" in sim_res["risk_level"]:
            st.warning(act)
        else:
            st.success(act)

    with st.expander("Bu Fiyatlama Kararını Onayla ve Denetim Kaydına (Audit Log) İşle", expanded=True):
        c_user, c_note, c_btn = st.columns([1, 2, 1])
        approver = c_user.text_input("Onaylayan Uzman / Yönetici", value="Hazine_ALM_Masasi")
        note = c_note.text_input("Karar Gerekçesi", value=f"32G Mevduat %{dep_rate:.2f} fiyatlaması onaylandı.")
        if c_btn.button("Kararı Onayla ve Kaydet"):
            insert_audit_log(
                approved_by=approver,
                deposit_rate_32d=dep_rate,
                market_avg_rate=mkt_rate,
                shock_bps=shock_bps,
                nim_pct=sim_res["nim_pct"],
                lcr_pct=sim_res["lcr_pct"],
                worst_case_lcr_99_pct=sim_res["worst_case_lcr_99_pct"],
                ml_confidence_pct=ml_res["confidence_score_pct"],
                decision_note=note
            )
            st.success("Karar zaman damgasıyla veritabanına kaydedildi.")

    c1, c2 = st.columns(2)
    upd_df = sim_res["updated_positions"]

    with c1:
        st.markdown("**Segment ve Ürün Bazlı Bilanço Yapısı (Milyon TL)**")
        fig1 = px.bar(upd_df, x="book_type", y="balance_mn_tl", color="product_name", barmode="stack")
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        st.markdown("**Yeniden Fiyatlama Vadesi vs. Sözleşme Faizi**")
        fig2 = px.scatter(
            upd_df[upd_df["contract_rate"] > 0],
            x="repricing_days", y="contract_rate", size="balance_mn_tl",
            color="segment", hover_name="product_name"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(upd_df, use_container_width=True)

with tab2:
    st.subheader("Piyasa Getiri Eğrisi ve Banka İç FTP Eğrisi")
    tenors_grid = [1, 32, 90, 180, 365, 730, 1825]
    ftp_rows = [calculate_ftp_rate(yield_df, t, shock_bps) for t in tenors_grid]
    ftp_curve_df = pd.DataFrame(ftp_rows)

    fig_curve = go.Figure()
    fig_curve.add_trace(go.Scatter(
        x=ftp_curve_df["tenor_days"], y=ftp_curve_df["base_yield_pct"],
        mode="lines+markers", name="Piyasa Gösterge Getiri Eğrisi (%)"
    ))
    fig_curve.add_trace(go.Scatter(
        x=ftp_curve_df["tenor_days"], y=ftp_curve_df["final_ftp_rate_pct"],
        mode="lines+markers", name="Banka İç FTP Oranı (Getiri + Likidite Primi)"
    ))
    fig_curve.update_layout(xaxis_title="Vade (Gün)", yaxis_title="Yıllık Oran (%)")
    st.plotly_chart(fig_curve, use_container_width=True)
    st.dataframe(ftp_curve_df, use_container_width=True)

with tab3:
    st.subheader("Monte Carlo Likidite Stres Dağılımı (1.000 Senaryo) ve Guardrail Denetimi")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Doğrulanmış Beklenen Akış", f"{ml_res['validated_forecast_mn_tl']:+,.0f} Mn TL")
    m2.metric("%95 CFaR (Günlük En Kötü)", f"{ml_res['cfar_95_daily_mn_tl']:+,.0f} Mn TL")
    m3.metric("%99 CFaR (Uç Stres Akışı)", f"{ml_res['cfar_99_daily_mn_tl']:+,.0f} Mn TL")
    m4.metric("Model Güven Skoru", f"%{ml_res['confidence_score_pct']:.1f}")

    for note in ml_res["validation_notes"]:
        if "GUARDRAIL" in note or "UYARI" in note:
            st.warning(note)
        else:
            st.info(note)

    sim_series = pd.Series(ml_res["simulated_distribution"], name="Günlük Net Nakit Akışı (Mn TL)")
    fig_mc = px.histogram(
        sim_series, nbins=40,
        title="Günlük Net Mevduat Akışı Olasılık Dağılımı (Monte Carlo CFaR)",
        labels={"value": "Günlük Net Akış (Mn TL)", "count": "Senaryo Sayısı"}
    )
    fig_mc.add_vline(x=ml_res["cfar_95_daily_mn_tl"], line_dash="dash", line_color="orange", annotation_text="%95 CFaR")
    fig_mc.add_vline(x=ml_res["cfar_99_daily_mn_tl"], line_dash="dash", line_color="red", annotation_text="%99 CFaR")
    st.plotly_chart(fig_mc, use_container_width=True)

    st.markdown("**Son 120 Günlük Tarihsel Likidite Akışı ve Faiz Farkı İlişkisi**")
    fig_hist = px.scatter(
        hist_df, x="rate_spread_vs_market", y="net_deposit_flow_mn_tl",
        color="is_month_end", trendline="ols",
        labels={"rate_spread_vs_market": "Piyasaya Göre Faiz Farkı (%)", "net_deposit_flow_mn_tl": "Günlük Net Mevduat Akışı (Mn TL)"}
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with tab4:
    st.subheader("Hazine Fiyatlama Karar Geçmişi (Audit Log)")
    audit_df = load_table("decision_audit_log")
    if audit_df.empty:
        st.info("Henüz onaylanmış bir fiyatlama kararı bulunmuyor. 1. sekmeden karar onaylayabilirsiniz.")
    else:
        st.dataframe(audit_df.sort_values(by="log_id", ascending=False), use_container_width=True)
        csv_data = audit_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Denetim Kayıtlarını CSV Olarak İndir",
            data=csv_data,
            file_name="treasury_alm_audit_log.csv",
            mime="text/csv"
        )