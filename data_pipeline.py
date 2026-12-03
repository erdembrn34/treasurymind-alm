import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DB_PATH = "treasurymind.db"

def build_etl_pipeline(force_reset: bool = False):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 1. Piyasa Getiri Eğrisi (Dış Veri Kaynağı - TCMB / BIST)
    cursor.execute("DROP TABLE IF EXISTS market_yield_curve")
    cursor.execute("""
    CREATE TABLE market_yield_curve (
        tenor_days INTEGER PRIMARY KEY,
        tenor_label TEXT NOT NULL,
        benchmark_rate REAL NOT NULL,
        liquidity_spread REAL NOT NULL
    )
    """)

    yield_data = [
        (1, "O/N (Gecelik)", 47.50, 0.25),
        (32, "1 Ay", 48.20, 0.60),
        (90, "3 Ay", 49.00, 1.10),
        (180, "6 Ay", 48.50, 1.65),
        (365, "1 Yıl", 46.80, 2.30),
        (730, "2 Yıl", 43.50, 3.10),
        (1825, "5 Yıl", 38.00, 4.20)
    ]
    cursor.executemany("INSERT INTO market_yield_curve VALUES (?, ?, ?, ?)", yield_data)

    # 2. Banka İç Bilanço Pozisyonları (Kurum İçi Veri Kaynağı)
    cursor.execute("DROP TABLE IF EXISTS internal_positions")
    cursor.execute("""
    CREATE TABLE internal_positions (
        position_id TEXT PRIMARY KEY,
        book_type TEXT NOT NULL,
        segment TEXT NOT NULL,
        product_name TEXT NOT NULL,
        balance_mn_tl REAL NOT NULL,
        contract_rate REAL NOT NULL,
        tenor_days INTEGER NOT NULL,
        repricing_days INTEGER NOT NULL,
        hqla_factor REAL NOT NULL
    )
    """)

    positions = [
        ("POS-101", "Asset", "Hazine", "TCMB Zorunlu Karşılık & Nakit", 22000.0, 42.00, 1, 1, 1.00),
        ("POS-102", "Asset", "Hazine", "TLREF Endeksli Tahvil Portföyü", 28000.0, 49.50, 365, 90, 0.85),
        ("POS-103", "Asset", "Kurumsal", "Rotatif Ticari Krediler", 45000.0, 56.80, 180, 30, 0.15),
        ("POS-104", "Asset", "Kurumsal", "Orta Vadeli Yatırım Kredileri", 30000.0, 52.40, 730, 365, 0.10),
        ("POS-105", "Asset", "Bireysel", "İhtiyaç ve Konut Kredileri", 25000.0, 54.00, 540, 540, 0.05),
        ("POS-201", "Liability", "Bireysel", "Vadesiz TL Mevduat", 26000.0, 0.00, 1, 1, 0.15),
        ("POS-202", "Liability", "Bireysel", "32 Gün Vadeli Bireysel Mevduat", 52000.0, 47.00, 32, 32, 0.25),
        ("POS-203", "Liability", "Kurumsal", "32-90 Gün Vadeli Kurumsal Mevduat", 38000.0, 48.50, 60, 60, 0.40),
        ("POS-204", "Liability", "Hazine", "BIST Repo & Takasbank Fonlaması", 19000.0, 48.00, 7, 7, 0.85),
        ("POS-205", "Liability", "Hazine", "Çekirdek Sermaye (Özkaynak)", 15000.0, 0.00, 1825, 1825, 0.00)
    ]
    cursor.executemany("INSERT INTO internal_positions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", positions)

    # 3. Tarihsel Likidite Akışı (ML Eğitim Verisi - Son 120 Gün)
    cursor.execute("DROP TABLE IF EXISTS historical_liquidity_flows")
    cursor.execute("""
    CREATE TABLE historical_liquidity_flows (
        record_date TEXT PRIMARY KEY,
        policy_rate REAL NOT NULL,
        rate_spread_vs_market REAL NOT NULL,
        is_month_end INTEGER NOT NULL,
        is_tax_week INTEGER NOT NULL,
        net_deposit_flow_mn_tl REAL NOT NULL
    )
    """)

    np.random.seed(42)
    base_date = datetime.now() - timedelta(days=120)
    flow_rows = []
    for i in range(120):
        curr_date = base_date + timedelta(days=i)
        p_rate = 47.5 + (0.5 if i > 60 else 0.0)
        spread = float(np.round(np.random.uniform(-1.5, 2.0), 2))
        month_end = 1 if curr_date.day >= 27 else 0
        tax_week = 1 if 15 <= curr_date.day <= 22 else 0

        net_flow = (
            spread * 320.0
            + month_end * 850.0
            - tax_week * 620.0
            + np.random.normal(0, 140)
        )
        flow_rows.append((
            curr_date.strftime("%Y-%m-%d"),
            p_rate,
            spread,
            month_end,
            tax_week,
            round(float(net_flow), 2)
        ))

    cursor.executemany("INSERT INTO historical_liquidity_flows VALUES (?, ?, ?, ?, ?, ?)", flow_rows)

    # 4. Karar Denetim İzi (Audit Log)
    if force_reset:
        cursor.execute("DROP TABLE IF EXISTS decision_audit_log")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS decision_audit_log (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        approved_by TEXT NOT NULL,
        deposit_rate_32d REAL NOT NULL,
        market_avg_rate REAL NOT NULL,
        shock_bps INTEGER NOT NULL,
        nim_pct REAL NOT NULL,
        lcr_pct REAL NOT NULL,
        worst_case_lcr_99_pct REAL NOT NULL,
        ml_confidence_pct REAL NOT NULL,
        decision_note TEXT
    )
    """)

    conn.commit()
    conn.close()

def load_table(table_name: str) -> pd.DataFrame:
    allowed_tables = {
        "market_yield_curve",
        "internal_positions",
        "historical_liquidity_flows",
        "decision_audit_log"
    }
    if table_name not in allowed_tables:
        raise ValueError(f"Geçersiz tablo adı: {table_name}")

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df

def insert_audit_log(
    approved_by: str,
    deposit_rate_32d: float,
    market_avg_rate: float,
    shock_bps: int,
    nim_pct: float,
    lcr_pct: float,
    worst_case_lcr_99_pct: float,
    ml_confidence_pct: float,
    decision_note: str
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
    INSERT INTO decision_audit_log (
        timestamp, approved_by, deposit_rate_32d, market_avg_rate, shock_bps,
        nim_pct, lcr_pct, worst_case_lcr_99_pct, ml_confidence_pct, decision_note
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        ts, approved_by, deposit_rate_32d, market_avg_rate, shock_bps,
        nim_pct, lcr_pct, worst_case_lcr_99_pct, ml_confidence_pct, decision_note
    ))
    conn.commit()
    conn.close()

if __name__ == "__main__":
    build_etl_pipeline()
    print("ETL veri hatları ve veritabanı başarıyla oluşturuldu.")