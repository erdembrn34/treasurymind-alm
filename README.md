# TreasuryMind ALM — Akıllı Bilanço Yönetimi (ALM) & Fon Transfer Fiyatlaması (FTP) Platformu

**TreasuryMind ALM**, banka Hazine ve Bilanço Yönetimi (Asset & Liability Management) birimleri için geliştirilmiş; kurum içi bilanço pozisyonlarını dış piyasa getiri eğrisi verileriyle birleştiren, makine öğrenmesi tabanlı likidite tahmini, Monte Carlo stres testi (CFaR) ve matematiksel faiz optimizasyonu sunan uçtan uca bir karar destek sistemidir.

Harici ücretli LLM/API anahtarlarına bağımlı kalmadan, bankacılık veri gizliliği standartlarına uygun olarak tamamen yerel (on-premise) ortamda çalışacak şekilde tasarlanmıştır.

---

## Temel Özellikler ve İş Değeri

* **İç ve Dış Veri Entegrasyonu (ETL):** Bankanın aktif/pasif bilanço pozisyonlarını, piyasa getiri eğrisini (Yield Curve) ve 120 günlük tarihsel nakit akışı hareketlerini ilişkisel SQLite veritabanı üzerinde yönetir.
* **Fon Transfer Fiyatlaması (FTP) Motoru:** Piyasa gösterge getiri eğrisi üzerinden lineer interpolasyon yaparak vadeye özel baz faizi ve likidite primini birleştirir; şubeler ve iş birimleri için iç kaynak maliyetini (FTP) hesaplar.
* **Doğrulanmış Makine Öğrenmesi & Guardrails:** Gradient Boosting Regressor modeli ile günlük net mevduat giriş/çıkışını tahmin eder. **Out-of-Distribution (OOD)** güvenlik kalkanı sayesinde model eğitim dağılımı dışına çıktığında veya finansal mantığa aykırı bir çıktı ürettiğinde otomatik devreye girerek tahmini sınırlandırır ve güven skorunu günceller.
* **Monte Carlo Likidite Stres Testi (CFaR):** 1.000 senaryoluk olasılık simülasyonu ile %95 ve %99 güven aralığındaki en kötü günlük likidite çıkışını (Cash-Flow-at-Risk) ve stres altındaki Likidite Karşılama Oranını (Worst-Case LCR) hesaplar.
* **Matematiksel Fiyatlama Optimizasyonu (Solver):** `scipy.optimize` kullanarak belirlenen minimum LCR ve likidite tamponu kısıtlarını bozmadan Net Faiz Marjını (NIM) maksimize eden en düşük maliyetli 32 günlük mevduat faiz oranını bulur.
* **Denetim İzi (Audit Log):** Onaylanan tüm fiyatlama kararlarını kullanıcı bilgisi, zaman damgası, NIM/LCR metrikleri ve model güven skoruyla birlikte veritabanına kaydeder ve CSV olarak dışa aktarır.

---

## Sistem Mimarisi

```text
+-----------------------------------------------------------------------+
|                     Karar Destek Arayüzü (Streamlit)                  |
|  [Bilanço & Onay]  [Getiri Eğrisi & FTP]  [CFaR & Guardrails]  [Log]  |
+-----------------------------------+-----------------------------------+
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
+-----------------------------------+   +-------------------------------+
|     REST API Katmanı (FastAPI)    |   |  Finansal & Optimizasyon Mot. |
|  /simulate  /optimize  /ftp/{t}   |   |  (FTP, NIM, LCR, Scipy Solver)|
+-----------------+-----------------+   +---------------+---------------+
                  |                                     |
                  +------------------+------------------+
                                     |
                                     v
             +-----------------------------------------------+
             |   ML Likidite Tahmin & Guardrail Motoru       |
             |   (Gradient Boosting + Monte Carlo 1000x)     |
             +-----------------------+-----------------------+
                                     |
                                     v
             +-----------------------------------------------+
             |       Veri & Denetim Katmanı (SQLite ETL)     |
             |  internal_positions | market_yield_curve      |
             |  historical_flows   | decision_audit_log      |
             +-----------------------------------------------+
```

---

## Proje Dosya Yapısı

```text
treasurymind-alm/
├── data_pipeline.py          # Kurum içi/dışı veri hatları (ETL) ve Audit Log veritabanı işlemleri
├── ml_forecaster.py          # Gradient Boosting likidite tahmin modeli, Guardrails ve Monte Carlo CFaR
├── ftp_engine.py             # Getiri eğrisi interpolasyonu, NIM/LCR hesaplaması ve Scipy Optimizer
├── backend_api.py            # FastAPI tabanlı REST servisleri ve Pydantic veri doğrulama şemaları
├── dashboard.py              # 4 sekmeli interaktif Hazine karar destek web arayüzü
├── tests/
│   ├── __init__.py
│   └── test_alm_engine.py    # Finansal kurallar, guardrail ve API uç noktaları için Pytest testleri
├── Dockerfile                # Uygulama konteyner tanımı
├── docker-compose.yml        # Backend API ve Dashboard servislerinin çoklu konteyner orkestrasyonu
├── requirements.txt          # Sabitlenmiş Python kütüphane bağımlılıkları
└── README.md                 # Proje dokümantasyonu
```

---

## Kurulum ve Çalıştırma

### Seçenek 1: Docker Compose ile Tek Komutta Çalıştırma (Önerilen)

```bash
docker-compose up --build
```

Servisler başladıktan sonra tarayıcınızdan erişebilirsiniz:
* **Hazine Karar Destek Arayüzü:** `http://localhost:8501`
* **REST API Dokümantasyonu (Swagger UI):** `http://localhost:8000/docs`

### Seçenek 2: Yerel Python Ortamında Çalıştırma

1. Sanal ortam oluşturun ve bağımlılıkları yükleyin:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows için: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Otomatik birim testlerini çalıştırarak finansal motoru ve API uç noktalarını doğrulayın:
   ```bash
   pytest -v
   ```

3. Birinci terminalde FastAPI arka plan servisini başlatın:
   ```bash
   uvicorn backend_api:app --reload
   ```

4. İkinci terminalde Streamlit karar destek arayüzünü başlatın:
   ```bash
   streamlit run dashboard.py
   ```

---

## REST API Uç Noktaları (Endpoints)

| Metot | Uç Nokta | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/health` | Servis sağlık durumunu ve eğitilen ML modelinin hata payını (MAE) döner. |
| `GET` | `/ftp/{tenor_days}` | Girilen vade (gün) ve faiz şoku için iç kaynak maliyetini (FTP) hesaplar. |
| `POST` | `/simulate` | Verilen mevduat faizi ve piyasa şoku senaryosu için tam bilanço ve CFaR raporu üretir. |
| `POST` | `/optimize` | Minimum LCR kısıtı altında Net Faiz Marjını maksimize eden optimal faizi hesaplar. |
| `GET` | `/audit-logs` | Veritabanına kaydedilmiş tüm onaylı Hazine fiyatlama kararlarını listeler. |
| `POST` | `/audit-logs` | Yeni bir fiyatlama kararını denetim kaydına işler. |

---

## Teknoloji Yığını

* **Veri İşleme & Veritabanı:** Python 3.11, Pandas, NumPy, SQLite
* **Makine Öğrenmesi & Optimizasyon:** Scikit-Learn (Gradient Boosting), SciPy (Bounded Scalar Optimization), Monte Carlo Simulation
* **Backend & API:** FastAPI, Uvicorn, Pydantic
* **Arayüz & Görselleştirme:** Streamlit, Plotly
* **Test & DevOps:** Pytest, Docker, Docker Compose