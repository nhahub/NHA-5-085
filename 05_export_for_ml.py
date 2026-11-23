import time
import urllib.parse
import pandas as pd
from sqlalchemy import create_engine

DB_USER = "root"
DB_PASSWORD = "YOUR_PASSWORD_HERE"  # <-- حط باسورد MySQL بتاعك هنا
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "telecom_churn_db"

encoded_password = urllib.parse.quote_plus(DB_PASSWORD)
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{encoded_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

CHUNK_SIZE = 10000

def export_clean_view():
    print("🚀 Reading `vw_ml_churn_master` from MySQL in chunks of 10,000...")
    start = time.time()
    chunks = []

    query = "SELECT * FROM vw_ml_churn_master;"
    for i, chunk in enumerate(pd.read_sql(query, con=engine, chunksize=CHUNK_SIZE), start=1):
        # Downcast float64 -> float32 لتقليل استهلاك الرامات لتيم الـ ML
        float_cols = chunk.select_dtypes(include=["float64"]).columns
        chunk[float_cols] = chunk[float_cols].astype("float32")
        chunks.append(chunk)
        print(f"   ✅ Fetched chunk {i} ({len(chunk):,} rows)")

    df_final = pd.concat(chunks, ignore_index=True)

    # حفظ النسختين: Parquet (الأفضل لـ Colab/ML) و CSV (للي حابب يفتحه بسرعة)
    df_final.to_parquet("ml_churn_master.parquet", index=False)
    df_final.to_csv("ml_churn_master.csv", index=False)

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"🎉 Export completed in {elapsed:.2f}s | Shape: {df_final.shape}")
    print("📦 Deliverables ready: ml_churn_master.parquet & ml_churn_master.csv")
    print("=" * 60)

if __name__ == "__main__":
    export_clean_view()