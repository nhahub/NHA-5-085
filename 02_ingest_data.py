import time
import urllib.parse
import pandas as pd
from sqlalchemy import create_engine, text

# ============================================================================
# 1. إعدادات الاتصال بـ MySQL (عدّل الباسورد بس لو ليه باسورد)
# ============================================================================
DB_USER = "root"
DB_PASSWORD = "YOUR_PASSWORD_HERE"  # <-- اكتب باسورد MySQL هنا (أو سيبه "" لو مفيش)
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "telecom_churn_db"

encoded_password = urllib.parse.quote_plus(DB_PASSWORD)
engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{encoded_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}",
    pool_pre_ping=True
)

CHUNK_SIZE = 10000  # مطابق لمتطلبات التقرير لمنع RAM Overflow

def ingest_csv_in_chunks(csv_path: str, table_name: str):
    print(f"\n🚀 Starting chunked ingestion: {csv_path} -> `{table_name}`")
    start_time = time.time()
    total_rows = 0

    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=CHUNK_SIZE), start=1):
        # إدخال الدفعة في MySQL بـ multi-row insert لسرعة عالية
        chunk.to_sql(
            name=table_name,
            con=engine,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=1000
        )
        total_rows += len(chunk)
        print(f"   ✅ Chunk {i} loaded | Cumulative rows: {total_rows:,}")

    elapsed = time.time() - start_time
    print(f"🎉 Finished `{table_name}`: {total_rows:,} rows in {elapsed:.2f} seconds.")

if __name__ == "__main__":
    # تفريغ الجداول أولاً بالترتيب العكسي (Child ثم Parent) لو هتشغل السكربت أكتر من مرة
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM usage_records;"))
        conn.execute(text("DELETE FROM clients;"))

    # الترتيب إلزامي بسبب الـ Foreign Key: Parent أولاً ثم Child
    ingest_csv_in_chunks("Client.csv", "clients")
    ingest_csv_in_chunks("Record.csv", "usage_records")

    # التحقق النهائي من عدد الصفوف داخل MySQL
    with engine.connect() as conn:
        clients_cnt = conn.execute(text("SELECT COUNT(*) FROM clients;")).scalar()
        records_cnt = conn.execute(text("SELECT COUNT(*) FROM usage_records;")).scalar()
        print("\n" + "=" * 55)
        print(f"📊 MySQL Verification -> clients: {clients_cnt:,} | usage_records: {records_cnt:,}")
        print("=" * 55)