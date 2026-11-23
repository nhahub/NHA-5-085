# استخدام نفس نسخة بايثون اللي اتدرب عليها الموديل لمنع أخطاء joblib
FROM python:3.13-slim

# تحديد مجلد العمل داخل الحاوية
WORKDIR /app

# نسخ ملف المكتبات وتثبيتها الأول (للاستفادة من الـ Docker Cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# نسخ ملفات التطبيق والموديل والداتا النظيفة
COPY app.py .
COPY xgb_churn_pipeline.joblib .
COPY ml_churn_master.parquet .

# فتح بورت Streamlit
EXPOSE 8501

# أمر تشغيل التطبيق أوتوماتيك أول ما الحاوية تقوم
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]