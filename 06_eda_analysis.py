import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # لحفظ الصور بسرعة من غير ما يفتح نوافذ تعطل الكود
import matplotlib.pyplot as plt
import seaborn as sns

# إنشاء فولدر لحفظ رسومات الـ EDA للبرزنتيشن
os.makedirs("eda_charts", exist_ok=True)
sns.set_theme(style="whitegrid")

print("📂 Loading ml_churn_master.parquet ...")
df = pd.read_parquet("ml_churn_master.parquet")
print(f"✅ Loaded shape: {df.shape}")

# ============================================================================
# 1. فحص سريع للأعمدة قبل بناء الـ ML Pipeline
# ============================================================================
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

print(f"\n🔢 Numeric columns ({len(num_cols)}) | 🔤 Categorical columns ({len(cat_cols)})")

num_nulls = df[num_cols].isnull().sum()
num_nulls = num_nulls[num_nulls > 0].sort_values(ascending=False)
print("\n⚠️ Numeric columns still having NULLs (will be imputed inside ML Pipeline):")
print(num_nulls.head(15))

print("\n🏷️ Categorical columns & unique value counts (Cardinality):")
for col in cat_cols:
    print(f"   - {col}: {df[col].nunique()} unique values")

# ============================================================================
# 2. رسمة 1: توزيع الهدف (Class Balance Check)
# ============================================================================
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df, x="churn", hue="churn", palette=["#2ecc71", "#e74c3c"], legend=False)
plt.title("Target Variable Distribution (Retained vs Churned)", fontsize=13, fontweight="bold")
plt.xticks([0, 1], ["Retained (0)", "Churned (1)"])
plt.ylabel("Number of Customers")
for p in ax.patches:
    pct = f"{p.get_height() / len(df) * 100:.2f}%"
    ax.annotate(f"{int(p.get_height()):,}\n({pct})",
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("eda_charts/01_churn_distribution.png", dpi=150)
plt.close()

# ============================================================================
# 3. رسمة 2: معدل الـ Churn حسب عمر الجهاز (إثبات استراتيجية eqpdays > 365)
# ============================================================================
tier_order = ["0-90 Days (New)", "91-365 Days (Mid)", "366-730 Days (Aging)", "730+ Days (Legacy)"]
tier_churn = df.groupby("device_tenure_tier")["churn"].mean().reindex(tier_order) * 100

plt.figure(figsize=(8, 4.5))
ax = sns.barplot(x=tier_churn.index, y=tier_churn.values, hue=tier_churn.index, palette="YlOrRd", legend=False)
plt.title("Churn Rate (%) by Device Age Tier (eqpdays)", fontsize=13, fontweight="bold")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Device Tenure Tier")
plt.ylim(0, 70)
for i, v in enumerate(tier_churn.values):
    ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("eda_charts/02_churn_by_device_age.png", dpi=150)
plt.close()

# ============================================================================
# 4. رسمة 3: Histograms لأهم 4 متغيرات سلوكية مقارنة بالـ Churn
# ============================================================================
key_features = ["eqpdays_clean", "rev_Mean", "mou_Mean", "change_mou"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, feat in zip(axes.flatten(), key_features):
    # قص الـ Outliers المتطرفة جداً (1% و 99%) للعرض البصري الواضح فقط
    low, high = df[feat].quantile([0.01, 0.99])
    subset = df[(df[feat] >= low) & (df[feat] <= high)]
    sns.histplot(data=subset, x=feat, hue="churn", bins=35, kde=True,
                 palette={0: "#2ecc71", 1: "#e74c3c"}, alpha=0.45, ax=ax)
    ax.set_title(f"Distribution of {feat} by Churn", fontweight="bold")
plt.tight_layout()
plt.savefig("eda_charts/03_key_features_histograms.png", dpi=150)
plt.close()

# ============================================================================
# 5. رسمة 4: أقوى 15 متغير رقمي ارتباطاً بالـ Churn (Correlation)
# ============================================================================
corr = df[num_cols].drop(columns=["Customer_ID"], errors="ignore").corr()["churn"].drop("churn")
top_corr = corr.reindex(corr.abs().sort_values(ascending=False).head(15).index)

plt.figure(figsize=(9, 6))
colors = ["#e74c3c" if v > 0 else "#3498db" for v in top_corr.values]
sns.barplot(x=top_corr.values, y=top_corr.index, hue=top_corr.index, palette=colors, legend=False)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Top 15 Numeric Features Correlated with Churn", fontsize=13, fontweight="bold")
plt.xlabel("Pearson Correlation with Churn")
plt.tight_layout()
plt.savefig("eda_charts/04_top_churn_correlations.png", dpi=150)
plt.close()

print("\n🎉 EDA Complete! 4 charts saved inside `eda_charts/` folder.")