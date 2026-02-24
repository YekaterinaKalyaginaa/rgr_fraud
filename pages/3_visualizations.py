import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from src.common import load_data, FEATURE_COLS, TARGET_COL

st.set_page_config(page_title="Visualizations", layout="wide")
st.title("Visualizations — EDA for Fraud dataset")

df = load_data()

st.caption(f"Rows: {len(df):,} | Columns: {df.shape[1]}")

# Мини-контроль: показать несколько строк
with st.expander("Show raw data (head)"):
    st.dataframe(df.head(30), use_container_width=True)

st.divider()
st.subheader("1) Distribution: distance_from_home (histogram)")

fig1, ax1 = plt.subplots()
sns.histplot(df["distance_from_home"], bins=50, ax=ax1)
ax1.set_xlabel("distance_from_home")
ax1.set_ylabel("count")
st.pyplot(fig1)

st.divider()
st.subheader("2) Boxplot: ratio_to_median_purchase_price by fraud class")

fig2, ax2 = plt.subplots()
sns.boxplot(data=df, x=TARGET_COL, y="ratio_to_median_purchase_price", ax=ax2)
ax2.set_xlabel("fraud (0 = no, 1 = yes)")
ax2.set_ylabel("ratio_to_median_purchase_price")
st.pyplot(fig2)

st.divider()
st.subheader("3) Correlation heatmap (features only)")

corr = df[FEATURE_COLS].corr()

fig3, ax3 = plt.subplots(figsize=(8, 5))
sns.heatmap(corr, annot=True, fmt=".2f", ax=ax3)
st.pyplot(fig3)

st.divider()
st.subheader("4) Scatter: distance_from_home vs ratio_to_median_purchase_price (colored by fraud)")

fig4, ax4 = plt.subplots()
sns.scatterplot(
    data=df.sample(min(5000, len(df)), random_state=42),
    x="distance_from_home",
    y="ratio_to_median_purchase_price",
    hue=TARGET_COL,
    alpha=0.6,
    ax=ax4,
)
ax4.set_xlabel("distance_from_home")
ax4.set_ylabel("ratio_to_median_purchase_price")
st.pyplot(fig4)