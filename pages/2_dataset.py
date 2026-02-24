import pandas as pd
import streamlit as st

from src.common import load_data, FEATURE_COLS, TARGET_COL

st.set_page_config(page_title="Dataset", layout="wide")
st.title("Dataset — Card Transaction Data (fraud classification)")

df = load_data()

st.markdown(
    """
### Описание предметной области
Датасет содержит признаки банковских транзакций и целевую переменную **fraud**:
- **fraud = 1** — мошенническая транзакция  
- **fraud = 0** — нормальная транзакция  

Цель: построить модели классификации, которые по признакам транзакции оценивают вероятность мошенничества.
"""
)

st.divider()
st.subheader("Признаки (features)")

feature_desc = {
    "distance_from_home": "Расстояние от дома клиента до места транзакции.",
    "distance_from_last_transaction": "Расстояние до предыдущей транзакции.",
    "ratio_to_median_purchase_price": "Отношение суммы покупки к типичной (медианной) сумме для клиента.",
    "repeat_retailer": "Повторяется ли продавец/магазин (0/1).",
    "used_chip": "Использовался ли чип карты (0/1).",
    "used_pin_number": "Вводился ли PIN-код (0/1).",
    "online_order": "Является ли покупка онлайн-заказом (0/1).",
}

desc_df = pd.DataFrame(
    [{"feature": c, "description": feature_desc.get(c, "")} for c in FEATURE_COLS]
)
st.table(desc_df)

st.divider()
st.subheader("Структура данных и базовая статистика")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Количество строк", f"{len(df):,}".replace(",", " "))
with c2:
    st.metric("Количество признаков", f"{len(FEATURE_COLS)}")
with c3:
    st.metric("Целевая переменная", TARGET_COL)

with st.expander("Первые строки датасета"):
    st.dataframe(df.head(30), use_container_width=True)

with st.expander("Типы колонок"):
    types = df.dtypes.astype(str).reset_index()
    types.columns = ["column", "dtype"]
    st.dataframe(types, use_container_width=True, hide_index=True)

with st.expander("Описательная статистика (features)"):
    st.dataframe(df[FEATURE_COLS].describe().T, use_container_width=True)

st.divider()
st.subheader("Баланс классов")

vc = df[TARGET_COL].value_counts().rename_axis("fraud").reset_index(name="count")
vc["share"] = (vc["count"] / vc["count"].sum()).round(4)

st.dataframe(vc, use_container_width=True, hide_index=True)

st.markdown(
    """
### Особенности предобработки
В рамках проекта выполнялась базовая предобработка:
- выбор нужных колонок (признаки + целевой столбец);
- приведение значений к числовому типу;
- обработка пропусков (удаление строк с пропусками на этапе загрузки);
- масштабирование признаков (StandardScaler) внутри пайплайнов моделей, где это необходимо.

### EDA (Exploratory Data Analysis)
Предварительный анализ показал наличие асимметричных распределений и выбросов в отдельных признаках,
например **distance_from_home**, что может быть информативно для выявления мошенничества.
"""
)