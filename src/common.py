from pathlib import Path
import pandas as pd

# Корень проекта
ROOT = Path(__file__).resolve().parents[1]

# Путь к датасету
DATA_PATH = ROOT / "data" / "card_transdata.csv"

# Целевая переменная
TARGET_COL = "fraud"

# Признаки
FEATURE_COLS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]

def load_data():
    """
    Загрузка датасета и базовая очистка.
    """
    df = pd.read_csv(DATA_PATH)

    # Если вдруг есть лишний индекс-столбец
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Оставляем только нужные колонки
    cols = FEATURE_COLS + [TARGET_COL]
    df = df[cols]

    # Приводим к числам
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype(int)

    # Удаляем строки с пропусками
    df = df.dropna().reset_index(drop=True)

    return df
