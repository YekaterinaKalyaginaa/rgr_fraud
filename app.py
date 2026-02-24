from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="RGR — Fraud Dashboard", layout="wide")

st.title("РГР: Дашборд для инференса ML и анализа данных")
st.subheader("Тема: «Разработка Web-приложения (дашборда) для инференса моделей ML и анализа данных»")

col1, col2 = st.columns([1, 2], gap="large")

with col1:
    photo_path = ROOT / "assets" / "photo.jpg"
    if photo_path.exists():
        st.image(str(photo_path), caption="Фото разработчика", use_container_width=True)
    else:
        st.info("Добавьте фото: assets/photo.jpg (цветная фотография).")

with col2:
    st.markdown(
        """
**Разработчик:** _Калягина Екатерина Алексеевна_  
**Группа:** _МО-231_  
**Датасет:** Card Transaction Data (классификация: fraud)

Страницы:
1) О разработчике  
2) О датасете и предобработке  
3) Визуализации (4+ видов)  
4) Инференс (CSV + ручной ввод)
"""
    )

st.divider()
st.markdown(
    """
### Как запустить проект
1) Установить зависимости: `pip install -r requirements.txt`  
2) Обучить модели: `python -m src.train_models`  
3) Запуск: `streamlit run app.py`
"""
)
