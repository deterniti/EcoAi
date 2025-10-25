
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import datetime

sns.set_theme()

st.set_page_config(page_title="EcoAi — Dashboard", layout="wide")

# ---------------------------
# 1. Функції для генерування / отримання даних
# ---------------------------
@st.cache_data
def generate_synthetic_data(start='2023-01-01', end='2024-01-01', freq='H'):
    dates = pd.date_range(start=start, end=end, freq=freq)
    n = len(dates)
    np.random.seed(42)
    trend = np.linspace(15, 25, n)
    seasonal = 5 * np.sin(2 * np.pi * dates.dayofyear / 365) + 3 * np.sin(2 * np.pi * dates.hour / 24)
    noise = np.random.normal(0, 2, n)
    pm25 = trend + seasonal + noise
    pm25 = np.maximum(pm25, 5)
    temperature = 10 + 15 * np.sin(2 * np.pi * dates.dayofyear / 365) + np.random.normal(0, 3, n)
    humidity = 60 + 20 * np.sin(2 * np.pi * dates.hour / 24) + np.random.normal(0, 5, n)
    df = pd.DataFrame({'datetime': dates, 'pm25': pm25, 'temperature': temperature, 'humidity': humidity})
    df.set_index('datetime', inplace=True)
    return df

# ---------------------------
# 2. UI — бокова панель
# ---------------------------
st.sidebar.title("Параметри")
source = st.sidebar.selectbox("Джерело даних", ["Синтетичні дані (тест)", "(API — майбутнє)"])
start_date = st.sidebar.date_input("Початок", value=datetime.date(2023,1,1))
end_date = st.sidebar.date_input("Кінець", value=datetime.date(2023,12,31))
resample = st.sidebar.radio("Інтервал агрегації", ['H', 'D', 'W'], index=0)
show_decomp = st.sidebar.checkbox("Показати декомпозицію", value=True)
forecast_h = st.sidebar.slider("Прогноз (годин)", min_value=24, max_value=24*7, value=24*3, step=24)

# ---------------------------
# 3. Завантаження даних
# ---------------------------
if source.startswith('Синтетич'):
    df = generate_synthetic_data()
else:
    df = generate_synthetic_data()

# обмежуємо датами
df = df.loc[(df.index.date >= start_date) & (df.index.date <= end_date)]
if df.empty:
    st.error("Немає даних для обраного діапазону. Спробуй інший проміжок дат.")
    st.stop()

# агрегація
if resample != 'H':
    df = df.resample(resample).mean()

# ---------------------------
# 4. Верхня панель — ключові показники
# ---------------------------
st.title("🌿 EcoAi — Моніторинг якості повітря")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Середній PM2.5", f"{df['pm25'].mean():.1f} μg/m³")
col2.metric("Максимум PM2.5", f"{df['pm25'].max():.1f} μg/m³")
col3.metric("Середня температура", f"{df['temperature'].mean():.1f} °C")
col4.metric("Середня вологість", f"{df['humidity'].mean():.1f} %")

st.markdown("---")

# ---------------------------
# 5. Головна секція — графіки
# ---------------------------
st.header("Огляд")
fig = px.line(df.reset_index(), x='datetime', y='pm25', title='Динаміка PM2.5', labels={'datetime':'Дата', 'pm25':'PM2.5 (μg/m³)'})
fig.update_traces(line=dict(width=1))

# додати ковзне середнє
window_hours = 24
if resample == 'D':
    window_hours = 7
elif resample == 'W':
    window_hours = 4

df['moving_avg'] = df['pm25'].rolling(window=window_hours).mean()
fig.add_trace(go.Scatter(x=df.index, y=df['moving_avg'], name='Ковзне середнє', line=dict(color='red', width=2)))

st.plotly_chart(fig, use_container_width=True)

# Добова сезонність
st.subheader('Добова сезонність')
hourly = df.groupby(df.index.hour)['pm25'].mean()
fig2 = px.bar(x=hourly.index, y=hourly.values, labels={'x':'Година', 'y':'Середнє PM2.5'}, title='Середній PM2.5 за годинами доби')
st.plotly_chart(fig2, use_container_width=True)

# Кореляція
st.subheader('Кореляція параметрів')
corr = df[['pm25','temperature','humidity']].corr()
fig3 = px.imshow(corr, text_auto=True, title='Матриця кореляції')
st.plotly_chart(fig3, use_container_width=True)

# ---------------------------
# 6. Декомпозиція
# ---------------------------
if show_decomp:
    st.header('Декомпозиція (адитивна)')
    # для декомпозиції потрібен регулярний ряд; використовуємо щонайменше 2 періоди
    try:
        decomp = seasonal_decompose(df['pm25'].dropna(), model='additive', period=24)
        fig_t, ax = plt.subplots(3, 1, figsize=(10,6), constrained_layout=True)
        ax[0].plot(decomp.trend); ax[0].set_title('Тренд')
        ax[1].plot(decomp.seasonal); ax[1].set_title('Сезонність')
        ax[2].plot(decomp.resid); ax[2].set_title('Залишок')
        st.pyplot(fig_t)
    except Exception as e:
        st.warning(f"Не вдалося виконати декомпозицію: {e}")

# ---------------------------
# 7. Прогноз (Holt-Winters)
# ---------------------------
st.header('Прогноз (короткостроковий)')
# беремо останній місяць (або доступний набір якщо менше)
train = df['pm25'].dropna().iloc[-24*30:]
if len(train) < 48:
    st.warning('Надто мало даних для прогнозування. Потрібно щонайменше 48 точок.')
else:
    try:
        model = ExponentialSmoothing(train, seasonal_periods=24, trend='add', seasonal='add')
        fitted = model.fit()
        fhours = forecast_h
        forecast = fitted.forecast(fhours)
        forecast_index = pd.date_range(start=train.index[-1] + pd.Timedelta(hours=1), periods=fhours, freq='H')
        df_fore = pd.Series(forecast.values, index=forecast_index)

        figf = go.Figure()
        figf.add_trace(go.Scatter(x=train.index[-24*7:], y=train.values[-24*7:], name='Історичні (останні 7 днів)'))
        figf.add_trace(go.Scatter(x=df_fore.index, y=df_fore.values, name='Прогноз', line=dict(dash='dash', color='red')))
        figf.update_layout(title='Прогноз PM2.5', xaxis_title='Дата', yaxis_title='PM2.5 (μg/m³)')
        st.plotly_chart(figf, use_container_width=True)

    except Exception as e:
        st.error(f"Помилка моделі прогнозування: {e}")

# ---------------------------
# 8. Статистика та таблиці
# ---------------------------
st.header('Статистика')
st.write(df[['pm25','temperature','humidity']].describe().T)

st.subheader('Таблиця даних (перші 200 рядків)')
st.dataframe(df.head(200))

# ---------------------------
# 9. Експорт
# ---------------------------
st.markdown('---')
col_a, col_b = st.columns(2)
with col_a:
    if st.button('Завантажити дані (CSV)'):
        csv = df.to_csv().encode('utf-8')
        st.download_button('Download CSV', data=csv, file_name='ecoai_data.csv', mime='text/csv')
with col_b:
    st.write('')

st.markdown('**Готово — це дашборд EcoAi.**')