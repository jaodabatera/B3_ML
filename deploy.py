# %%
import joblib
import pandas as pd
import yfinance as yf
from src.features import calc_MMA, calc_RV, date_to_columns

# %%
ativo = 'ITUB4.SA'
model_name = f'models/model_prepared_{ativo}-2026-12-22.joblib'
model = joblib.load(model_name)

# %%
# Baixa os últimos 4 meses (garante folga para a MMA 50)
df_bruto = yf.download(ativo, period='4mo', auto_adjust=True, progress=False)

if isinstance(df_bruto.columns, pd.MultiIndex):
    df_bruto.columns = df_bruto.columns.get_level_values(0)

df_bruto = df_bruto.reset_index().sort_values('Date').reset_index(drop=True)

# %%
# Pipeline de features reaproveitando src/features.py
df_features = (
    df_bruto
    .pipe(date_to_columns)
    .pipe(calc_MMA, nums=[9, 18, 21, 50])
    .pipe(calc_RV, nums=[5, 10, 15])
)

# %%
# Isola apenas o último pregão fechado e alinha as colunas com o modelo
ultimo_pregao = df_features.iloc[[-1]].copy()
X_deploy = ultimo_pregao[list(model.feature_names_in_)]

previsao = model.predict(X_deploy)[0]
probabilidade = model.predict_proba(X_deploy)[0][1]

data_str = ultimo_pregao['Date'].dt.strftime('%d/%m/%Y').values[0]
sinal = 'COMPRAR (1)' if previsao == 1 else 'FICAR DE FORA (0)'

print(f"Ativo: {ativo} | Pregão: {data_str} | Sinal: {sinal} ({probabilidade:.2%})")