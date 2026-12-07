#%% [markdown]
# FAZENDO DEPLOY DO MODELO BBDC4
# Primeiro passo: imports das bibliotecas
#%%
import pandas as pd
import yfinance as yf
import joblib

#%% [markdown]
# Fazendo carregamento do modelo.
# Modelo funciona com distância de MMAs 9, 18, 21, 50
# RVs 5, 10 e 15
#%%
tick = 'WEGE3.SA'
model = joblib.load(f'models/{tick[:-3]} model.joblib')

#%% [markdown]
# Puxando último dado e calculando indicadores

# Baixa os últimos 4 meses para ter histórico suficiente para a MMA 50
df = yf.download(tick, period='4mo', auto_adjust=True, progress=False)

# Remove MultiIndex das colunas (padrão do yfinance)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.reset_index().sort_values('Date').reset_index(drop=True)

# Colunas temporais (caso tenha usado no treino)
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

# Calcula distâncias das MMAs 9, 18, 21 e 50
for num in [9, 18, 21, 50]:
    mma = df['Close'].rolling(num).mean()
    df[f'dist MMA {num}'] = (df['Close'] - mma) / mma

# Calcula RVs 5, 10 e 15
for num in [5, 10, 15]:
    df[f'RV {num}'] = (df['Close'] - df['Close'].shift(num)) / df['Close'].shift(num)

# Isola apenas o último pregão fechado
ultimo_pregao = df.iloc[[-1]].copy()

#%% [markdown]
# Fazendo a predição
#%%
# O atributo feature_names_in_ puxa automaticamente as colunas exatas na ordem em que o modelo foi treinado
colunas_modelo = list(model.feature_names_in_)
X_deploy = ultimo_pregao[colunas_modelo]

previsao = model.predict(X_deploy)[0]
probabilidade = model.predict_proba(X_deploy)[0][1]

data_str = ultimo_pregao['Date'].dt.strftime('%d/%m/%Y').values[0]
fechamento = ultimo_pregao['Close'].values[0]

print(f"Ativo: {tick} | Pregão: {data_str} | Fechamento: R$ {fechamento:.2f}")
print(f"Sinal do Modelo: {'COMPRAR (1)' if previsao == 1 else 'FICAR DE FORA (0)'}")
print(f"Probabilidade de Alta: {probabilidade:.2%}")
