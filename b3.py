#%% [markdown]
# 1. imports
#%%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, recall_score, precision_score, accuracy_score
# %% [markdowm]
# 2. Pegando df principal
#%%
df = pd.read_parquet('historico_b3_8anos.parquet')
# %%
df_PETR = df.loc[df.Ticker == 'PETR4'].drop(columns='Ticker')
#%%
horizonte_dias = 5
limiar = 2
#%%
def calcular_indicadores_manuais(grupo: pd.DataFrame, hor_dias: int) -> pd.DataFrame:
    close = grupo['Close']
    high = grupo['High']
    low = grupo['Low']
    volume = grupo['Volume']
    
    # --- 1. RETORNOS PERCENTUAIS ---
    grupo['Ret_1d'] = close.pct_change(1)
    grupo['Ret_5d'] = close.pct_change(5)
    grupo['Ret_21d'] = close.pct_change(21)
    
    # --- 2. DISTÂNCIA PARA MÉDIAS MÓVEIS (TENDÊNCIA) ---
    for periodo in [9, 21, 50]:
        sma = close.rolling(window=periodo).mean()
        grupo[f'Dist_SMA{periodo}'] = (close - sma) / sma
        
    # --- 3. VOLATILIDADE E VOLUME RELATIVO ---
    grupo['Volatilidade_14d'] = grupo['Ret_1d'].rolling(window=14).std()
    grupo['Vol_Relativo'] = volume / volume.rolling(window=20).mean()
    
    # --- 4. RSI / IFR (14 PERÍODOS - SUAVIZAÇÃO DE WILDER) ---
    delta = close.diff()
    ganho = delta.clip(lower=0)
    perda = -delta.clip(upper=0)
    
    media_ganho = ganho.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    media_perda = perda.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    
    rs = media_ganho / media_perda
    grupo['RSI_14'] = 100 - (100 / (1 + rs))
    
    # --- 5. MACD NORMALIZADO (12, 26, 9) ---
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_linha = ema_12 - ema_26
    macd_sinal = macd_linha.ewm(span=9, adjust=False).mean()
    
    # Normaliza pelo preço de fechamento para manter a escala entre ações
    grupo['MACD_Norm'] = macd_linha / close
    grupo['MACD_Hist_Norm'] = (macd_linha - macd_sinal) / close
    
    # --- 6. ATR NORMALIZADO (14 PERÍODOS) ---
    close_anterior = close.shift(1)
    tr1 = high - low
    tr2 = (high - close_anterior).abs()
    tr3 = (low - close_anterior).abs()
    
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_14 = true_range.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    grupo['ATR_Norm'] = atr_14 / close

    grupo['Future Close'] = grupo['Close'].shift(-hor_dias)
    grupo['Profit %'] = (grupo['Future Close'] - grupo['Close']) * 100 / grupo['Close']
    return grupo

# %%
df_PETR = (calcular_indicadores_manuais(df_PETR,horizonte_dias))
# %%
df_PETR['Signal'] = 0
df_PETR.loc[df_PETR['Profit %'] > limiar,'Signal'] = 1
# %%
df_PETR = df_PETR.dropna()
# %% [markdown]
# DEFININDO VARIÁVEIS DE TREINO
#%%
X = df_PETR.drop(columns=['Signal','Date','Future Close','Profit %'])
y = df_PETR['Signal']
# %% [markdown]
# SELEÇÃO DE MODELO
#%%
HGBC = HistGradientBoostingClassifier(random_state=42)
# %%
X_train, X_val, y_train, y_val = train_test_split(X,y,test_size=0.2,shuffle=False)
# %%
HGBC.fit(X_train,y_train)
# %%
accuracy_score(y_val,HGBC.predict(X_val))
# %%
confusion_matrix(y_val,HGBC.predict(X_val))
# %%
recall_score(y_val,HGBC.predict(X_val))
# %%
