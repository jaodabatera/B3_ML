#%%
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
#%% [markdown]
#1. SELECIONANDO ATIVOS E TEMPO DE ESTUDO 
#%%
tickers = ['PETR4.SA', 'VALE3.SA', 'ITUB4.SA', 'WEGE3.SA', 'BBDC4.SA', 'ABEV3.SA','BBAS3.SA','TEND3.SA','ABEV3.SA']
data_fim = datetime.today()
data_inicio = data_fim - timedelta(days=8*367)
#%%
dados_consolidados = []
print('Iniciando Download...')
#%% [markdown]
# 2. BAIXANDO DADOS
#%%
for tick in tickers:
    print(f'Baixando {tick}...')
    df = yf.download(
        tick,
        start=data_inicio.strftime('%Y-%m-%d'),
        end=data_fim.strftime('%Y-%m-%d'),
        auto_adjust=True,
        progress=False
    )
    if not df.empty:
        # Remove o MultiIndex das colunas (padrão recente do yfinance)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = df.reset_index()
        df['Ticker'] = tick.replace('.SA', '')  # Salva o nome limpo (ex: PETR4)
        dados_consolidados.append(df)
    
    df.to_parquet(f'../data/bronze/{tick}-{datetime.today().date()}.parquet')