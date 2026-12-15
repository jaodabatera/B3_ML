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

#%% [markdown]
#3. COLOCANDO TUDO NO MSM DF
#%%
df_final = pd.concat(dados_consolidados, ignore_index=True)
colunas = ['Ticker', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
df_final = df_final[colunas]

df_final.to_parquet(f'src/datas/historico_b3_8anos({datetime.today().date()}).parquet', index=False)
print(f"Concluído! Total de {len(df_final)} registros salvos.")