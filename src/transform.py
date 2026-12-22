# %% [markdown]
## Arquivo para transformação de dados brutos (bronze) em dados limpos (silver).

# %%
import pandas as pd
import os
from features import date_to_columns, limpar_dados
# %%
for i in os.listdir('../data/bronze'):
    if not f'cleared_{i}' in os.listdir('../data/silver'):
        df = pd.read_parquet(f'../data/bronze/{i}')
        df = date_to_columns(df)
        df = limpar_dados(df)
        df.to_parquet(f'../data/silver/cleared_{i}')