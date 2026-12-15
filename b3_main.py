#%%
from src.base import BaseAtivos
import pandas as pd
#%%
df = pd.read_parquet('historico_b3_8anos.parquet')
# %%
obj = BaseAtivos(df)
# %%
obj.ativos.keys()
# %%
