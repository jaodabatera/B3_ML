#%% [markdown]
# #Explorando dados
#
#Explorando como os dados salvos da B3 se relacionam entre si para compreender quais
#devem ser os parâmetros de treino.
#%%
from src.base import BaseAtivos
from sklearn.cluster import k_means
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
#%%
horizontes = range(1,10)
limiares = range(1,10)
MMAs = range(1,40)
RVs = range(1,40)
#%%
df = pd.read_parquet('./src//datas/historico_b3_8anos(2026-12-15).parquet')
obj = BaseAtivos(df)
#%%
obj.calc_MMA(MMAs)
obj.calc_RV(RVs)
#%%
for i in horizontes:
    profit_column = f'lucro {i} dias'
    obj.calc_lucros(i,profit_column)
    for y in limiares:
        obj.criar_target(y,column_name=f'Buy {i} dias min {y} %',profit_column_name=profit_column)

#%%
obj.limpar_dados()
# %%