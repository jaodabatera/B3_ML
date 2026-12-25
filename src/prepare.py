#%%
#Arquivo de preparação de arquivos para treino ou aplicação nos modelos
from features import *
import pandas as pd
import os
#%%
MMAs = [9,18,21,50]
RVs = [5,10,15]
hori = 6
limiar = 2

#%%
for i in os.listdir('../data/silver'):
    df = pd.read_parquet(f'../data/silver/{i}')
    df = calc_MMA(df,MMAs)
    df = calc_RV(df,RVs)
    df = calc_lucros(df,hori)
    df = criar_target(df,limiar)
    df.to_parquet(f"../data/gold/prepared_{i[8:]}")