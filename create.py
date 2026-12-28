# %% [markdown] 
## Criação de modelo utilizando HGB do scikit-learn
# %%
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd
import duckdb
import numpy as np
from sklearn.model_selection import train_test_split
# %%
MMAS = [9,18,21,50]
RVs = [5,10,15]
MMA_qr =[f""""MMA {i}","dist MMA {i}",""" for i in MMAS]
MMA = "".join(MMA_qr)
RV_query = [f""""RV {y}","""for y in RVs]
RV = "".join(RV_query)
#%%
# Carrega os dados
df= duckdb.sql(f"""
SELECT Year, Month, Day,{MMA}{RV} Buy
FROM 'data/gold/prepared_ITUB4.SA-2026-12-22.parquet'
""").df()
# %%
df = df.dropna()
# %% [markdown]
#Separando valores de treino e validação
#%%
X_train, X_test, y_train, y_test = train_test_split(df.drop('Buy', axis=1), df['Buy'], test_size=0.2, random_state=42)
# %%
model = HistGradientBoostingClassifier(random_state=42)
# %%
model.fit(X_train,y_train)
# %%
model.score(X_test,y_test)