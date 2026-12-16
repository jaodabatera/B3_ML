#%% [markdown]
# # Arquivo de treino base.
# É esperado que esse arquivo seja uso básico de treino.
#
# O arquivo faz o seguinte:
#1. Imports
#2. Declaração de variáveis
#3. Carregamento de dados e criação do objeto
#4. Criação de parâmetros de treinamento
#5. Preparação de treino
#6. Treino e exportação
#%% [markdown]
# ## 1. Imports
#
# Estamos usando uma classe costumizada criada em src/base.py,
# pandas e scikit-learn. Dá ultima lib estamos apenas utilizando o modelo HistGradientBoostingClassifier de
# sklearn.ensemble e train_test_split de sklearn.model_selection
#%%
from src.base import BaseAtivos, treinar
import pandas as pd
import joblib
from datetime import datetime
#%% [markdown]
# ##2. Declaraçao de variáveis.
#
# Colocamos aqui todas as variáveis globais importantes.
#%%
horizonte = 5
limiar = 2
MMAs = [8,16,24]
RVs = [5,10,15]
lst_mma_columns = [f'MMA {i}' for i in MMAs]
lst_mma_dist_columns = [f'dist MMA {i}' for i in MMAs]
lst_rv_columns = [f'RV {i}'for i in RVs]
ativo = 'BBAS3'
#%% [markdown]
# ##3. Carregamento de dados e criação de objeto.
#%%
df = pd.read_parquet("./src/datas/historico_b3_8anos(2026-12-15).parquet")
# %%
obj = BaseAtivos(df)
#%% [markdown] 
# ##4. Parâmetros de treinamento
# %%
obj.calc_MMA([8,16,24])
obj.calc_RV([5,10,15])
obj.calc_lucros(horizonte)
obj.criar_target(limiar)
obj.limpar_dados()
# %%
obj.preparar_treino(ativo,lst_mma_columns + lst_mma_dist_columns + lst_rv_columns)
#%%
model = treinar(ativo,obj,obj.dataset[0],obj.dataset[1])
# %%
joblib.dump(model,f'./models/{ativo}{datetime.today().date()}.joblib')