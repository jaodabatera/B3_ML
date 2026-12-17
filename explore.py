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
import seaborn as sns
import numpy as np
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
colunas_lucro = []
colunas_buy = []
for i in horizontes:
    profit_column = f'lucro {i} dias'
    obj.calc_lucros(i,profit_column)
    colunas_lucro.append(profit_column)
    for y in limiares:
        colunas_buy.append(f'Buy {i} dias min {y} %')
        obj.criar_target(y,column_name=f'Buy {i} dias min {y} %',profit_column_name=profit_column)

#%%
obj.limpar_dados()
# %%
for j, i in obj.ativos.items():
    obj.ativos[j] = i.drop(columns='Open,Close,High,Low,Volume'.split(sep=','))
# %%
df_bb = obj['BBAS3']
resultados = []

for i in horizontes:
    profit_col = f'lucro {i} dias'
    for y in limiares:
        target_col = f'Buy {i} dias min {y} %'
        
        targets = df_bb[target_col].values
        retornos = df_bb[profit_col].values
        
        lucros_sem_sobreposicao = []
        idx = 0
        n = len(df_bb)
        
        while idx < n:
            if targets[idx] == 1:
                lucros_sem_sobreposicao.append(retornos[idx])
                idx += i  # pula os 'i' dias em que a posição está aberta
            else:
                idx += 1
        
        qtd_trades = len(lucros_sem_sobreposicao)
        if qtd_trades > 0:
            arr = np.array(lucros_sem_sobreposicao)
            soma_simples = arr.sum()
            lucro_medio = arr.mean()
        else:
            soma_simples = 0.0
            lucro_medio = 0.0

        resultados.append({
            'horizonte': i,
            'limiar (%)': y,
            'qtd_trades': qtd_trades,
            'lucro_medio (%)': lucro_medio,
            'soma_simples (%)': soma_simples,
        })

df_res = pd.DataFrame(resultados)
# %%
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 5))
sns.lineplot(
    data=df_res,
    x='horizonte',
    y='soma_simples (%)',  # troque para 'lucro_composto (%)' se preferir juros compostos
    hue='limiar (%)',
    marker='o',
    palette='viridis'
)
plt.title('Lucro Total Acumulado vs. Horizonte (por Limiar)')
plt.xlabel('Horizonte (dias)')
plt.ylabel('Lucro Total (%)')
plt.xticks(list(horizontes))
plt.legend(title='Limiar (%)', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.show()

# 3. Heatmaps lado a lado: Lucro x Quantidade de Operações
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

tabela_lucro = df_res.pivot(index='limiar (%)', columns='horizonte', values='soma_simples (%)')
sns.heatmap(tabela_lucro, annot=True, fmt='.0f', cmap='YlGn', ax=axes[0])
axes[0].set_title('Soma Simples de Lucros (%)')
axes[0].invert_yaxis()

tabela_qtd = df_res.pivot(index='limiar (%)', columns='horizonte', values='qtd_trades')
sns.heatmap(tabela_qtd, annot=True, fmt='d', cmap='Blues', ax=axes[1])
axes[1].set_title('Quantidade de Operações (Buy == 1)')
axes[1].invert_yaxis()

plt.tight_layout()
plt.show()

# 4. Boxplot usando a sua própria lista 'colunas_lucro'
df_melt = df_bb[colunas_lucro].melt(var_name='Horizonte', value_name='Lucro (%)')

plt.figure(figsize=(11, 5))
sns.boxplot(data=df_melt, x='Horizonte', y='Lucro (%)', showfliers=False)
plt.axhline(0, color='red', linestyle='--', linewidth=1)
plt.title('Distribuição de Retornos por Horizonte (sem outliers extremos)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
#%%
plt.figure(figsize=(10, 5))
sns.lineplot(
    data=df_res,
    x='horizonte',
    y='lucro_medio (%)',
    hue='limiar (%)',
    marker='o',
    palette='viridis'
)
plt.title('Lucro Médio por Operação vs. Horizonte (por Limiar)')
plt.xlabel('Horizonte (dias)')
plt.ylabel('Lucro Médio (%)')
plt.xticks(list(horizontes))
plt.legend(title='Limiar (%)', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.show()