#%%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, recall_score, precision_score, accuracy_score

#%%
df = pd.read_parquet('historico_b3_8anos.parquet')
#%%
class datas:
    def __init__(self,df:pd.DataFrame):
        self.df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
        tickers = df['Ticker'].unique()
        self.ativos = self.split_tickers(tickers)
        self.date_to_columns()
        return None

    def split_tickers(self, tickers):
        ticks_result = {}
        for ticker in tickers:
            df = self.df.loc[self.df.Ticker == ticker,:].drop(columns='Ticker')
            ticks_result.update({ticker:df})
        return ticks_result

    def __getitem__(self, key):
        if key == 'listar':
            return self.ativos.keys()
        return self.ativos[key]
 
    def date_to_columns(self):
        for j,i in self.ativos.items():
            i['Year'], i['Month'], i['Day'] = i['Date'].dt.year,i['Date'].dt.month,i['Date'].dt.day
            i = i.drop(columns='Date')
            i.insert(0, 'Day', i.pop('Day'))
            i.insert(0, 'Month', i.pop('Month'))
            i.insert(0, 'Year', i.pop('Year'))
            self.ativos[j] = i
            
    def calc_MMA(self,nums,dist_MMA=True):
        for num in nums:
            for i in self.ativos.values():
                i[f'MMA {num}'] = i['Close'].rolling(num).mean()
                if dist_MMA == True:
                    i[f'dist MMA {num}'] = self.calc_dist_MMA(i['Close'], i[f'MMA {num}'])

    def calc_RV(self, nums):
        for num in nums:
            for i in self.ativos.values():
                i[f'RV {num}'] = (i['Close'] - i['Close'].shift(num)) / i['Close'].shift(num)

    def calc_dist_MMA(self,close,mean):
        return (close - mean) / mean

    def limpar_dados(self, axis=0):
        for j,i in self.ativos.items():
            self.ativos[j] = i.dropna(axis=axis)

    def calc_lucros(self, num):
        for i in self.ativos.values():
            i['Profit (%)'] = (i['Close'].shift(-num) - i['Close']) * 100 / i['Close']

    def criar_target(self,limiar,df = None):
        if df is None:
            for  i in self.ativos.values():
                i['Buy'] = 0
                i.loc[i['Profit (%)'] >= limiar, 'Buy'] = 1
        else:
            df = self.ativos[df]
            df['Buy'] = 0
            df.loc[df['Profit (%)'] >= limiar, 'Buy'] = 1

    def preparar_treino(self,ativo,colunas = ['Year','Month','Day','Open', 'High', 'Low', 'Close', 'Volume',
       'MMA 9', 'dist MMA 9', 'MMA 18', 'dist MMA 18', 'MMA 21', 'dist MMA 21',
       'MMA 50', 'dist MMA 50', 'RV 5', 'RV 10', 'RV 15']):
        df = self.ativos[ativo]
        df_train = df[colunas]

# %%
horizonte = 5
limiar = 2
#%%

ativos = datas(df)
ativos.calc_MMA([9,18,21,50])
ativos.calc_RV([5,10,15])
ativos.calc_lucros(horizonte)
ativos.limpar_dados()
ativos.criar_target(limiar)

# %%
ativos['BBAS3'].columns
# %%
colunas_X = 'Month-Day-dist MMA 9-dist MMA 18-dist MMA 21-dist MMA 50-RV 5-RV 10-RV 15'.split('-')
# %% [markdown]
#Treino por ativo.

# %%
def treinar(ativo:str, obj:datas,colunas:list):
    df = obj[ativo]
    X = df[colunas]
    y = df['Buy']
    X_train, X_test, y_train, y_test =  train_test_split(X,y,test_size=0.2)
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train,y_train)
    score = model.score(X_test,y_test)
    print(f'Modelo criado para {ativo}. score = {score}')
    return model
# %%
ativos.models = {}
for i in ativos.ativos.keys():
    ativos.models.update({i:treinar(i,ativos,colunas_X)})
# %%
confusion_matrix(ativos['BBAS3']['Buy'],ativos.models['BBAS3'].predict(ativos['BBAS3'][colunas_X]))