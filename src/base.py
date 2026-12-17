import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
class BaseAtivos():
    #Classe que organiza e manipula os dados dos ativos. É inicializado com um DataFrame de entrada gerado a partir do arquivo coleta_dados.py. 


    def __init__(self,df:pd.DataFrame):
            #A criação da classe divide os ativos em um dicionário "ativos". Depois disso, divide a coluna de data em três.
            self.df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
            tickers = df['Ticker'].unique()
            self.ativos = self.split_tickers(tickers)
            self.date_to_columns()
            return None
    
    def split_tickers(self, tickers):
        #Método de dividir ativos
        ticks_result = {}
        for ticker in tickers:
            df = self.df.loc[self.df.Ticker == ticker,:].drop(columns='Ticker')
            ticks_result.update({ticker:df})
        return ticks_result
    
    def __getitem__(self, key):
        #Por essa edição de método, é possível chamar um df sem explicitar o dicionário.
        if key == 'listar':
            return self.ativos.keys()
        return self.ativos[key]
     
    def date_to_columns(self):
        #Separa a coluna de data em 3: dia, mês e ano.
        for j,i in self.ativos.items():
            i['Year'], i['Month'], i['Day'] = i['Date'].dt.year,i['Date'].dt.month,i['Date'].dt.day
            i = i.drop(columns='Date')
            i.insert(0, 'Day', i.pop('Day'))
            i.insert(0, 'Month', i.pop('Month'))
            i.insert(0, 'Year', i.pop('Year'))
            self.ativos[j] = i
                
    def calc_MMA(self,nums,dist_MMA=True):
        #cálculo de Médias Móveis absolutas.
        for num in nums:
            for i in self.ativos.values():
                i[f'MMA {num}'] = i['Close'].rolling(num).mean()
                if dist_MMA == True:
                    i[f'dist MMA {num}'] = self.calc_dist_MMA(i['Close'], i[f'MMA {num}'])
    
    def calc_RV(self, nums):
        #Variação relativa do ativo
        for num in nums:
            for i in self.ativos.values():
                i[f'RV {num}'] = (i['Close'] - i['Close'].shift(num)) / i['Close'].shift(num)

    def calc_dist_MMA(self,close,mean):
        #Média Móvel Relativa.
        return (close - mean) / mean

    def limpar_dados(self, axis=0):
        #Tirando valores vazios.
        for j,i in self.ativos.items():
            self.ativos[j] = i.dropna(axis=axis)
    
    def calc_lucros(self, horizonte:int, column_name:str = 'Profit (%)' ):
        #cálculo de lucros a partir do horizonte definido definido.
            for i in self.ativos.values():
                i[column_name] = (i['Close'].shift(-horizonte) - i['Close']) * 100 / i['Close']
    def criar_target(self,limiar,df = None, column_name:str = 'Buy', profit_column_name:str = 'Profit (%)'):
        # NÃO adicione column_name caso seja para treinar.
        #Cria padrão de 1 = comprar e 0 = não comprar de acordo com  o lucro mínimo definido.
        if df is None:
            for  i in self.ativos.values():
                i[column_name] = 0
                i.loc[i[profit_column_name] >= limiar, column_name] = 1
        else:
            df = self.ativos[df]
            df[column_name] = 0
            df.loc[df[profit_column_name] >= limiar, column_name] = 1
    
    def preparar_treino(self,ativo:str,colunas:list = ['Month','Day','dist MMA 9','dist MMA 18', 'dist MMA 21',
        'dist MMA 50', 'RV 5', 'RV 10', 'RV 15']):
        #Separação de colunas para treino.
        df = self.ativos[ativo]
        df_X = df[colunas]
        df_y = df['Buy']
        self.dataset = [df_X,df_y]

def treinar(ativo:str, obj:BaseAtivos,X, y):
    df = obj[ativo]
    X_train, X_test, y_train, y_test =  train_test_split(X,y,test_size=0.2)
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train,y_train)
    score = model.score(X_test,y_test)
    print(f'Modelo criado para {ativo}. score = {score}')
    return model