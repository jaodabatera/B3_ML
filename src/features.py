import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier

# ==========================================
# 1. TRANSFORMAÇÃO E LIMPEZA (Camada Silver)
# ==========================================

def date_to_columns(df: pd.DataFrame, drop_date: bool = False) -> pd.DataFrame:
    df = df.copy()
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day

    # Move Year, Month e Day para o início sem sobrescrever o df com None
    for col in ['Day', 'Month', 'Year']:
        serie = df.pop(col)
        df.insert(0, col, serie)

    if drop_date:
        df = df.drop(columns=['Date'])
        
    return df


def limpar_dados(df: pd.DataFrame, axis: int = 0) -> pd.DataFrame:
    # Remove infinitos (evita erro no sklearn) antes do dropna
    return df.replace([np.inf, -np.inf], np.nan).dropna(axis=axis).reset_index(drop=True)


# ==========================================
# 2. FEATURE ENGINEERING (Camada Gold / Deploy)
# ==========================================

def calc_dist_MMA(close: pd.Series, mean: pd.Series) -> pd.Series:
    return (close - mean) / mean


def calc_MMA(df: pd.DataFrame, nums: int | list[int], dist_MMA: bool = True) -> pd.DataFrame:
    df = df.copy()
    if isinstance(nums, (int, float)):
        nums = [nums]

    for num in nums:
        df[f'MMA {num}'] = df['Close'].rolling(num).mean()
        if dist_MMA:
            df[f'dist MMA {num}'] = calc_dist_MMA(df['Close'], df[f'MMA {num}'])
            
    return df


def calc_RV(df: pd.DataFrame, nums: int | list[int]) -> pd.DataFrame:
    df = df.copy()
    if isinstance(nums, (int, float)):
        nums = [nums]

    for num in nums:
        df[f'RV {num}'] = (df['Close'] - df['Close'].shift(num)) / df['Close'].shift(num)
        
    return df


# ==========================================
# 3. ALVO E MODELAGEM (Apenas Treino)
# ==========================================

def calc_lucros(df: pd.DataFrame, horizonte: int, column_name: str = 'Profit (%)') -> pd.DataFrame:
    df = df.copy()
    df[column_name] = (df['Close'].shift(-horizonte) - df['Close']) * 100 / df['Close']
    return df


def criar_target(
    df: pd.DataFrame,
    limiar: float,
    column_name: str = 'Buy',
    profit_column_name: str = 'Profit (%)'
) -> pd.DataFrame:
    df = df.copy()
    df[column_name] = (df[profit_column_name] >= limiar).astype(int)
    return df


def preparar_treino(
    df: pd.DataFrame,
    colunas: list[str] = [
        'Month', 'Day', 'dist MMA 9', 'dist MMA 18',
        'dist MMA 21', 'dist MMA 50', 'RV 5', 'RV 10', 'RV 15'
    ],
    target_col: str = 'Buy'
) -> tuple[pd.DataFrame, pd.Series]:
    X = df[colunas]
    y = df[target_col]
    return X, y


def treinar(
    X: pd.DataFrame,
    y: pd.Series,
    nome_ativo: str = "Ativo",
    test_size: float = 0.2
) -> HistGradientBoostingClassifier:
    # shuffle=False preserva a ordem cronológica (treino no passado, teste no futuro)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f'Modelo criado para {nome_ativo}. score = {score:.4f}')
    return model