"""Regras de dados reutilizadas de forma idêntica no notebook, no treino e na API.

Centralizar aqui a limpeza e a engenharia de atributos garante que o modelo em
produção receba os dados exatamente como foram tratados no treinamento.
"""

import pandas as pd

ALVO = "loan_status"

# Categorias válidas de cada variável categórica (mesma ordem do treino)
CATEGORIAS = {
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],  # ordinal: A = menor risco
    "cb_person_default_on_file": ["N", "Y"],
}
COL_CATEGORICAS = list(CATEGORIAS)
COL_NUMERICAS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_cred_hist_length",
    "comprometimento_renda",
]
# Ordem das colunas que o pipeline recebe
COLUNAS_MODELO = COL_CATEGORICAS + COL_NUMERICAS


def calcular_comprometimento_renda(df: pd.DataFrame) -> pd.Series:
    """Percentual da renda anual comprometido pelo empréstimo (Fase 3).

    comprometimento_renda = (loan_amnt / person_income) * 100
    Deve ser chamada só depois do tratamento dos nulos das colunas de origem.
    """
    if (df["person_income"] <= 0).any():
        raise ValueError("person_income deve ser maior que zero (divisão por zero).")
    return df["loan_amnt"] / df["person_income"] * 100


def limpar_base(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica a Fase 2 do notebook e devolve a base limpa e os parâmetros aprendidos.

    - remove duplicados e registros impossíveis (idade > 100, emprego > idade);
    - imputa tempo de emprego pela mediana (distribuição assimétrica);
    - imputa taxa de juros pela média da classe de risco (distribuição simétrica);
    - limita a renda no percentil 99 (clipping).
    """
    df = df.drop_duplicates().reset_index(drop=True)
    impossivel = (df["person_age"] > 100) | (df["person_emp_length"] > df["person_age"])
    df = df.loc[~impossivel].reset_index(drop=True)

    parametros = {
        "mediana_emprego": float(df["person_emp_length"].median()),
        "media_juros_por_classe": df.groupby("loan_grade")["loan_int_rate"]
        .mean()
        .round(4)
        .to_dict(),
        "limite_renda_p99": float(df["person_income"].quantile(0.99)),
    }
    df["person_emp_length"] = df["person_emp_length"].fillna(
        parametros["mediana_emprego"]
    )
    df["loan_int_rate"] = df["loan_int_rate"].fillna(
        df["loan_grade"].map(parametros["media_juros_por_classe"])
    )
    df["person_income"] = df["person_income"].clip(upper=parametros["limite_renda_p99"])
    df["comprometimento_renda"] = calcular_comprometimento_renda(df)
    return df.drop(columns="loan_percent_income", errors="ignore"), parametros


def preparar_entrada(df: pd.DataFrame, limite_renda_p99: float) -> pd.DataFrame:
    """Prepara dados novos (API) com as MESMAS regras do treino.

    A renda é limitada no p99 aprendido no treino e a feature é recalculada,
    exatamente como no notebook.
    """
    df = df.copy()
    df["person_income"] = df["person_income"].clip(upper=limite_renda_p99)
    df["comprometimento_renda"] = calcular_comprometimento_renda(df)
    return df[COLUNAS_MODELO]
