"""Treina o pipeline campeão, calibra o limiar de decisão e salva tudo com joblib.

Uso (na raiz do projeto, com o .venv ativo):
    python -m src.treinar_modelo

Gera models/modelo_risco_credito.joblib, carregado pela API (app/main.py).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from src.features import (
    ALVO,
    CATEGORIAS,
    COL_CATEGORICAS,
    COL_NUMERICAS,
    COLUNAS_MODELO,
    limpar_base,
)

SEED = 42
RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "raw" / "credit_risk_dataset.csv"
CAMINHO_MODELO = RAIZ / "models" / "modelo_risco_credito.joblib"
MAX_DEPTH = 8  # hiperparâmetro escolhido na Fase 5 (maior F1 no teste, gap ~0)
PERDA_NO_CALOTE = 1.0  # premissa da Fase 6: perde 100% do valor emprestado


def criar_pipeline() -> Pipeline:
    """Pipeline completo, aplicado igual no treino e na API.

    1. codificação: categorias -> códigos (loan_grade em ordem de risco A..G);
    2. balanceamento: SMOTENC, executado SOMENTE no fit (no predict é ignorado);
    3. one_hot: moradia e finalidade viram colunas 0/1 (handle_unknown="ignore");
    4. modelo: Árvore de Decisão (sem escalonamento: árvores usam cortes).
    """
    codificacao = ColumnTransformer(
        [
            (
                "categoricas",
                OrdinalEncoder(
                    categories=[CATEGORIAS[c] for c in COL_CATEGORICAS],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                COL_CATEGORICAS,
            ),
            ("numericas", "passthrough", COL_NUMERICAS),
        ]
    )
    indices_categoricas = list(range(len(COL_CATEGORICAS)))  # saem primeiro
    one_hot = ColumnTransformer(
        [
            (
                "nominais",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [0, 1],  # moradia e finalidade (sem ordem natural)
            )
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("codificacao", codificacao),
            (
                "balanceamento",
                SMOTENC(categorical_features=indices_categoricas, random_state=SEED),
            ),
            ("one_hot", one_hot),
            ("modelo", DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=SEED)),
        ]
    )


def custo_dos_erros(y_real, previsao, x: pd.DataFrame) -> float:
    """Custo total em USD: calote aprovado (FN) + juros perdidos (FP)."""
    y_real, previsao = np.asarray(y_real), np.asarray(previsao)
    valor = x["loan_amnt"].to_numpy()
    juros = x["loan_int_rate"].to_numpy() / 100
    fn = (y_real == 1) & (previsao == 0)
    fp = (y_real == 0) & (previsao == 1)
    return float((valor[fn] * PERDA_NO_CALOTE).sum() + (valor[fp] * juros[fp]).sum())


def calibrar_limiar(pipeline, x_val, y_val) -> tuple[float, pd.DataFrame]:
    """Escolhe o limiar de probabilidade de menor custo na VALIDAÇÃO (não no teste)."""
    proba = pipeline.predict_proba(x_val)[:, 1]
    limiares = np.round(np.arange(0.05, 0.96, 0.05), 2)
    custos = [custo_dos_erros(y_val, (proba >= t).astype(int), x_val) for t in limiares]
    tabela = pd.DataFrame({"limiar": limiares, "custo_validacao_usd": custos})
    return float(limiares[int(np.argmin(custos))]), tabela


def metricas(y_real, previsao, x) -> dict:
    """Métricas da classe 1 (inadimplente) e custo financeiro."""
    return {
        "precisao": round(precision_score(y_real, previsao), 3),
        "recall": round(recall_score(y_real, previsao), 3),
        "f1": round(f1_score(y_real, previsao), 3),
        "custo_usd": round(custo_dos_erros(y_real, previsao, x)),
    }


def treinar_e_salvar(df_bruto: pd.DataFrame, caminho: Path = CAMINHO_MODELO) -> dict:
    """Limpa, divide, calibra o limiar, avalia no teste e salva o artefato."""
    df, parametros = limpar_base(df_bruto)
    x, y = df[COLUNAS_MODELO], df[ALVO]

    # Mesmo split estratificado do notebook: o teste fica fora de tudo
    x_treino, x_teste, y_treino, y_teste = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    # Validação separada DENTRO do treino, só para calibrar o limiar
    x_ajuste, x_val, y_ajuste, y_val = train_test_split(
        x_treino, y_treino, test_size=0.20, stratify=y_treino, random_state=SEED
    )
    pipeline = criar_pipeline().fit(x_ajuste, y_ajuste)
    limiar, tabela_limiares = calibrar_limiar(pipeline, x_val, y_val)

    # Modelo final: reajustado em todo o treino; teste usado só para avaliar
    pipeline = criar_pipeline().fit(x_treino, y_treino)
    proba_teste = pipeline.predict_proba(x_teste)[:, 1]
    avaliacao = pd.DataFrame(
        {
            "limiar 0,50": metricas(y_teste, (proba_teste >= 0.5).astype(int), x_teste),
            f"limiar {limiar:.2f} (calibrado)".replace(".", ","): metricas(
                y_teste, (proba_teste >= limiar).astype(int), x_teste
            ),
        }
    ).T

    artefato = {
        "pipeline": pipeline,
        "limiar": limiar,
        "limite_renda_p99": parametros["limite_renda_p99"],
        "colunas": COLUNAS_MODELO,
        "metadados": {
            "modelo": f"DecisionTreeClassifier(max_depth={MAX_DEPTH}) + SMOTENC",
            "versao": "1.0.0",
            "metricas_teste": avaliacao.to_dict(orient="index"),
        },
    }
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefato, caminho)
    return {
        "limiar": limiar,
        "tabela_limiares": tabela_limiares,
        "avaliacao_teste": avaliacao,
        "caminho": caminho,
    }


if __name__ == "__main__":
    resultado = treinar_e_salvar(pd.read_csv(CAMINHO_DADOS))
    print(f"Limiar calibrado na validação: {resultado['limiar']:.2f}")
    print(resultado["avaliacao_teste"].to_string())
    print(f"Modelo salvo em: {resultado['caminho']}")
