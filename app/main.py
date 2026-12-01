"""API REST do modelo de risco de crédito.

Rodar (na raiz do projeto, com o .venv ativo):
    uvicorn app.main:app --reload
Documentação interativa (Swagger UI): http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from app.schemas import ClienteEntrada, PrevisaoSaida, StatusSaida
from src.features import preparar_entrada

CAMINHO_MODELO = (
    Path(__file__).resolve().parents[1] / "models" / "modelo_risco_credito.joblib"
)
recursos: dict = {}  # artefato carregado uma única vez, na inicialização


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Carrega o modelo (joblib) ao iniciar o servidor e libera ao encerrar."""
    if CAMINHO_MODELO.exists():
        recursos["artefato"] = joblib.load(CAMINHO_MODELO)
    yield
    recursos.clear()


app = FastAPI(
    title="API de Risco de Crédito",
    description=(
        "Prevê a probabilidade de inadimplência de um pedido de crédito com a "
        "Árvore de Decisão (max_depth = 8) e recomenda aprovar ou negar, usando "
        "o limiar de decisão calibrado pelo custo financeiro dos erros."
    ),
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


@app.get("/", include_in_schema=False)
def inicio():
    """Abre direto a documentação interativa."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=StatusSaida, tags=["Monitoramento"])
def health() -> StatusSaida:
    """Verifica se a API está no ar e se o modelo foi carregado."""
    artefato = recursos.get("artefato")
    if artefato is None:
        return StatusSaida(status="modelo_indisponivel")
    return StatusSaida(
        status="ok",
        modelo=artefato["metadados"]["modelo"],
        versao=artefato["metadados"]["versao"],
        limiar_decisao=artefato["limiar"],
    )


@app.post("/predict", response_model=PrevisaoSaida, tags=["Previsão"])
def predict(cliente: ClienteEntrada) -> PrevisaoSaida:
    """Calcula o risco de inadimplência de um cliente e recomenda a ação."""
    artefato = recursos.get("artefato")
    if artefato is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Rode: python -m src.treinar_modelo",
        )
    # Mesmas regras do treino: clipping da renda e cálculo da feature
    entrada = preparar_entrada(
        pd.DataFrame([cliente.model_dump()]), artefato["limite_renda_p99"]
    )
    probabilidade = float(artefato["pipeline"].predict_proba(entrada)[0, 1])
    limiar = artefato["limiar"]
    alto_risco = probabilidade >= limiar
    return PrevisaoSaida(
        probabilidade_inadimplencia=round(probabilidade, 4),
        classificacao_risco="Alto risco" if alto_risco else "Baixo risco",
        acao_recomendada=(
            "Negar o crédito ou encaminhar para análise manual"
            if alto_risco
            else "Aprovar o crédito"
        ),
        limiar_decisao=limiar,
        comprometimento_renda=round(float(entrada["comprometimento_renda"].iloc[0]), 2),
    )
