"""Contratos de entrada e saída da API (validação com Pydantic)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClienteEntrada(BaseModel):
    """Dados de um pedido de crédito, no formato das colunas originais da base."""

    person_age: int = Field(..., ge=18, le=100, description="Idade (anos)")
    person_income: float = Field(..., gt=0, description="Renda anual (USD)")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(
        ..., description="Situação de moradia"
    )
    person_emp_length: float = Field(
        ..., ge=0, le=60, description="Tempo de emprego (anos)"
    )
    loan_intent: Literal[
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "DEBTCONSOLIDATION",
        "HOMEIMPROVEMENT",
    ] = Field(..., description="Finalidade do empréstimo")
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Classe de risco (A = menor risco)"
    )
    loan_amnt: float = Field(..., gt=0, description="Valor do empréstimo (USD)")
    loan_int_rate: float = Field(
        ..., gt=0, le=40, description="Taxa de juros anual (%)"
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(
        ..., description="Inadimplência anterior no bureau (Y/N)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Histórico de crédito (anos)"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "person_age": 25,
                "person_income": 30000,
                "person_home_ownership": "RENT",
                "person_emp_length": 2,
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "D",
                "loan_amnt": 12000,
                "loan_int_rate": 15.5,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 3,
            }
        }
    )


class PrevisaoSaida(BaseModel):
    """Resposta da previsão."""

    probabilidade_inadimplencia: float = Field(
        ..., description="Probabilidade estimada de calote (0 a 1)"
    )
    classificacao_risco: Literal["Alto risco", "Baixo risco"]
    acao_recomendada: str
    limiar_decisao: float = Field(
        ..., description="Probabilidade a partir da qual o crédito é negado"
    )
    comprometimento_renda: float = Field(
        ..., description="Percentual da renda comprometido pelo empréstimo"
    )


class StatusSaida(BaseModel):
    """Resposta do /health."""

    status: Literal["ok", "modelo_indisponivel"]
    modelo: str | None = None
    versao: str | None = None
    limiar_decisao: float | None = None
