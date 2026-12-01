# 🏦 Risco de Crédito: Pipeline Preditivo com KNN e Árvore de Decisão

> Projeto avaliativo do curso **Machine Learning e Visão Computacional [T5]** (SENAI/SC)
> Autor: **Waldinei Lameira Rosa** · [github.com/waldineilameira-lab](https://github.com/waldineilameira-lab)

Pipeline completo de Ciência de Dados para **prever a inadimplência** de clientes bancários (`loan_status = 1`), comparar dois algoritmos clássicos, recomendar, com base no **impacto financeiro dos erros**, qual deve ir para produção e **disponibilizá-lo em uma API REST com FastAPI**.

---

## 📌 Resumo executivo

| | |
|---|---|
| **Modelo recomendado** | **Árvore de Decisão (`max_depth = 8`)** |
| **Desempenho no teste** (classe inadimplente) | F1 **0,807** · Precisão **0,897** · Recall **0,733** · Acurácia 0,923 |
| **Impacto financeiro** | Reduz o custo dos erros de **USD 15,5 mi** (aprovar todos) para **USD 3,66 mi**: economia de **76%** no conjunto de teste |
| **Comparação com o KNN (`k = 11`)** | USD 312 mil a menos em custo de erros e **4 vezes menos bons clientes recusados** (120 contra 485) |
| **Diferencial** | Interpretável: o banco consegue explicar por que um crédito foi negado |
| **Produção** | Pipeline serializado com **joblib**, limiar de decisão calibrado pelo custo e **API FastAPI** com `GET /health` e `POST /predict` |

**Por que a decisão é financeira e não pela acurácia:** aprovar um mau pagador (Falso Negativo) custa em média **USD 10.954** (o valor emprestado), enquanto recusar um bom pagador (Falso Positivo) custa **USD 987** (um ano de juros não recebidos). O Falso Negativo é **11,1 vezes mais caro**.

---

## 1. Problema de negócio

Um banco precisa decidir, no momento da concessão, se aprova ou não um empréstimo. Os dois erros possíveis têm custos muito diferentes:

| Erro | O que acontece | Impacto para o banco |
|---|---|---|
| **Falso Positivo** | Bom pagador classificado como "risco de calote" | Crédito negado: perda da receita de juros e possível perda do cliente para a concorrência |
| **Falso Negativo** | Mau pagador classificado como "seguro" | Crédito concedido: perda do capital emprestado |

---

## 2. Estrutura do repositório

```
risco-credito-ml/
├── data/
│   └── raw/
│       └── credit_risk_dataset.csv     # base original (não editada)
├── notebooks/
│   └── pipeline_risco_credito.ipynb    # análise completa, Fases 0 a 6
├── src/
│   ├── features.py                     # limpeza e feature (mesmas regras no treino e na API)
│   └── treinar_modelo.py               # pipeline campeão, calibração do limiar e joblib
├── models/
│   └── modelo_risco_credito.joblib     # pipeline + limiar, carregado pela API
├── app/
│   ├── schemas.py                      # contratos de entrada e saída (Pydantic)
│   └── main.py                         # API FastAPI: GET /health e POST /predict
├── reports/
│   └── figures/                        # 14 gráficos exportados pelo notebook
├── .gitignore
├── pyproject.toml                      # padrão de qualidade de código (Ruff / PEP 8)
├── requirements.txt                    # dependências do projeto
├── requirements-lock.txt               # versões exatas usadas na execução
└── README.md
```

---

## 3. Como executar

Requisitos: **Python 3.13** e **Git**.

```powershell
# 1. Clonar o repositório
git clone https://github.com/waldineilameira-lab/risco-credito-ml.git
cd risco-credito-ml

# 2. Criar e ativar o ambiente virtual
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
# source .venv/bin/activate         # Linux / macOS

# 3. Instalar as dependências (versões exatas usadas no projeto)
pip install -r requirements-lock.txt

# 4. Abrir no VS Code, selecionar o kernel .venv e clicar em "Run All"
code .
```

### Subir a API localmente

```powershell
# (com o .venv ativo, na raiz do projeto)
# 1. Gerar o modelo, se models/modelo_risco_credito.joblib ainda não existir
python -m src.treinar_modelo

# 2. Iniciar o servidor
uvicorn app.main:app --reload
```

Abra **http://127.0.0.1:8000/docs** (Swagger UI), escolha `POST /predict`, clique em **Try it out** e em **Execute**. O corpo já vem preenchido com um exemplo.

Todas as etapas com aleatoriedade usam `SEED = 42`, então os resultados são **reprodutíveis**. A execução completa leva cerca de 1 minuto.

---

## 4. Dicionário de dados

Base: **32.581 clientes e 12 variáveis** (após a limpeza: 32.409 clientes).

| Variável | Descrição | Tipo | Origem |
|---|---|---|---|
| `person_age` | Idade do cliente | Numérica (anos) | Original |
| `person_income` | Renda anual do cliente (limitada no percentil 99) | Numérica (USD) | Original |
| `person_home_ownership` | Situação de moradia: aluguel, própria, financiada, outra | Categórica | Original |
| `person_emp_length` | Tempo de emprego | Numérica (anos) | Original |
| `loan_intent` | Finalidade do empréstimo | Categórica | Original |
| `loan_grade` | Classe de risco do empréstimo (A = menor, G = maior) | Categórica ordinal | Original |
| `loan_amnt` | Valor do empréstimo | Numérica (USD) | Original |
| `loan_int_rate` | Taxa de juros do empréstimo | Numérica (% a.a.) | Original |
| `loan_status` | **Alvo:** 0 = adimplente, 1 = inadimplente | Binária | Original |
| `cb_person_default_on_file` | Possui inadimplência anterior no bureau de crédito | Categórica binária | Original |
| `cb_person_cred_hist_length` | Tempo de histórico de crédito | Numérica (anos) | Original |
| **`comprometimento_renda`** | **Percentual da renda anual comprometido pelo empréstimo: `(loan_amnt / person_income) × 100`** | **Numérica (%)** | **Criada na Fase 3** |
| ~~`loan_percent_income`~~ | Removida: redundante com `comprometimento_renda` (correlação de 0,9986) | — | Removida na Fase 3 |

---

## 5. Principais insights da EDA

![Inadimplência por categoria](reports/figures/04_inadimplencia_por_categoria.png)

- **Alvo desbalanceado:** 78,2% de adimplentes contra 21,8% de inadimplentes (3,6 : 1). Um modelo que aprovasse todos teria 78% de acurácia sem identificar nenhum mau pagador. Por isso a avaliação usa **F1 e recall da classe 1**, e não a acurácia.
- **Classe de risco é o preditor mais forte:** a inadimplência cresce de **10,0% (classe A) para 98,4% (classe G)**.
- **Moradia e histórico importam:** quem paga aluguel tem 31,6% de inadimplência, contra 7,5% de quem tem casa própria. Clientes com inadimplência anterior têm o **dobro do risco** (37,8% contra 18,4%).
- **Comprometimento da renda:** o inadimplente típico compromete **23,9%** da renda com o empréstimo, contra **13,3%** do bom pagador (correlação de +0,39 com o alvo, a maior entre as numéricas).
- **Qualidade dos dados:** 165 linhas duplicadas, nulos em tempo de emprego (2,75%) e taxa de juros (9,56%), 7 registros impossíveis (idades de 123 e 144 anos, tempo de emprego maior que a idade) e renda com assimetria de 32,87.

---

## 6. Decisões do pipeline

| Fase | Decisão | Justificativa |
|---|---|---|
| **Limpeza** | Remover 165 duplicados e 7 registros impossíveis | Duplicados inflariam as métricas; registros impossíveis são erros de cadastro |
| **Nulos** | Tempo de emprego → **mediana**; taxa de juros → **média por classe de risco** | Emprego é assimétrico (1,25). Juros é simétrico (0,21), mas depende da classe de risco (de 7,3% na A a 20,3% na G) |
| **Outliers** | Renda limitada no **percentil 99** (*clipping*, 322 clientes) | Rendas altas são reais: limitar preserva o cliente e protege o KNN e o `StandardScaler` |
| **Feature** | `comprometimento_renda` criada e `loan_percent_income` removida | Mesma informação; a original tinha 431 registros inconsistentes com a própria fórmula |
| **Encoding** | `loan_grade` ordinal (A=0 a G=6); moradia e finalidade com One-Hot | Preserva a ordem de risco; evita ordem falsa nas categorias nominais |
| **Split** | 80/20 estratificado (`stratify=y`) | 21,87% de inadimplentes no treino e 21,88% no teste |
| **Balanceamento** | **SMOTENC somente no treino** (5.670 → 20.257 inadimplentes) | Variante do SMOTE para dados mistos: não interpola variáveis categóricas. O teste mantém a proporção real |
| **Escalonamento** | `StandardScaler` **só no KNN** (`fit` no treino, `transform` no teste) | O KNN usa distâncias; a Árvore usa cortes e é indiferente à escala |

Nenhuma etapa que aprende com os dados (SMOTENC e `StandardScaler`) teve acesso ao conjunto de teste: **sem *data leakage***.

---

## 7. Modelagem e controle de overfitting

![Curvas de overfitting](reports/figures/09_curvas_overfitting.png)

| Modelo | Hiperparâmetros testados | Escolhido | F1 treino | F1 teste | Gap |
|---|---|---|---|---|---|
| KNN | `n_neighbors` = 1, 3, 5, 11, 21, 41 | **k = 11** | 0,746 | 0,700 | 0,046 |
| Árvore | `max_depth` = 3, 5, 8, 12, 20, None | **max_depth = 8** | 0,803 | 0,807 | −0,004 |

- **Overfitting evidente** nos extremos: KNN com k = 1 (F1 de 1,000 no treino e 0,654 no teste) e Árvore sem limite de profundidade (1,000 no treino e 0,738 no teste).
- O desempenho "no treino" foi medido nos **clientes reais do treino** (mesma proporção de inadimplentes do teste), para que o *gap* reflita apenas overfitting, e não a diferença de proporção criada pelo balanceamento.

---

## 8. Avaliação e veredito

![Matrizes de confusão](reports/figures/10_matrizes_confusao.png)

| | KNN (k = 11) | **Árvore (max_depth = 8)** |
|---|---|---|
| Bons clientes recusados (FP) | 485 | **120** |
| Calotes aprovados (FN) | 394 | **378** |
| Precisão / Recall / F1 (classe 1) | 0,679 / 0,722 / 0,700 | **0,897 / 0,733 / 0,807** |

![Custo dos erros](reports/figures/11_custo_dos_erros.png)

| Cenário (6.482 clientes de teste) | Custo dos erros | Economia | Custo com perda de 50% |
|---|---|---|---|
| Sem modelo (aprova todos) | USD 15,53 mi | — | USD 7,77 mi |
| KNN (k = 11) | USD 3,98 mi | 74% | USD 2,34 mi |
| **Árvore (max_depth = 8)** | **USD 3,66 mi** | **76%** | **USD 1,91 mi** |

**Premissas do custo:** Falso Negativo = valor emprestado × perda no calote (100%, cenário conservador; 50% no teste de sensibilidade). Falso Positivo = valor emprestado × taxa de juros anual. A vantagem da Árvore se mantém e **aumenta** (de 7,9% para 18%) na premissa mais realista de recuperação de metade da dívida.

### Veredito: **Árvore de Decisão (`max_depth = 8`) para produção**

1. **Menor custo total** em qualquer premissa de perda.
2. **Recusa 4 vezes menos bons clientes**, preservando receita e relacionamento.
3. **Interpretável:** as cinco variáveis principais (classe de risco, comprometimento da renda, renda, taxa de juros e moradia em aluguel) respondem por mais de 90% das decisões e permitem justificar uma recusa ao cliente e ao regulador.
4. **Leve em produção:** decide com no máximo 8 perguntas, enquanto o KNN precisa guardar toda a base de treino.

![Importância das variáveis](reports/figures/13_importancia_variaveis.png)

### Limitações e próximos passos

- **26,7% dos inadimplentes ainda são aprovados** (378 de 1.418). A análise de limiar indica que barrar clientes a partir de uma probabilidade de **20%** (em vez de 50%) reduziria o custo; esse limiar deve ser **calibrado em um conjunto de validação** antes da implantação.
- O modelo depende da **classe de risco** (36,5% da importância), atribuída pelo próprio banco. Deve ser monitorado se a política de classificação mudar.
- Próxima versão: **validação cruzada** para os hiperparâmetros, premissas de perda e margem fornecidas pela área de risco e monitoramento do desempenho em produção.

---

## 9. API em produção (FastAPI)

O pipeline campeão (codificação → SMOTENC → One-Hot → Árvore `max_depth = 8`) é treinado por `src/treinar_modelo.py` e salvo com **joblib**, junto com o **limiar de decisão** e o limite de renda do *clipping*. O SMOTENC fica dentro do `Pipeline` do imbalanced-learn, então só atua no treino.

**Limiar calibrado.** O limiar é escolhido em uma **validação separada dentro do treino**, pelo **menor custo financeiro** (calote aprovado = valor emprestado; bom cliente recusado = juros de um ano). O teste é usado só para medir o resultado (notebook, seção 6.7).

| Endpoint | Função |
|---|---|
| `GET /health` | Indica se a API está no ar e se o modelo foi carregado (com versão e limiar) |
| `POST /predict` | Recebe os dados do pedido de crédito e devolve a probabilidade de inadimplência, a classificação de risco e a ação recomendada |

Exemplo de resposta do `POST /predict`:

```json
{
  "probabilidade_inadimplencia": 0.8125,
  "classificacao_risco": "Alto risco",
  "acao_recomendada": "Negar o crédito ou encaminhar para análise manual",
  "limiar_decisao": 0.2,
  "comprometimento_renda": 40.0
}
```

Os valores do exemplo são ilustrativos; a resposta real depende do pedido enviado. A entrada é validada pelo Pydantic (`app/schemas.py`): idade entre 18 e 100 anos, renda e valor positivos e categorias restritas às da base. Um pedido inválido recebe erro 422 com a explicação.

---

## 10. Tecnologias

Python 3.13 · pandas · NumPy · scikit-learn · imbalanced-learn · joblib · FastAPI · Pydantic · Uvicorn · Matplotlib · Seaborn · Jupyter (VS Code) · Ruff (PEP 8) · Git/GitHub

---

## 11. Fluxo de versionamento

Cada fase foi desenvolvida em uma branch própria e integrada à `main` por Pull Request, com **commits semânticos** (`feat`, `fix`, `style`, `docs`, `chore`):

| Branch | Conteúdo |
|---|---|
| `fase/setup` | Estrutura do projeto, ambiente e carregamento da base |
| `fase/eda` | Análise Exploratória de Dados |
| `fase/data-prep` | Duplicados, nulos e outliers |
| `fase/feature-engineering` | Coluna `comprometimento_renda` |
| `fase/pre-processamento` | Encoding, split estratificado, SMOTENC e `StandardScaler` |
| `fase/modelagem` | KNN × Árvore e diagnóstico de overfitting |
| `fase/avaliacao` | Matrizes de confusão, custo dos erros e veredito |
| `style/padronizacao-codigo` | Padronização PEP 8 com Ruff (0 erros e 0 avisos) |
| `docs/readme` | Documentação final |
| `feat/api-fastapi` | `src/` reutilizável, pipeline serializado com joblib, limiar calibrado e API FastAPI |
