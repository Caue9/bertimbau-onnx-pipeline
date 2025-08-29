
# 🇧🇷 Pipeline de Classificação de Texto com BERTimbau e ONNX Runtime
<div align="center">

![alt text](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB.svg?logo=python&logoColor=white)
![alt text](https://img.shields.io/badge/Transformers-4.44.2-ff9e0f.svg?logo=huggingface&logoColor=white)
![alt text](https://img.shields.io/badge/ONNX-1.16.2-1f70c1.svg?logo=onnx&logoColor=white)
![alt text](https://img.shields.io/badge/ORT-1.19.2-1f70c1.svg)
![alt text](https://img.shields.io/badge/Model-BERTimbau--base--cased-ec407a?logo=huggingface&logoColor=white)
![alt text](https://img.shields.io/badge/License-MIT-yellow.svg)
![alt text](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)
![alt text](https://img.shields.io/badge/Made%20in-Brazil-009c3b.svg?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjQiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCA3MjAgNDgwIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciPjxwYXRoIGZpbGw9IiMwMDljM2IiIGQ9Ik0wIDBoNzIwVjQ4MEgweiIvPjxwYXRoIGZpbGw9IiNmZmQ3MDAiIGQ9Ik0zNjAgNDAwbC0yNDEtMTYwIDI0MS0xNjAgMjQxIDE2MC0yNDEgMTYweiIvPjxjaXJjbGUgY3g9IjM2MCIgY3k9IjI0MCIgcj0iOTAiIGZpbGw9IiMwMDk1ZGUiLz48L3N2Zz4=)
</div>

Este repositório oferece um pipeline completo para **treinamento e inferência otimizada** de modelos de classificação de texto em português, além de um **toolkit de pré-processamento** para preparar seus dados para o treinamento.

## 📋 Sumário
- [Visão Geral](#visão-geral)
- [Fluxo de Trabalho Recomendado](#workflow-recomendado)
- [Ferramentas de Pré-processamento](#️-ferramentas-de-pré-processamento)
  - [1. Balanceamento de Dataset (`balance_dataset.py`)](#️-1-balanceamento-de-dataset-balancedatasetpy)
  - [2. Divisão de Dados (`split_dataset.py`)](#-2-divisão-de-dados-splits-split_datasetpy)
- [Executando o Pipeline de Treinamento](#-executando-o-pipeline-de-treinamento)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Performance](#-performance)
- [Créditos e Agradecimentos](#-créditos-e-agradecimentos)
- [Licença](#-licença)

## Visão Geral
O projeto é dividido em duas partes principais:

1. **Toolkit de Pré-processamento:** Um conjunto de scripts Python (`balance_dataset.py` e `split_dataset.py`) para limpar, padronizar, balancear e dividir seus dados de forma robusta antes do treinamento.
2. **Pipeline de Treinamento e Inferência:** Um Jupyter Notebook (`InsightClass_BERTimbau_ONNX.ipynb`) que pega os dados preparados e executa todo o fluxo: treinamento com Hugging Face, avaliação, exportação para ONNX e testes de performance.

## Workflow Recomendado
O fluxo de trabalho ideal para usar este repositório é o seguinte:

```mermaid
graph LR
    A[Seu CSV Original] --> B{balance_dataset.py};
    B --> C[Dataset Balanceado];
    C --> D{split_dataset.py};
    D --> E[Pasta splits/];
    E --> F[Notebook de Treinamento];
    F --> G[Modelo ONNX Otimizado];

    style G fill:#9f9,stroke:#333,stroke-width:2px
```

## 🛠️ Ferramentas de Pré-processamento
Antes de treinar, use os scripts de linha de comando para preparar seus dados.

### ⚖️ 1. Balanceamento de Dataset (`balance_dataset.py`)
Este script analisa e corrige o desbalanceamento de classes de forma granular, garantindo que cada contexto (`author_role` x `target_type`) tenha uma distribuição de classes justa. Isso é crucial para treinar modelos mais robustos e imparciais.

**Como Usar**
```bash
python balance_dataset.py \
    --csv "caminho/para/seu/dataset.csv" \
    --mapeamentos "mapeamentos.json" \
    --target-per-label 200 \
    --out-downsample "dataset_balanceado.csv"
```

**Argumentos da Linha de Comando (Flags)**

| Argumento | Obrigatório? | Padrão | Descrição |
|---|---|---|---|
| `--csv` | **Sim** | - | O caminho para o seu arquivo CSV de entrada que será processado. |
| `--target-per-label` | Não | `100` | Meta de exemplos por label **dentro de cada combinação** role × target. |
| `--mapeamentos` | Não | - | Caminho para um arquivo `.json` com sinônimos para padronizar as colunas. |
| `--out-report` | Não | `balance_plan_by_pair.csv` | Plano de balanceamento detalhado (CSV). |
| `--out-downsample` | Não | `dataset_downsampled_by_pair.csv` | Dataset final após downsampling. |
| `--label-col` | Não | `label` | Nome da coluna de classe/rotulo. |
| `--role-col` | Não | `author_role` | Coluna do papel do autor. |
| `--targettype-col` | Não | `target_type` | Coluna do alvo da mensagem. |
| `--seed` | Não | `42` | Seed para reprodutibilidade. |

**Configurando o Mapeamento (`mapeamentos.json`)**
Para padronizar termos (ex.: _"estudante" → "aluno"_), crie um arquivo `.json` (um exemplo já está no repositório). Qualquer chave que comece com sublinhado `_` será ignorada (anotações).

```json
{
  "_comment_geral": "Este arquivo define sinônimos para padronizar colunas.",
  "author_role": {
    "_comment": "Agrupa diferentes nomes para o papel do autor.",
    "estudante": "aluno",
    "docente": "professor"
  }
}
```

### 🔪 2. Divisão de Dados (Splits) (`split_dataset.py`)
Após balancear, este script divide seu dataset em conjuntos de treino, validação e teste usando **divisão estratificada**. A estratificação garante que a proporção de cada categoria granular seja mantida em todos os três arquivos, o que é essencial para uma avaliação justa do modelo.

**Como Usar** — use o arquivo de saída do passo anterior como entrada para este script.
```bash
python split_dataset.py \
    --csv "dataset_balanceado.csv" \
    --outdir "./splits" \
    --train 0.8 --val 0.1 --test 0.1
```

**Argumentos da Linha de Comando (Flags)**

| Argumento | Obrigatório? | Padrão | Descrição |
|---|---|---|---|
| `--csv` | **Sim** | - | Caminho para o seu CSV de entrada (idealmente já balanceado). |
| `--outdir` | Não | `./splits` | Pasta onde os arquivos de saída (`train.csv`, etc.) serão salvos. |
| `--train`, `--val`, `--test` | Não | `0.8`, `0.1`, `0.1` | Proporções (0.0 a 1.0). A soma deve ser 1.0. |
| `--seed` | Não | `42` | Seed para reprodutibilidade. |

## 🚀 Executando o Pipeline de Treinamento
Com a pasta `splits/` criada pelo `split_dataset.py`, você está pronto para treinar o modelo.

- **Abra o Notebook:** Inicie o `InsightClass_BERTimbau_ONNX.ipynb` no Google Colab ou em um ambiente Jupyter local.  
- **Execute as Células:** Rode as células em sequência. O notebook irá automaticamente carregar os dados da pasta `splits/`, treinar, avaliar e exportar o modelo para ONNX.

## 📂 Estrutura do Projeto
```text
bertimbau-onnx-pipeline/
│
├── 🐍 balance_dataset.py                 # Ferramenta para balancear classes
├── 🐍 split_dataset.py                   # Ferramenta para dividir em treino/val/teste
├── 📄 mapeamentos.json                   # Exemplo de config para o script de balanceamento
│
├── 📓 InsightClass_BERTimbau_ONNX.ipynb  # Notebook principal com o pipeline de treino
├── 📄 README.md                          # Este arquivo
├── 📄 requirements.txt                   # Dependências
├── 📄 LICENSE                            # Licença MIT
│
└── 📁 splits/                            # Pasta gerada pelo split_dataset.py
    ├── train.csv
    ├── val.csv
    └── test.csv
```

## 📊 Performance
Benchmarks de inferência de um modelo treinado com este pipeline, mostrando o ganho de velocidade com ONNX e quantização.

| Modelo | Tamanho | F1-Score | Aceleração vs PyTorch |
|---|---|---:|---:|
| PyTorch (CPU) | 435 MB | 0.950 | 1x (base) |
| **ONNX FP32** | 435 MB | **0.948** | **~1.7x** |
| ONNX INT8 | 109 MB | 0.937 | **~2.5x** |

> Resultados aproximados baseados em testes. Seus resultados podem variar dependendo da CPU.

## 🏆 Créditos e Agradecimentos
Este projeto foi construído sobre o trabalho incrível de pesquisadores e da comunidade open-source.

### Modelo BERTimbau
O modelo base deste classificador é o **BERTimbau**, desenvolvido pela equipe da NeuralMind. Se você utilizar este trabalho, por favor cite:

```bibtex
@inproceedings{souza2020bertimbau,
  author    = {Fábio Souza and Rodrigo Nogueira and Roberto Lotufo},
  title     = {{BERTimbau}: Pretrained {BERT} Models for {B}razilian {P}ortuguese},
  booktitle = {9th Brazilian Conference on Intelligent Systems ({BRACIS})},
  year      = {2020},
  url       = {https://arxiv.org/abs/2010.06014}
}
```

### Bibliotecas e Ferramentas
- **Hugging Face**: `transformers`, `datasets` e hospedagem de modelos  
- **ONNX** e **ONNX Runtime**: formato de modelo aberto e engine de inferência  
- **PyTorch**: framework de deep learning  
- **scikit-learn**: métricas de avaliação e ferramentas de split  

## 🤝 Contribuições
Contribuições são muito bem-vindas! Este é um projeto acadêmico em constante evolução.

## 📝 Licença
Este projeto está licenciado sob a Licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

<div align="center">

<a href="#-pipeline-de-classificação-de-texto-com-bertimbau-e-onnx-runtime">⬆ Voltar ao topo</a>

</div>

