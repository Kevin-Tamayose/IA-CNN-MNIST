# Pipeline de Treinamento e Avaliação de CNNs (MNIST)

Este projeto consiste em um pipeline robusto e modular para o treinamento de Redes Neurais Convolucionais (CNNs) utilizando o framework **TensorFlow/Keras**. O objetivo principal é fornecer uma ferramenta de experimentação flexível para classificar os dígitos do dataset MNIST, permitindo comparar abordagens de Deep Learning puro (pixels brutos) com técnicas clássicas de extração de características (HOG).

## Estrutura do Projeto 

* **`main.py`**: O motor principal de treinamento e avaliação individual.
* **`grid_search.py`**: Orquestrador que gera combinações de parâmetros e chama o `main.py`.
* **`analysis.py`**: Consolida logs e métricas de todos os experimentos em um único relatório.
* **`results/`**: (Gerada automaticamente) Armazena subpastas detalhadas para cada execução da grade.
* Cada pasta contém: pesos, gráficos, histórico, resumo do modelo e o log bruto de execução (`run_log.txt`).

## Pipeline Principal

* **Configuração via CLI:** Controle total sobre hiperparâmetros (taxa de aprendizado, épocas, otimizadores, dropout) sem alterar o código.
* **Flexibilidade de Tarefa:** Suporta classificação **multiclasse** (10 dígitos) ou **binária** (ex: diferenciar apenas entre 3 e 7).
* **Dualidade de Pré-processamento:**
* **Raw:** Uso dos pixels originais processados por camadas convolucionais.
* **HOG (Histogram of Oriented Gradients):** Extração de características geométricas processadas por camadas densas.


* **Arquitetura Dinâmica:** Escolha entre 1 ou 2 blocos de Convolução-Pooling.
* **Hardware Aware:** Detecção automática e configuração de crescimento de memória para GPUs.
* **Avaliação Completa:** Geração automática de Matriz de Confusão, Curva ROC (para binário) e logs de treinamento.

## Processamento

O fluxo de dados segue as etapas abaixo:

1. **Parsing:** Captura de argumentos da linha de comando.
2. **Loading:** Download automático do MNIST via Keras.
3. **Preprocessing:** Normalização, filtragem de classes (se binário) e extração de HOG (se selecionado).
4. **Modeling:** Construção da arquitetura baseada nos argumentos.
5. **Training:** Execução do fit com monitoramento de tempo e validação.
6. **Evaluation:** Cálculo de métricas no conjunto de teste e plotagem de gráficos.

> **Nota:** Ao utilizar o modo `hog`, as camadas convolucionais são automaticamente ignoradas, pois a extração de características já foi realizada manualmente, transformando a rede em uma MLP (Multi-Layer Perceptron) de camadas densas.

## Estrutura de Saída 

Sempre que o script é executado, ele gera uma pasta de saída (padrão: `output_run/`) contendo:

* **`model_summary.txt`:** Arquitetura detalhada da rede.
* **`initial_weights.weights.h5` & `final_weights.weights.h5`:** Pesos do modelo antes e depois do treino.
* **`training_history.csv`:** Log de acurácia e perda por época.
* **`test_predictions.csv`:** Predições detalhadas para o conjunto de teste.
* **`evaluation_plots.png`:** Painel visual com histórico de treino, matriz de confusão e curva ROC.
* **`hyperparameters.txt`:** Registro de todos os parâmetros usados na execução.

## Funcionalidades Adicionais

* **Busca em Grade (Grid Search) Automatizada:** Um orquestrador que combina múltiplos hiperparâmetros (LR, otimizadores, dropout, camadas) e executa o treinamento sequencialmente.
* **Resiliência de Execução:** Sistema de `START_INDEX` para retomar experimentos interrompidos sem perder o progresso.
* **Análise Consolidada:** Script que varre a pasta de resultados, extrai métricas via Regex e gera um ranking das melhores configurações.
* **Relatório de Performance por Atributo:** Visão estatística de como cada parâmetro (ex: ReLU vs Tanh) afetou a acurácia média e o tempo de treino.

### Grade de Parâmetros

No arquivo `grid_search.py`, você pode configurar as listas de parâmetros para exploração:

| Categoria | Parâmetros Disponíveis |
| --- | --- |
| **Gerais** | `tasks` (multiclass/binary), `epochs`, `learning_rates` |
| **Arquitetura** | `num_conv_layers`, `dense_neurons`, `hidden_activations` |
| **Regularização** | `dropout_rates`, `optimizers` (Adam, RMSprop, SGD) |
| **HOG Específico** | `hog_additional_dense`, `hog_additional_dense_neurons` |

---

Para rodar todos os testes configurados na grade:

```bash
python run_experiments.py

```

> **Dica:** Se a execução cair no experimento 50, basta alterar `START_INDEX = 50` no script para retomar de onde parou.

### Analisar e Gerar Ranking

Após concluir os experimentos, os resultados estarão consolidados em diferentes pastas run_:

```bash
python analyze.py

```

O script exibirá no console o **Top 5 Melhores Modelos** e salvará o arquivo com todos os resultados `consolidated_results.csv` na pasta `results/`.

---

## Saída da Análise

O `analysis.py` fornece insights automáticos como:

* **Impacto de Parâmetros:** Mostra o impacto de cada parâmetro em métricas nos diferentes conjuntos (validação e teste), permitindo ver a média de acurácia, loss e tempo de execução para cada caso testado.
* **Ranking de Acurácia:** Identifica qual combinação atingiu a maior acurácia de validação.
* **Eficiência Temporal:** Compara o tempo médio de execução de acordo com parametrização.

### Pré-requisitos

* Python 3.8+
* TensorFlow 2.x
* Bibliotecas adicionais: `pip install -r requirements.txt`

### Exemplos de Uso

**1. Treinamento Multiclasse Padrão (CNN):**

```bash
python main.py --epochs 15 --learning_rate 0.001 --output_dir run_multiclass

```

**2. Classificação Binária (Dígitos 3 vs 7) usando HOG:**

```bash
python main.py --task binary --binary_classes 3 7 --data_prep hog --output_dir run_hog_binary

```

**3. Experimento com Alta Regularização (Dropout):**

```bash
python main.py --dropout_rate 0.5 --num_conv_layers 2 --optimizer Adam

```