# -*- coding: utf-8 -*-

"""
Script Completo para Treinamento e Avaliação de CNNs com TensorFlow/Keras.

Objetivo:
Este script implementa um pipeline completo para treinar e avaliar uma Rede Neural
Convolucional (CNN) no conjunto de dados MNIST. Ele é projetado para ser modular
e altamente configurável através de argumentos de linha de comando, permitindo
a fácil experimentação com diferentes arquiteturas, tarefas de classificação e
estratégias de pré-processamento de dados.

Funcionalidades Principais:
1.  Carregamento e Pré-processamento do dataset MNIST.
2.  Duas estratégias de pré-processamento: pixels brutos ('raw') ou características
    HOG (Histogram of Oriented Gradients - 'hog').
3.  Duas tarefas de classificação: multiclasse (10 dígitos) ou binária (entre duas
    classes especificadas).
4.  Arquitetura de CNN configurável (1 ou 2 camadas convolucionais).
5.  Treinamento do modelo com monitoramento de tempo e salvamento do histórico.
6.  Avaliação detalhada com acurácia, matriz de confusão, relatório de classificação
    e curva ROC (para tarefa binária).
7.  Geração de todos os artefatos de saída necessários para análise e apresentação,
    incluindo pesos do modelo, gráficos de avaliação, logs e predições.

Bibliotecas Utilizadas:
- tensorflow.keras: Para construção e treinamento do modelo.
- numpy: Para manipulação de arrays numéricos.
- scikit-learn: Para métricas de avaliação (matriz de confusão, classification_report, ROC).
- scikit-image: Para extração de características HOG.
- matplotlib: Para geração de gráficos.
- pandas: Para salvar históricos e predições em formato CSV.
- argparse: Para gerenciamento de parâmetros de linha de comando.
- os, time, contextlib, io: Para utilidades do sistema.
"""

# --- 1. Importação das Bibliotecas ---
import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from contextlib import redirect_stdout
import io

# Desativa logs de nível informativo do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Input, Dropout
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.utils import to_categorical

from skimage.feature import hog

from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, accuracy_score)
from sklearn.preprocessing import label_binarize

# --- 2. Função de Análise dos Argumentos ---
def parse_arguments():
    """
    Analisa e valida os argumentos da linha de comando.
    """
    parser = argparse.ArgumentParser(
        description="Script para Treinamento de CNNs no MNIST.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--task', type=str, default='multiclass', choices=['multiclass', 'binary'],
        help="Tipo de tarefa de classificação."
    )
    parser.add_argument(
        '--binary_classes', type=int, nargs=2, default=[3, 7],
        help="As duas classes a serem usadas na tarefa de classificação binária."
    )
    parser.add_argument(
        '--data_prep', type=str, default='raw', choices=['raw', 'hog'],
        help="Estratégia de pré-processamento dos dados."
    )
    parser.add_argument(
        '--epochs', type=int, default=10,
        help="Número de épocas para o treinamento."
    )
    parser.add_argument(
        '--learning_rate', type=float, default=0.001,
        help="Taxa de aprendizado para o otimizador Adam."
    )
    parser.add_argument(
        '--num_conv_layers', type=int, default=2, choices=[1, 2],
        help="Número de blocos Convolução-Pooling na CNN."
    )
    parser.add_argument(
        '--output_dir', type=str, default='output_run',
        help="Diretório para salvar os artefatos de saída."
    )
    parser.add_argument(
        '--hidden_activation', type=str, default='relu',
        choices=['relu', 'tanh', 'sigmoid'],
        help="Função de ativação para as camadas ocultas (Convolucionais e Densas)."
    )
    parser.add_argument(
        '--optimizer', type=str, default='Adam',
        choices=['Adam', 'RMSprop', 'SGD'],
        help="Otimizador a ser usado para o treinamento do modelo."
    )
    parser.add_argument(
        '--dropout_rate', type=float, default=0.0,
        help="Taxa de dropout para prevenção de overfitting (0.0 para desativar)."
    )
    parser.add_argument(
        '--dense_neurons', type=int, default=128,
        help="Número de neurônios na primeira camada densa após o Flatten (para 'raw') ou na primeira camada densa (para 'hog')."
    )
    parser.add_argument(
        '--hog_additional_dense', action='store_true',
        help="Adiciona uma segunda camada densa após a primeira quando 'data_prep' é 'hog'."
    )
    parser.add_argument(
        '--hog_additional_dense_neurons', type=int, default=64,
        help="Número de neurônios para a camada densa adicional quando 'hog_additional_dense' é True."
    )

    args = parser.parse_args()

    if args.task == 'binary' and len(args.binary_classes) != 2:
        raise ValueError("Para a tarefa binária, você deve especificar exatamente duas classes.")
    
    if args.data_prep == 'hog' and args.num_conv_layers > 0:
        print("Aviso: Com pré-processamento HOG, as camadas convolucionais são ignoradas. "
              "O modelo usará apenas camadas densas.")
        
    if args.dropout_rate < 0.0 or args.dropout_rate >= 1.0:
        raise ValueError("A taxa de dropout deve ser entre 0.0 (desativado) e 0.99 (quase tudo desativado).")

    if args.dense_neurons <= 0:
        raise ValueError("O número de neurônios na camada densa deve ser positivo.")
        
    if args.hog_additional_dense and args.hog_additional_dense_neurons <= 0:
        raise ValueError("O número de neurônios para a camada densa adicional HOG deve ser positivo.")

    return args

# --- 3. Funções de Pré-processamento de Dados ---
def get_hog_features(images):
    """
    Extrai características HOG de um conjunto de imagens.
    """
    hog_features = []
    for image in images:
        features = hog(image, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=False)
        hog_features.append(features)
    return np.array(hog_features)

def load_and_preprocess_data(task, binary_classes, data_prep):
    """
    Carrega o dataset MNIST e aplica o pré-processamento selecionado.
    """
    print(f"\n[INFO] Carregando e pré-processando dados para tarefa '{task}' com preparação '{data_prep}'...")
    
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # --- Filtragem para Tarefa Binária ---
    if task == 'binary':
        class1, class2 = binary_classes
        
        # Filtra treino
        train_mask = np.isin(y_train, [class1, class2])
        x_train, y_train = x_train[train_mask], y_train[train_mask]
        
        # Filtra teste
        test_mask = np.isin(y_test, [class1, class2])
        x_test, y_test = x_test[test_mask], y_test[test_mask]
        
        # Mapeia rótulos para 0 e 1
        y_train = np.where(y_train == class1, 0, 1)
        y_test = np.where(y_test == class1, 0, 1)
        
        num_classes = 2
        print(f"[INFO] Dados filtrados para classificação binária entre as classes {class1} e {class2}.")
        print(f"[INFO] Tamanho do conjunto de treino: {len(x_train)} amostras.")
        print(f"[INFO] Tamanho do conjunto de teste: {len(x_test)} amostras.")
    else:
        num_classes = 10
        # Converte rótulos para o formato one-hot para multiclasse
        y_train = to_categorical(y_train, num_classes)
        y_test_cat = to_categorical(y_test, num_classes) # Mantém y_test original para matriz de confusão

    # --- Estratégia de Pré-processamento ---
    if data_prep == 'raw':
        # Normaliza pixels para [0, 1] e adiciona dimensão de canal
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        
        input_shape = x_train.shape[1:]
    
    elif data_prep == 'hog':
        # Extrai características HOG
        x_train = get_hog_features(x_train)
        x_test = get_hog_features(x_test)
        
        input_shape = (x_train.shape[1],)
        print(f"[INFO] Características HOG extraídas. Dimensão do vetor: {input_shape}")
        
    y_test_to_return = y_test_cat if task == 'multiclass' else y_test
    
    return (x_train, y_train), (x_test, y_test_to_return), input_shape, num_classes, y_test

# --- 4. Função de Construção do Modelo ---
def build_model(input_shape, num_classes, task, num_conv_layers,
                learning_rate, data_prep, hidden_activation, optimizer_name,
                dropout_rate, dense_neurons, hog_additional_dense, hog_additional_dense_neurons): # Novos parâmetros
    """
    Constrói dinamicamente o modelo Keras com base nos parâmetros.
    """
    print(f"\n[INFO] Construindo o modelo...")
    
    model = Sequential()
    
    # Adiciona a camada de entrada
    model.add(Input(shape=input_shape))

    # --- Arquitetura para dados 'raw' (CNN) ---
    if data_prep == 'raw':
        # Bloco Convolucional 1
        model.add(Conv2D(32, (3, 3), activation=hidden_activation))
        model.add(MaxPooling2D((2, 2)))
        if dropout_rate > 0.0:
            model.add(Dropout(dropout_rate))
        
        # Bloco Convolucional 2 (Opcional)
        if num_conv_layers == 2:
            model.add(Conv2D(64, (3, 3), activation=hidden_activation))
            model.add(MaxPooling2D((2, 2)))
            if dropout_rate > 0.0:
                model.add(Dropout(dropout_rate))
        
        model.add(Flatten())
        model.add(Dense(dense_neurons, activation=hidden_activation)) 
        if dropout_rate > 0.0:
            model.add(Dropout(dropout_rate))

    # --- Arquitetura para dados 'hog' (Rede Densa) ---
    elif data_prep == 'hog':
        # A entrada já é um vetor de características, então usamos apenas camadas densas.
        model.add(Dense(dense_neurons, activation=hidden_activation)) 
        if dropout_rate > 0.0:
            model.add(Dropout(dropout_rate))
            
        if hog_additional_dense:
            model.add(Dense(hog_additional_dense_neurons, activation=hidden_activation))
            if dropout_rate > 0.0:
                model.add(Dropout(dropout_rate))

    # --- Camada de Saída ---
    if task == 'multiclass':
        model.add(Dense(num_classes, activation='softmax'))
        loss_function = 'categorical_crossentropy'
    else: # binary
        model.add(Dense(1, activation='sigmoid'))
        loss_function = 'binary_crossentropy'

    # --- Compilação do Modelo ---
    if optimizer_name == 'Adam':
        optimizer = Adam(learning_rate=learning_rate)
    elif optimizer_name == 'RMSprop':
        optimizer = RMSprop(learning_rate=learning_rate)
    elif optimizer_name == 'SGD':
        optimizer = SGD(learning_rate=learning_rate)
    else:
        raise ValueError(f"Otimizador '{optimizer_name}' não reconhecido.")
    
    model.compile(optimizer=optimizer,
                  loss=loss_function,
                  metrics=['accuracy'])
                  
    print("[INFO] Modelo construído e compilado com sucesso.")
    return model

# --- 5. Função de Plot e Salvamento dos Resultados ---
def plot_and_save_results(history, y_true, y_pred_proba, output_dir, task, class_labels):
    """
    Gera e salva os gráficos de avaliação em um único arquivo de imagem.
    """
    print("[INFO] Gerando gráficos de avaliação...")
    
    num_plots = 3 if task == 'binary' else 2
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, num_plots, figsize=(8 * num_plots, 6))
    fig.suptitle("Resultados da Avaliação do Modelo", fontsize=20, y=1.02)

    # --- Gráfico 1: Histórico de Acurácia e Perda ---
    ax1 = axes[0]
    ax1.plot(history.history['accuracy'], label='Acurácia (Treino)')
    ax1.plot(history.history['val_accuracy'], label='Acurácia (Validação)')
    ax1.plot(history.history['loss'], label='Perda (Treino)', linestyle='--')
    ax1.plot(history.history['val_loss'], label='Perda (Validação)', linestyle='--')
    ax1.set_title("Histórico de Treinamento")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Acurácia / Perda")
    ax1.legend()
    ax1.grid(True)

    # --- Conversão de Predições ---
    if task == 'multiclass':
        y_pred = np.argmax(y_pred_proba, axis=1)
    else: # binary
        y_pred = (y_pred_proba > 0.5).astype("int32").flatten()

    # --- Gráfico 2: Matriz de Confusão ---
    ax2 = axes[1]
    cm = confusion_matrix(y_true, y_pred)
    # Normaliza a matriz de confusão
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    cax = ax2.matshow(cm_normalized, cmap=plt.cm.Blues)
    fig.colorbar(cax, ax=ax2)
    
    ax2.set_title("Matriz de Confusão Normalizada")
    ax2.set_xlabel("Rótulo Predito")
    ax2.set_ylabel("Rótulo Verdadeiro")
    ax2.set_xticks(np.arange(len(class_labels)))
    ax2.set_yticks(np.arange(len(class_labels)))
    ax2.set_xticklabels(class_labels)
    ax2.set_yticklabels(class_labels)
    
    # Adiciona os valores nas células
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            ax2.text(j, i, f"{cm_normalized[i, j]:.2f}", ha="center", va="center", color="white" if cm_normalized[i, j] > 0.5 else "black")


    # --- Gráfico 3: Curva ROC (Apenas para Tarefa Binária) ---
    if task == 'binary':
        ax3 = axes[2]
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        ax3.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (área = {roc_auc:.2f})')
        ax3.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax3.set_xlim([0.0, 1.0])
        ax3.set_ylim([0.0, 1.05])
        ax3.set_xlabel('Taxa de Falsos Positivos (FPR)')
        ax3.set_ylabel('Taxa de Verdadeiros Positivos (TPR)')
        ax3.set_title('Curva ROC')
        ax3.legend(loc="lower right")
        ax3.grid(True)
        
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # Salva a figura
    output_path = os.path.join(output_dir, "evaluation_plots.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Gráficos de avaliação salvos em '{output_path}'")


# --- 6. Função Principal (Main) ---
def main():
    """
    Orquestra todo o pipeline: parsing, carregamento, construção,
    treinamento, avaliação e salvamento de artefatos.
    """
    # Analisa os argumentos da linha de comando
    args = parse_arguments()

    # Cria o diretório de saída se não existir
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n[INFO] Diretório de saída: '{args.output_dir}'")

    # Salva os hiperparâmetros usados
    with open(os.path.join(args.output_dir, "hyperparameters.txt"), "w") as f:
        f.write("Hiperparâmetros da Execução:\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

    # Carrega e pré-processa os dados
    (x_train, y_train), (x_test, y_test_processed), input_shape, num_classes, y_test_orig = \
        load_and_preprocess_data(args.task, args.binary_classes, args.data_prep)
        
    # Constrói o modelo
    model = build_model(input_shape, num_classes, args.task, args.num_conv_layers,
                        args.learning_rate, args.data_prep,
                        args.hidden_activation, args.optimizer, args.dropout_rate,
                        args.dense_neurons, args.hog_additional_dense, args.hog_additional_dense_neurons)
    
    # Salva o resumo do modelo
    with open(os.path.join(args.output_dir, 'model_summary.txt'), 'w') as f:
        with redirect_stdout(f):
            model.summary()
            
    # Salva os pesos iniciais
    model.save_weights(os.path.join(args.output_dir, "initial_weights.weights.h5"))

    # Treina o modelo
    print("\n[INFO] Iniciando o treinamento do modelo...")
    start_time = time.time()
    
    history = model.fit(
        x_train, y_train,
        epochs=args.epochs,
        validation_split=0.2, # Usa 20% dos dados de treino para validação
        batch_size=128,
        verbose=1
    )
    
    end_time = time.time()
    training_duration = end_time - start_time
    print(f"[INFO] Treinamento concluído em {training_duration:.2f} segundos.")

    # Salva os pesos finais
    model.save_weights(os.path.join(args.output_dir, "final_weights.weights.h5"))
    
    # Salva o histórico de treinamento
    hist_df = pd.DataFrame(history.history)
    hist_df['epoch'] = hist_df.index + 1
    hist_df.to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)

    # Avaliação no conjunto de teste
    print("\n[INFO] Avaliando o modelo no conjunto de teste...")
    y_pred_proba = model.predict(x_test)
    
    # Salva as predições
    if args.task == 'multiclass':
        predictions_df = pd.DataFrame({
            'true_label': y_test_orig,
            'predicted_label': np.argmax(y_pred_proba, axis=1)
        })
    else: # binary
        predictions_df = pd.DataFrame({
            'true_label': y_test_orig,
            'predicted_label': (y_pred_proba > 0.5).astype("int32").flatten(),
            'predicted_probability': y_pred_proba.flatten()
        })
    predictions_df.to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)
    
    # Gera e salva os gráficos
    class_labels = [str(c) for c in args.binary_classes] if args.task == 'binary' else [str(i) for i in range(10)]
    plot_and_save_results(history, y_test_orig, y_pred_proba, args.output_dir, args.task, class_labels)

    # Imprime o relatório final no console
    print("\n--- Relatório Final de Avaliação ---")
    if args.task == 'multiclass':
        y_pred = np.argmax(y_pred_proba, axis=1)
        test_acc = accuracy_score(y_test_orig, y_pred)
        print(f"Acurácia no Teste (Multiclasse): {test_acc:.4f}")
    else: # binary
        y_pred = (y_pred_proba > 0.5).astype("int32")
        test_acc = accuracy_score(y_test_orig, y_pred)
        print(f"Acurácia no Teste (Binário): {test_acc:.4f}")
        print("\nRelatório de Classificação (Binário):")
        print(classification_report(y_test_orig, y_pred, target_names=class_labels))
        
    print(f"Duração total do treinamento: {training_duration:.2f} segundos.")
    print(f"Todos os artefatos foram salvos em: '{args.output_dir}'")
    print("--- Fim da Execução ---")


if __name__ == '__main__':
    main()
    