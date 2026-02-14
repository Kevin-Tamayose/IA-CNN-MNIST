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

# Otimização: Desativar logs informativos do TensorFlow, mas verificar a GPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Input, Dropout
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.utils import to_categorical

# Otimização: Para paralelizar HOG
from skimage.feature import hog
from multiprocessing import Pool
from functools import partial 

from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, accuracy_score)
from sklearn.model_selection import train_test_split # Importação adicionada para dividir dados de treino

# Otimização: Configuração de GPU (se disponível)
print("\n[INFO] Verificando disponibilidade da GPU...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"[INFO] {len(gpus)} GPU(s) física(s), {len(logical_gpus)} GPU(s) lógica(s) encontrada(s).")
    except RuntimeError as e:
        print(f"[ERRO] Erro ao configurar GPU: {e}")
else:
    print("[INFO] Nenhuma GPU encontrada. O treinamento será executado na CPU.")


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
    # Otimização: Adiciona argumento para o tamanho do batch
    parser.add_argument(
        '--batch_size', type=int, default=128,
        help="Tamanho do batch para o treinamento."
    )
    # Novo argumento para a proporção de validação
    parser.add_argument(
        '--validation_split_ratio', type=float, default=0.2,
        help="Proporção dos dados de treino a serem usados para validação."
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
    
    if not (0.0 <= args.validation_split_ratio < 1.0):
        raise ValueError("validation_split_ratio deve ser um valor entre 0.0 (inclusive) e 1.0 (exclusivo).")

    return args

# --- 3. Funções de Pré-processamento de Dados ---
# Otimização: Função para extrair características HOG em paralelo
def get_hog_features_parallel(images):
    """
    Extrai características HOG de um conjunto de imagens em paralelo.
    """
    print("[INFO] Extraindo características HOG em paralelo...")
    # Ajuste pixels_per_cell e cells_per_block conforme necessário
    hog_func = partial(hog, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=False)
    
    with Pool(processes=None) as pool: # None usa o número de CPUs disponíveis
        hog_features = pool.map(hog_func, images)
        
    return np.array(hog_features)

# Otimização: Função para criar tf.data.Dataset para dados brutos
def create_tf_dataset(x, y, batch_size, shuffle=False):
    """
    Cria um tf.data.Dataset para otimizar o carregamento e pré-processamento de dados brutos.
    """
    def preprocess_raw_tf(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.expand_dims(image, -1)
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle: 
        dataset = dataset.shuffle(buffer_size=1024) # Ajuste o buffer_size se necessário
    dataset = dataset.map(preprocess_raw_tf, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE) # Pré-busca batches
    return dataset

def load_and_preprocess_data(task, binary_classes, data_prep, batch_size, validation_split_ratio):
    """
    Carrega o dataset MNIST e aplica o pré-processamento selecionado.
    """
    print(f"\n[INFO] Carregando e pré-processando dados para tarefa '{task}' com preparação '{data_prep}'...")
    
    (x_train_full, y_train_full), (x_test, y_test_orig_raw) = mnist.load_data() # Renomeado para clareza

    # --- Filtragem e Mapeamento para Tarefa Binária ---
    if task == 'binary':
        class1, class2 = binary_classes
        
        # Filtra treino completo
        train_mask_full = np.isin(y_train_full, [class1, class2])
        x_train_full, y_train_full = x_train_full[train_mask_full], y_train_full[train_mask_full]
        
        # Filtra teste
        test_mask = np.isin(y_test_orig_raw, [class1, class2])
        x_test, y_test_orig_raw = x_test[test_mask], y_test_orig_raw[test_mask]
        
        # *** CORREÇÃO APLICADA AQUI: Re-mapear rótulos para 0 e 1 ***
        # Define a classe com menor valor numérico como 0, e a outra como 1.
        # Isso garante que a classe positiva (1) seja consistente para métricas como ROC AUC.
        if class1 < class2:
            positive_class_val = class2 # Se class1 é menor, class2 é a "maior" e se torna 1
            negative_class_val = class1 # class1 se torna 0
        else: # class2 < class1
            positive_class_val = class1 # Se class2 é menor, class1 é a "maior" e se torna 1
            negative_class_val = class2 # class2 se torna 0

        y_train_processed = np.where(y_train_full == positive_class_val, 1, 0)
        y_test_processed = np.where(y_test_orig_raw == positive_class_val, 1, 0)
        
        num_classes = 2
        print(f"[INFO] Dados filtrados para classificação binária entre as classes {class1} e {class2}.")
        print(f"[INFO] As classes {negative_class_val} foram mapeadas para 0 e {positive_class_val} para 1.")
        print(f"[INFO] Tamanho do conjunto de treino: {len(x_train_full)} amostras.")
        print(f"[INFO] Tamanho do conjunto de teste: {len(x_test)} amostras.")
    else: # multiclass
        num_classes = 10
        # Converte rótulos para o formato one-hot para multiclasse
        y_train_processed = to_categorical(y_train_full, num_classes)
        y_test_processed = to_categorical(y_test_orig_raw, num_classes) # y_test_processed é one-hot para avaliação
        
    # --- Divisão dos dados de treino em treino e validação (aplicado ANTES do pré-processamento específico)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_processed, test_size=validation_split_ratio, random_state=42, stratify=y_train_full # Usar y_train_full para estratificação
    )
    print(f"[INFO] Conjunto de treino dividido: Treino={len(x_train)} amostras, Validação={len(x_val)} amostras.")


    # --- Estratégia de Pré-processamento ---
    if data_prep == 'raw':
        # Otimização: Criação de tf.data.Dataset para dados brutos
        train_dataset = create_tf_dataset(x_train, y_train, batch_size, shuffle=True)
        val_dataset = create_tf_dataset(x_val, y_val, batch_size, shuffle=False)
        test_dataset = create_tf_dataset(x_test, y_test_processed, batch_size, shuffle=False)
        
        input_shape = (28, 28, 1) 
        print(f"[INFO] Dados brutos pré-processados e convertidos para tf.data.Dataset. Input Shape: {input_shape}")
    
    elif data_prep == 'hog':
        # Otimização: Usa a função de extração HOG paralela
        x_train = get_hog_features_parallel(x_train)
        x_val = get_hog_features_parallel(x_val)
        x_test = get_hog_features_parallel(x_test)
        
        input_shape = (x_train.shape[1],)
        print(f"[INFO] Características HOG extraídas. Dimensão do vetor: {input_shape}")
        
        # Não usamos tf.data.Dataset para HOG aqui, pois a extração já é paralela
        # e os dados são menores. Keras pode consumir arrays numpy diretamente.
        train_dataset = (x_train, y_train)
        val_dataset = (x_val, y_val)
        test_dataset = (x_test, y_test_processed)
            
    # Retorna os datasets/arrays para treino, validação e teste, o input_shape, num_classes e o y_test original cru
    # y_test_orig_raw é retornado para plotagem e relatórios que podem precisar dos rótulos originais
    return train_dataset, val_dataset, test_dataset, input_shape, num_classes, y_test_orig_raw

# --- 4. Função de Construção do Modelo ---
def build_model(input_shape, num_classes, task, num_conv_layers,
                learning_rate, data_prep, hidden_activation, optimizer_name,
                dropout_rate, dense_neurons, hog_additional_dense, hog_additional_dense_neurons):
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
        
        # Para a curva ROC, precisamos do y_true mapeado para 0/1,
        # e as probabilidades para a classe positiva (1).
        # y_true aqui é o y_test_orig_raw, que pode ser {3, 7}.
        # Precisamos remapeá-lo temporariamente para 0/1 para roc_curve
        
        # Determina qual classe é a positiva com base no mapeamento feito em load_and_preprocess_data
        # Se 3 e 7, e 7 foi mapeado para 1, então 7 é a pos_label.
        # Precisamos da lógica original de binary_classes para isso.
        
        # Recupera as classes binárias dos argumentos para determinar pos_label
        args = parse_arguments() # Re-parse para obter binary_classes
        class1, class2 = args.binary_classes
        
        if class1 < class2:
            current_pos_label = class2 # Se class1 é menor, class2 é a "maior" e se tornou 1
        else:
            current_pos_label = class1 # Se class2 é menor, class1 é a "maior" e se tornou 1
            
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba, pos_label=current_pos_label)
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
    # Otimização: Retorna datasets do tf.data ou arrays numpy conforme data_prep
    train_data, val_data, test_data, input_shape, num_classes, y_test_orig = \
        load_and_preprocess_data(args.task, args.binary_classes, args.data_prep, args.batch_size, args.validation_split_ratio) 
        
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
    
    # Otimização: Passa o dataset apropriado para model.fit
    if args.data_prep == 'raw':
        history = model.fit(
            train_data, # train_data é um tf.data.Dataset
            epochs=args.epochs,
            validation_data=val_data, # Agora passamos um tf.data.Dataset para validação
            verbose=1
        )
    else: # data_prep == 'hog'
        history = model.fit(
            train_data[0], train_data[1], # Passa x_train, y_train como numpy arrays
            epochs=args.epochs,
            validation_data=(val_data[0], val_data[1]), # Passa x_val, y_val como numpy arrays
            batch_size=args.batch_size, # batch_size do argumento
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
    # Otimização: Passa o dataset apropriado para model.predict
    if args.data_prep == 'raw':
        y_pred_proba = model.predict(test_data) # test_data é um tf.data.Dataset
    else: # data_prep == 'hog'
        y_pred_proba = model.predict(test_data[0]) # test_data[0] é x_test numpy array
    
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
        
        # *** Importante: O classification_report precisa dos rótulos originais para os nomes das classes,
        # mas as predições devem ser 0/1. O y_test_orig já está correto aqui.
        print(classification_report(y_test_orig, y_pred, target_names=class_labels))
        
    print(f"Duração total do treinamento: {training_duration:.2f} segundos.")
    print(f"Todos os artefatos foram salvos em: '{args.output_dir}'")
    print("--- Fim da Execução ---")


if __name__ == '__main__':
    main()