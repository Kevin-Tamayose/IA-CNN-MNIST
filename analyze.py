import os
import pandas as pd
import numpy as np
import re 

def analyze_experiment_results(base_results_dir="results"):
    """
    Analisa os resultados de múltiplos experimentos, coletando hiperparâmetros,
    métricas de desempenho e tempo de treinamento a partir dos arquivos de log.

    Args:
        base_results_dir (str): O diretório base onde as pastas de saída dos runs estão localizadas.
                                Ex: 'results/output_run_1', 'results/output_run_2'.
    """
    print(f"Iniciando a análise dos resultados em: '{base_results_dir}'\n")

    all_results = []
    
    # Percorre todos os diretórios dentro do diretório base de resultados
    for run_dir in os.listdir(base_results_dir):
        full_run_path = os.path.join(base_results_dir, run_dir)

        # Verifica se é um diretório e se contém os arquivos esperados
        if os.path.isdir(full_run_path) and \
           os.path.exists(os.path.join(full_run_path, "hyperparameters.txt")) and \
           os.path.exists(os.path.join(full_run_path, "training_history.csv")):
            
            print(f"Processando resultados de: {run_dir}")
            current_run_data = {'run_name': run_dir}

            # --- 1. Ler Hiperparâmetros ---
            try:
                with open(os.path.join(full_run_path, "hyperparameters.txt"), "r") as f:
                    lines = f.readlines()
                    for line in lines:
                        if ':' in line:
                            key, value = line.split(':', 1)
                            key = key.strip().replace('Hiperparâmetros da Execução\n', '')
                            value = value.strip()
                            
                            # Tenta converter para o tipo correto
                            if value.isdigit():
                                current_run_data[key] = int(value)
                            elif value.replace('.', '', 1).isdigit():
                                current_run_data[key] = float(value)
                            elif value.lower() in ['true', 'false']:
                                current_run_data[key] = value.lower() == 'true'
                            elif '[' in value and ']' in value: # Trata listas como binary_classes
                                try:
                                    current_run_data[key] = eval(value)
                                except:
                                    current_run_data[key] = value # Se der erro, mantém como string
                            else:
                                current_run_data[key] = value
            except Exception as e:
                print(f"Erro ao ler hyperparameters.txt em {run_dir}: {e}")
                continue # Pula para o próximo diretório se houver erro

            # --- 2. Ler Histórico de Treinamento ---
            try:
                history_df = pd.read_csv(os.path.join(full_run_path, "training_history.csv"))
                
                # Acurácia de validação final
                if 'val_accuracy' in history_df.columns:
                    current_run_data['final_val_accuracy'] = history_df['val_accuracy'].iloc[-1]
                else:
                    current_run_data['final_val_accuracy'] = np.nan
                    print(f"Aviso: 'val_accuracy' não encontrada em {run_dir}/training_history.csv")

                # Perda de validação final
                if 'val_loss' in history_df.columns:
                    current_run_data['final_val_loss'] = history_df['val_loss'].iloc[-1]
                else:
                    current_run_data['final_val_loss'] = np.nan
                    print(f"Aviso: 'val_loss' não encontrada em {run_dir}/training_history.csv")

                # Acurácia de treinamento final
                if 'accuracy' in history_df.columns:
                    current_run_data['final_accuracy'] = history_df['accuracy'].iloc[-1]
                else:
                    current_run_data['final_accuracy'] = np.nan
                    print(f"Aviso: 'accuracy' não encontrada em {run_dir}/training_history.csv")

                # Perda de treinamento final
                if 'loss' in history_df.columns:
                    current_run_data['final_loss'] = history_df['loss'].iloc[-1]
                else:
                    current_run_data['final_loss'] = np.nan
                    print(f"Aviso: 'loss' não encontrada em {run_dir}/training_history.csv")

            except Exception as e:
                print(f"Erro ao ler training_history.csv em {run_dir}: {e}")
                current_run_data['final_val_accuracy'] = np.nan
                current_run_data['final_val_loss'] = np.nan
                current_run_data['final_accuracy'] = np.nan
                current_run_data['final_loss'] = np.nan


            # --- 3. Obter Tempo de Execução do run_log.txt ---
            log_file_path = os.path.join(full_run_path, "run_log.txt")
            training_duration = np.nan
            if os.path.exists(log_file_path):
                try:
                    with open(log_file_path, "r") as f:
                        for line in f:
                            # Busca a linha com "Treinamento concluído em X.XX segundos."
                            match = re.search(r"Treinamento concluído em (\d+\.\d{2}) segundos\.", line)
                            if match:
                                training_duration = float(match.group(1))
                                break
                except Exception as e:
                    print(f"Erro ao ler run_log.txt em {run_dir}: {e}")
            else:
                print(f"Aviso: '{log_file_path}' não encontrado. O tempo de treinamento não será registrado.")
            
            current_run_data['training_duration_seconds'] = training_duration
            all_results.append(current_run_data)
        else:
            print(f"Ignorando '{run_dir}' - não é um diretório de run válido ou faltam arquivos essenciais.")

    if not all_results:
        print("\nNenhum resultado de experimento válido encontrado. Verifique o caminho e a estrutura dos arquivos.")
        return

    results_df = pd.DataFrame(all_results)
    
    # Reordenar colunas para melhor visualização
    cols = ['run_name', 'task', 'data_prep', 'epochs', 'learning_rate', 
            'optimizer', 'num_conv_layers', 'dense_neurons', 'dropout_rate',
            'hog_additional_dense', 'hog_additional_dense_neurons', 'hidden_activation',
            'binary_classes', 'final_accuracy', 'final_loss', 'final_val_accuracy', 
            'final_val_loss', 'training_duration_seconds']
    
    # Filtra colunas que realmente existem no dataframe
    existing_cols = [col for col in cols if col in results_df.columns]
    results_df = results_df[existing_cols]

    print("\n" + "="*80)
    print("                      ANÁLISE CONSOLIDADA DOS EXPERIMENTOS")
    print("="*80)

    # 1. Melhores configurações por acurácia
    print("\n## 🥇 Top 5 Melhores Configurações (por Acurácia de Validação Final)")
    best_runs = results_df.sort_values(by='final_val_accuracy', ascending=False).head(5)
    
    if not best_runs.empty:
        print(f"{'Rank':<5} | {'Run Name':<25} | {'Acurácia Val.':<15} | {'Perda Val.':<12} | {'Tempo (s)':<12} | {'Task':<10} | {'Data Prep':<12} | {'Optimizer':<10}")
        print("-" * 140)
        for i, (idx, row) in enumerate(best_runs.iterrows()):
            print(
                f"{i+1:<5} | {row['run_name'][:25]:<25} | {row['final_val_accuracy']:.4f}{' ':>10} | {row['final_val_loss']:.4f}{' ':>7} | {row['training_duration_seconds']:.2f}{' ':>7} | {row['task']:<10} | {row['data_prep']:<12} | {row['optimizer']:<10}"
            )
        print("\nPara detalhes completos, consulte o DataFrame consolidado ou o CSV gerado.")
    else:
        print("Nenhum run com acurácia de validação válida encontrado para ranqueamento.")

    # 2. Métricas médias por diferentes parâmetros
    print("\n" + "-"*80)
    print("## 📊 Métricas Médias por Parâmetro Chave")

    metrics_to_average = ['final_accuracy', 'final_loss', 'final_val_accuracy', 'final_val_loss', 'training_duration_seconds']

    # Group by 'data_prep'
    print("\n### Por Estratégia de Pré-processamento (`data_prep`):")
    if 'data_prep' in results_df.columns and not results_df['data_prep'].isnull().all():
        avg_metrics_dataprep = results_df.groupby('data_prep')[metrics_to_average].mean().reset_index()
        if not avg_metrics_dataprep.empty:
            print(avg_metrics_dataprep.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'data_prep' não foi encontrada ou está vazia.")

    # Group by 'task'
    print("\n### Por Tipo de Tarefa (`task`):")
    if 'task' in results_df.columns and not results_df['task'].isnull().all():
        avg_metrics_task = results_df.groupby('task')[metrics_to_average].mean().reset_index()
        if not avg_metrics_task.empty:
            print(avg_metrics_task.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'task' não foi encontrada ou está vazia.")
    
    # Group by 'optimizer'
    print("\n### Por Otimizador (`optimizer`):")
    if 'optimizer' in results_df.columns and not results_df['optimizer'].isnull().all():
        avg_metrics_optimizer = results_df.groupby('optimizer')[metrics_to_average].mean().reset_index()
        if not avg_metrics_optimizer.empty:
            print(avg_metrics_optimizer.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'optimizer' não foi encontrada ou está vazia.")

    # Group by 'num_conv_layers' (apenas para 'raw' data_prep)
    print("\n### Por Número de Camadas Convolucionais (apenas para `data_prep='raw'`):")
    if 'num_conv_layers' in results_df.columns and 'data_prep' in results_df.columns:
        raw_data_runs = results_df[results_df['data_prep'] == 'raw']
        if not raw_data_runs.empty:
            avg_metrics_conv_layers = raw_data_runs.groupby('num_conv_layers')[metrics_to_average].mean().reset_index()
            print(avg_metrics_conv_layers.to_string(float_format="%.4f"))
        else:
            print("Nenhum run com 'data_prep'='raw' encontrado para analisar camadas convolucionais.")
    else:
        print("As colunas 'num_conv_layers' ou 'data_prep' não foram encontradas.")
        
    # Group by 'dropout_rate'
    print("\n### Por Taxa de Dropout (`dropout_rate`):")
    if 'dropout_rate' in results_df.columns and not results_df['dropout_rate'].isnull().all():
        avg_metrics_dropout = results_df.groupby('dropout_rate')[metrics_to_average].mean().reset_index()
        if not avg_metrics_dropout.empty:
            print(avg_metrics_dropout.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'dropout_rate' não foi encontrada ou está vazia.")
        
    # Group by 'hidden_activation'
    print("\n### Por Função de Ativação Oculta (`hidden_activation`):")
    if 'hidden_activation' in results_df.columns and not results_df['hidden_activation'].isnull().all():
        avg_metrics_activation = results_df.groupby('hidden_activation')[metrics_to_average].mean().reset_index()
        if not avg_metrics_activation.empty:
            print(avg_metrics_activation.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'hidden_activation' não foi encontrada ou está vazia.")

    # --- New additions for other parameters ---

    # Group by 'epochs'
    print("\n### Por Número de Épocas (`epochs`):")
    if 'epochs' in results_df.columns and not results_df['epochs'].isnull().all():
        avg_metrics_epochs = results_df.groupby('epochs')[metrics_to_average].mean().reset_index()
        if not avg_metrics_epochs.empty:
            print(avg_metrics_epochs.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'epochs' não foi encontrada ou está vazia.")

    # Group by 'learning_rate'
    print("\n### Por Taxa de Aprendizado (`learning_rate`):")
    if 'learning_rate' in results_df.columns and not results_df['learning_rate'].isnull().all():
        avg_metrics_lr = results_df.groupby('learning_rate')[metrics_to_average].mean().reset_index()
        if not avg_metrics_lr.empty:
            print(avg_metrics_lr.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'learning_rate' não foi encontrada ou está vazia.")

    # Group by 'dense_neurons'
    print("\n### Por Número de Neurônios na Camada Densa (`dense_neurons`):")
    if 'dense_neurons' in results_df.columns and not results_df['dense_neurons'].isnull().all():
        avg_metrics_dense_neurons = results_df.groupby('dense_neurons')[metrics_to_average].mean().reset_index()
        if not avg_metrics_dense_neurons.empty:
            print(avg_metrics_dense_neurons.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'dense_neurons' não foi encontrada ou está vazia.")

    # Group by 'hog_additional_dense'
    print("\n### Por Uso de Camada Densa Adicional HOG (`hog_additional_dense`):")
    if 'hog_additional_dense' in results_df.columns and not results_df['hog_additional_dense'].isnull().all():
        avg_metrics_hog_dense = results_df.groupby('hog_additional_dense')[metrics_to_average].mean().reset_index()
        if not avg_metrics_hog_dense.empty:
            print(avg_metrics_hog_dense.to_string(float_format="%.4f"))
        else:
            print("Nenhum dado para analisar.")
    else:
        print("A coluna 'hog_additional_dense' não foi encontrada ou está vazia.")

    # Group by 'hog_additional_dense_neurons' (only if hog_additional_dense is True)
    print("\n### Por Número de Neurônios na Camada Densa Adicional HOG (apenas se `hog_additional_dense=True`):")
    if 'hog_additional_dense_neurons' in results_df.columns and 'hog_additional_dense' in results_df.columns:
        hog_true_runs = results_df[results_df['hog_additional_dense'] == True]
        if not hog_true_runs.empty:
            avg_metrics_hog_dense_neurons = hog_true_runs.groupby('hog_additional_dense_neurons')[metrics_to_average].mean().reset_index()
            print(avg_metrics_hog_dense_neurons.to_string(float_format="%.4f"))
        else:
            print("Nenhum run com 'hog_additional_dense'=True encontrado para analisar neurônios HOG.")
    else:
        print("As colunas 'hog_additional_dense_neurons' ou 'hog_additional_dense' não foram encontradas.")

    print("\nAnálise concluída. Os dados consolidados estão disponíveis no DataFrame 'results_df'.")
    
    # Salva o DataFrame consolidado
    output_csv_path = os.path.join(base_results_dir, "consolidated_results.csv")
    results_df.to_csv(output_csv_path, index=False)
    print(f"\nResultados consolidados salvos em: '{output_csv_path}'")

# --- Execução Principal ---
if __name__ == '__main__':
    # Define o diretório base onde suas pastas de "output_run" estão.
    base_folder_for_runs = "results" 

    if not os.path.exists(base_folder_for_runs):
        print(f"Erro: O diretório '{base_folder_for_runs}' não foi encontrado.")
        print("Por favor, crie esta pasta e coloque todos os seus diretórios 'output_run_...' dentro dela.")
        print("\nExemplo de estrutura esperada:")
        print(f"   {base_folder_for_runs}/")
        print(f"   ├── output_run_adam_raw_1/")
        print(f"   │   ├── hyperparameters.txt")
        print(f"   │   ├── training_history.csv")
        print(f"   │   └── run_log.txt")
        print(f"   └── output_run_rmsprop_hog_binary/")
        print(f"       ├── hyperparameters.txt")
        print(f"       ├── training_history.csv")
        print(f"       └── run_log.txt")
    else:
        analyze_experiment_results(base_folder_for_runs)