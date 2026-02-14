import subprocess
import os
import itertools

# --- 1. Defina as combinações de parâmetros que você quer testar ---
# Cada lista representa os valores que você quer experimentar para aquele parâmetro.

# Parâmetros gerais
tasks = ['multiclass', 'binary']               # Foco em multiclasse, mas poderia ser ['multiclass', 'binary']
data_preps = ['raw']                           # Testar raw (CNN) e hog (MLP)
epochs_list = [10, 20, 30, 40]                 # Poucas épocas para teste rápido, mais para resultados finais
learning_rates = [0.01, 0.001, 0.0001]         # Taxas de aprendizado

# Parâmetros de arquitetura e regularização
num_conv_layers_raw = [1, 2]                   # Para data_prep='raw'
dense_neurons_list = [128, 256]                # Neurônios na primeira camada densa
hidden_activations = ['relu']                  # Funções de ativação para camadas ocultas
optimizers = ['RMSprop']                       # Otimizadores
dropout_rates = [0.0, 0.2]                     # Taxas de dropout para prevenção de overfitting

# Parâmetros específicos para HOG (se --hog_additional_dense for True)
hog_additional_dense_options = [True, False]   # Quer camada adicional HOG?
hog_additional_dense_neurons_list = [64]       # Neurônios para a camada adicional HOG

# Variável útil caso tenha interrompido o codigo durante a execução do grid e queira retomar 
START_INDEX = 0

# --- 2. Geração das Combinações de Parâmetros ---

# Lista para armazenar todas as chamadas de comando
commands = []
run_counter = 0

# Iterar sobre as combinações gerais
for task, data_prep, epochs, lr, hidden_act, optimizer, dropout_rate, dense_neurons in itertools.product(
    tasks, data_preps, epochs_list, learning_rates, hidden_activations, optimizers, dropout_rates, dense_neurons_list
):
    base_command = [
        'python', 'main.py',  
        f'--task', task,
        f'--data_prep', data_prep,
        f'--epochs', str(epochs),
        f'--learning_rate', str(lr),
        f'--hidden_activation', hidden_act,
        f'--optimizer', optimizer,
        f'--dropout_rate', str(dropout_rate),
        f'--dense_neurons', str(dense_neurons)
    ]

    # Adicionar parâmetros específicos de RAW
    if data_prep == 'raw':
        for num_conv_layers in num_conv_layers_raw:
            current_command = list(base_command)   # Cria uma cópia da lista base
            current_command.extend([
                f'--num_conv_layers', str(num_conv_layers),
                f'--output_dir', f'results/run_{run_counter:03d}_task-{task}_prep-{data_prep}_epochs-{epochs}_lr-{lr}_conv-{num_conv_layers}_dense-{dense_neurons}_act-{hidden_act}_opt-{optimizer}_do-{dropout_rate}'
            ])
            commands.append(current_command)
            run_counter += 1

    # Adicionar parâmetros específicos de HOG
    elif data_prep == 'hog':
        for hog_add_dense in hog_additional_dense_options:
            current_command = list(base_command)   # Cria uma cópia da lista base
            if hog_add_dense:
                for hog_add_dense_neurons in hog_additional_dense_neurons_list:
                    final_command = list(current_command)
                    final_command.extend([
                        f'--hog_additional_dense',
                        f'--hog_additional_dense_neurons', str(hog_add_dense_neurons),
                        f'--output_dir', f'results/run_{run_counter:03d}_task-{task}_prep-{data_prep}_epochs-{epochs}_lr-{lr}_dense-{dense_neurons}_hogadddense-{hog_add_dense_neurons}_act-{hidden_act}_opt-{optimizer}_do-{dropout_rate}'
                    ])
                    commands.append(final_command)
                    run_counter += 1
            else:   # Sem camada densa adicional HOG
                current_command.extend([
                    f'--output_dir', f'results/run_{run_counter:03d}_task-{task}_prep-{data_prep}_epochs-{epochs}_lr-{lr}_dense-{dense_neurons}_hogadddense-None_act-{hidden_act}_opt-{optimizer}_do-{dropout_rate}'
                ])
                commands.append(current_command)
                run_counter += 1


# --- 3. Executar os Comandos ---

# Adição para controle de onde iniciar
# Defina o índice do experimento a partir do qual você deseja iniciar (começando em 0)
# Por exemplo, para iniciar do 50º experimento, defina start_index = 49
start_index = START_INDEX
total_experiments = len(commands)

print(f"Total de {total_experiments} experimentos gerados.")
if start_index > 0:
    print(f"Iniciando a execução a partir do experimento {start_index + 1}.")
else:
    print("Iniciando a execução desde o primeiro experimento.")

print("Isso pode levar um tempo considerável dependendo do número de combinações e das épocas.")

# Itera sobre os comandos a partir do índice de início
for i, cmd in enumerate(commands[start_index:], start=start_index):
    # Extrai o learning_rate do comando
    try:
        lr_index = cmd.index('--learning_rate')
        current_learning_rate = float(cmd[lr_index + 1])
    except (ValueError, IndexError):
        # Lida com casos onde --learning_rate pode estar faltando ou malformado
        current_learning_rate = -1.0 # Um valor que não será 0.01

    # Verificação de learning_rate 
    if current_learning_rate == 0.01:
        print(f"\n--- Pulando Experimento {i+1}/{total_experiments} (Learning Rate: {current_learning_rate}) ---")
        print(f"Motivo: Ignorando treinamentos com learning_rate igual a 0.01.")
        continue # Pula para o próximo experimento na iteração

    print(f"\n--- Executando Experimento {i+1}/{total_experiments} ---")
    print(f"Comando: {' '.join(cmd)}")
    
    # Cria o diretório de saída para este experimento
    output_dir = cmd[-1]
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Usa subprocess.run para executar o comando
        # capture_output=True redireciona a saída para que possamos salvá-la
        # text=True para tratar a saída como texto
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        if result.stderr:
            print("Erros (stderr):")
            print(result.stderr)
        
        # Salva o log completo da execução em um arquivo dentro do diretório de saída
        with open(os.path.join(output_dir, 'run_log.txt'), 'w') as f:
            f.write(f"Comando Executado: {' '.join(cmd)}\n\n")
            f.write("--- SAÍDA PADRÃO ---\n")
            f.write(result.stdout)
            if result.stderr:
                f.write("\n--- SAÍDA DE ERRO ---\n")
                f.write(result.stderr)

    except subprocess.CalledProcessError as e:
        print(f"Erro na execução do comando: {e}")
        print("Saída do erro:")
        print(e.stdout)
        print(e.stderr)

    # Para a execução se o script principal não for encontrado
    except FileNotFoundError:
        print("Erro: O script principal (main.py) não foi encontrado.")
        print("Certifique-se de que o nome do script está correto e ele está no mesmo diretório.")
        break

print("\n--- Todos os experimentos foram concluídos ---")