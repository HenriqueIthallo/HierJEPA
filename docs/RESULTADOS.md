# O que os testes mostraram

Linux x86-64, GCC 14.2, Python 3.12.16. Não extrapolar os tempos para Android. A hipótese de vantagem hierárquica não recebeu apoio neste orçamento. As sementes são poucas para um teste de significância.

## Dados iguais

Duas sementes, 23 e 47. Por semente foram usados os mesmos exemplos, cortes, tokenizer de bytes, 160 passos, lote 4, comprimento 32, AdamW 0,002 e 24 lotes fixos de validação. Há 17.325 ou 17.639 alvos textuais por treino conforme a semente. Média aritmética das métricas por execução. CE em nats por token, PPL média por execução e acerto top-1. Os segundos são de parede, sujeitos a concorrência e inicialização de caches. O RSS nos JSONL é o máximo do processo até ali e não uma medida isolada por modelo.

|Modelo|Pesos|Passos médios|CE|PPL|Acerto|s de parede|
|---|---:|---:|---:|---:|---:|---:|
|Transformer|23480|160.0|2.7852|16.21|23.04%|1.409|
|CE|23168|160.0|2.6299|13.87|28.85%|1.712|
|SIG|23168|160.0|2.6233|13.78|29.01%|1.700|
|JEPA|23168|160.0|2.6211|13.75|29.28%|1.401|
|SADL|23168|160.0|2.6211|13.75|29.28%|1.475|
|H|24192|160.0|2.8750|17.80|22.57%|2.834|
|H+S|24192|160.0|2.8750|17.80|22.57%|3.028|
|joint|24192|160.0|2.8534|17.40|24.06%|5.880|
|ema|24192|160.0|2.8646|17.61|23.42%|4.860|
|identity|24192|160.0|2.8969|18.20|23.66%|4.746|
|MTP|24192|160.0|2.9507|19.21|21.55%|3.814|
|all|24192|160.0|2.9507|19.21|21.55%|3.222|

## Tempo de CPU igualado

1,5 segundo de processo por treino, encerrando após o passo que cruzou o limite. Os exemplos seguem a mesma ordem inicial. A quantidade processada varia. Inclui geração dos lotes. Exclui validação e inferência. Não equivale a igualar FLOPs.

|Modelo|Pesos|Passos médios|CE|PPL|Acerto|s de parede|
|---|---:|---:|---:|---:|---:|---:|
|Transformer|23480|319.0|2.5741|13.12|26.11%|1.505|
|CE|23168|236.5|2.4772|11.92|29.58%|1.508|
|H|24192|134.0|2.9950|20.01|22.30%|1.511|
|all|24192|133.5|3.0285|20.78|20.71%|1.510|

CE é a recorrente sem objetivos auxiliares. SIG usa SIGReg com peso de previsão residual de 10⁻¹⁰ para ativar a rota da V1. JEPA adiciona previsão com stop-gradient. SADL adiciona S a JEPA. H adiciona as escalas a JEPA. H+S combina H e SADL. Joint, EMA e identity alteram o alvo de H. MTP adiciona o alvo +2 a H. All combina H, MTP e SADL. Fp e outros pesos alocados entram no total mesmo quando o objetivo está desligado. SADL não ativou em nenhum passo das comparações curtas. Igualdade entre H e H+S é esperada nesse regime. O ganho de prevenção de colapso não foi estabelecido. Os testes numéricos usam entradas com déficit induzido.

## Modelo entregue

hier.jepa, 127.744 pesos, 125.664 no gerador, 160.981 alvos de resposta, 1.000 passos, lote 4, contexto 48, BPE 1.024, semente 77. A validação em 1.242 alvos fixos passou de 7,425 para 5,187 e o acerto final foi 8,78%. Não compare diretamente com a tabela em bytes. O final de treino-v2.log contém a amostra bruta da pergunta sobre chuva. Ela não é coerente.

Na validação de contexto, 32 perguntas foram alternadas com outras perguntas do mesmo lote. Foram medidos até 16 tokens iniciais de cada resposta. A CE média foi 4,9756 com a pergunta original e 4,9736 após a troca. A original venceu 16 vezes. Não há evidência de uso consistente da pergunta. O modelo pode melhorar a previsão aprendendo apenas frequências locais. Próximo teste recomendado é superamostrar janelas contendo a transição entre pergunta e resposta, sem mudar o protocolo de validação.

avaliacao.log traz seis perguntas, 32 tokens por geração, três alternativas e seis estratégias. A coluna de deslocamento mede 1 menos cosseno entre prefixos sucessivos. Repetição é a fração de bigramas de IDs repetidos. Cosseno usa o mesmo encoder do modelo, sem independência. A execução final usa Dijkstra. O campo plans nos arquivos de treino é histórico da versão preliminar do grafo com rotas isoladas, anterior às arestas entre exemplos. As métricas de treino não dependem do grafo. Não há evidência de melhoria de coerência, raciocínio, planejamento útil ou memória longa.

## Compactação no mesmo checkpoint

20 janelas fixas, 732 alvos de validação e seed 941. Tamanho numérico das matrizes, escalas e vetores, sem metadados. Tempo de uma passada com cache, incluindo processamento dos prefixos. As taxas abaixo são de alvos pontuados por segundo, não de chat. Não há garantia de aceleração.

|Bits|Bytes|CE|Acerto|Alvos/s|
|---|---:|---:|---:|---:|
|32|510976|5.08785|12.02%|522.8|
|8|145920|5.08780|11.75%|445.2|
|4|82432|5.16068|9.97%|698.1|

## Verificação

- testes.log registra gradientes numéricos FP64, treino e geração por sobreajuste controlado, retomada, detecção de corrupção, comparação entre cache e forward, alteração do sufixo futuro, partições e espectros. O teste didático de sobreajuste usa uma string artificial e não entra na avaliação de generalização.
- Uma falha inicial no gradiente conjunto usava o estado posterior à fronteira. Após a correção, erro absoluto máximo 9,16 × 10⁻⁹ nas 480 coordenadas do teste conjunto. Os dois ramos de SADL chegaram a 4,56 × 10⁻¹⁰. A variante padrão stop-gradient do checkpoint não passava pela falha.
- A auditoria compara primeiras perguntas normalizadas ou registros textuais completos dentro de cada corpus. Não detecta todas as paráfrases, repetições de respostas internas, contaminação de origem nem duplicatas entre corpora diferentes.
- io.log registra a recuperação pela cópia anterior, testes locais de três formatos e um passo Nano e Micro com janela 16. Isso valida o caminho de execução em Linux. Não estima tempo para treinos completos.
- mobile-v2.log registra o teste Chromium em 360, 390 e 1.280 px, treino, pausa, retomada e avaliação de sessão descartável. A interface foi testada com INT4 e busca. Nenhum celular físico, sensor térmico Android ou binário ARM64 foi medido nesta entrega.

