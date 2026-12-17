# Validação de engenharia

Ambiente utilizado em 15/12/2026 • Linux x86-64, GCC 14 e Python 3.12. Servidor HTTP local e Chrome headless com larguras de 360, 390 e 1.280 pixels. Não foi executado em Android físico. Os tempos registrados são desse ambiente de teste.

## Testes numéricos

O arquivo grad.log registra a comparação de 444 derivadas em precisão dupla. A rede reduzida combina CE, alinhamento, previsão com alvo congelado para a diferença finita e regularização. O limite adotado foi 1e-7 + 1e-4 vezes o maior módulo entre o gradiente automático e o numérico, com passo de 1e-5. Os 444 valores passaram.

Em tests.log estão os resultados do teste de memorização de uma sequência curta, da atualização de pesos, do carregamento de checkpoint e da comparação de 20 passos contra 10 + salvamento + 10. As duas trajetórias produziram pesos e momentos idênticos no mesmo computador. Esse teste não mede generalização.

O arquivo mobile.log registra geração, laboratório, carregamento de dados, treino de 25 passos em conversas, pausa, retomada e avaliação. Para repetir, em computador com Playwright instalado, inicie o servidor local com JEPA_HOME apontando para um diretório de testes vazio. Execute python tests/mobile.py em outra sessão. O teste cria sessões reais de treino e imagens da tela. A variável opcional CHROMIUM define o executável.

## Checkpoints fornecidos

| Modelo | Parâmetros principais | Dados e passos | CE na amostra de validação |
| --- | ---: | --- | ---: |
| Leve | 73.952 | GSD, 5.000 passos híbridos | 6,2801 no início e 1,8047 ao final |
| Conversas | 170.840 | UltraChatBR, 4.500 passos supervisionados | 7,4670 no início e 3,6047 no passo 4.500 |
| Conversas, continuação | 170.840 | Mesmos dados, mais 500 passos com JEPA e SIGReg | 3,5843 no passo 5.000 |

A CE é a média da perda de tokens válidos em nats. GSD foi avaliado em 12 lotes fixos de validação, 1.871 tokens. Conversas usou 6 lotes fixos, 996 tokens textuais. Os logs de treino estão em gsd.jsonl, instrucoes.jsonl e hibrido.log. O painel usa 4 lotes por validação durante as novas sessões e 16 lotes ao solicitar a amostra de teste. No teste reservado de conversas, a CE final foi 3,7294 em 2.572 tokens. Não são medidas sobre o corpus inteiro. A coluna de perda de treino do painel mostra o lote amostrado no passo marcado.

Não houve controle com o mesmo orçamento para atribuir ao JEPA a diferença entre os passos 4.500 e 5.000. O modelo produz sequências em português com palavras e frases incoerentes. Não há evidência de conversa confiável ou de raciocínio geral. Use-o para verificar o motor e realizar experimentos.

## Referências

LeJEPA e SIGReg • https://arxiv.org/abs/2511.08544 e https://github.com/galilai-group/lejepa

Rede recorrente • https://arxiv.org/abs/1406.1078 e https://arxiv.org/abs/2410.01201

Hipótese de representações • https://arxiv.org/abs/2610.39302

LeWAM • https://arxiv.org/abs/2610.12818. Inspiração para combinar dinâmica latente e outra tarefa de aprendizado. A rede deste pacote é textual e autoral.

