# HierJEPA V3 | Laboratório de linguagem no Termux

## Começar

Baixe somente o instalador .sh para Downloads e rode no Termux. Se a pasta de downloads ainda não estiver acessível, rode termux-setup-storage e conceda a permissão de arquivos.

    bash ~/storage/downloads/HierJEPA-V3.sh

Alternativa para quem baixou apenas o ZIP, com a pasta HierV3 ainda livre:

    pkg install -y unzip
    cd "$HOME"
    unzip -n ~/storage/downloads/HierJEPA-V3.zip
    bash ~/HierV3/iniciar.sh

Abra http://127.0.0.1:8768 no navegador. Mantenha o Termux em execução. Para reabrir, use bash ~/HierV3/iniciar.sh ou o caminho mostrado no instalador. A instalação pede Python e Clang via pkg quando faltam. Depois da instalação o treinamento dispensa rede. O servidor é local e não exige chaves. Não o exponha em rede. O Android pode suspender processos em segundo plano.

## Primeiro ensaio

1. Em Modelos confira “V3 · Quatro vias + n-gramas”. O arquivo v3.jepa já passou por 1.200 atualizações. Para comparar com a memória adicional selecione moe.jepa. Ambos são modelos minúsculos de pesquisa, com geração ainda fragmentada.
2. Para seguir com o primeiro modelo use a opção de continuar o treino. Mantenha 2 loops, Roll, janela 48, 4 saltos e Conversas PT-BR. Tente mais 500 passos, lote 2 e taxa 0,001 como ensaio inicial. Salve e pause antes de fechar. Os arquivos de sessão ficam em local/. Exporte checkpoints importantes. Os checkpoints V3 exigem o motor V3.
3. Para testar uma arquitetura nova escolha Novo treino, perfil pequeno, Roll · supervisão dupla e Conversas PT-BR. A inicialização é aleatória. Comece com lote 1 se faltar RAM. Use os mesmos dados e a mesma semente nas comparações.
4. Registre a CE de validação e gere respostas a perguntas inéditas com a mesma semente. A CE de treino varia por lote. A validação do painel usa amostras determinísticas próprias, distintas do protocolo do relatório. Acompanhe também a adequação das respostas.
5. Use Ctrl+C no Termux após salvar e pausar para desligar. A V3 fica separada das versões anteriores. A retomada depende dos mesmos dados locais.

## Implementação

O motor C++17 em engine.cpp e roll.hpp usa diferenciação reversa, recorrência causal e AdamW. jl.py gerencia tokenização, configurações e checkpoints. server.py serve a interface web/ na interface de loopback. Não há destilação, chamada a chat remoto ou atenção no gerador principal. O Transformer em baseline.cpp serve para comparação. Estas são adaptações experimentais próprias. Não há pesos, implementação oficial ou equivalência demonstrada com Qwen4-Max, GLM ou Roll-JEPA.

- NG usa duas tabelas de 8 canais indexadas por hash de pares e trios causais. A projeção compartilhada entra na segunda camada, ou na primeira se ela for única. Colisões são possíveis. O cache guarda os dois tokens anteriores.
- GR inicializa quatro vias por token. Cada iteração escreve por interpolação com portas sigmoides e lê uma mistura softmax. As vias não têm funções semânticas predefinidas. Os loops compartilham pesos e a quantidade é configurável.
- Delta acrescenta uma memória associativa de dimensão z por 8, decaimento 0,98 e ganho 1/8. MoE seleciona os k especialistas de maior escore por loop. Só os escolhidos calculam a transformação. O otimizador ainda percorre os parâmetros densamente. Não há perda de balanceamento.
- Roll treina o preditor compartilhado em saltos latentes e usa duas previsões textuais de 16 tokens. A primeira parte da pergunta enquadrada com marcadores e até 13 tokens finais. A segunda parte da recodificação dos 16 tokens iniciais da resposta. O alvo de previsão recebe gradientes. Peso do erro quadrático 0,08. A geração é causal. O modo Roll requer FP32, janela 48, CE 1, clipping 1 e decay 0,01. Não combina EMA, SIGReg, QAT ou MTP nesse ensaio. As opções dos outros objetivos não definem os coeficientes do Roll.
- Treinar por segmentos curtos limita a aprendizagem de contexto longo. A previsão de estados não comprova planejamento ou raciocínio.

## Escala

Limite padrão de 10,5 milhões. Para habilitar o perfil grande em uma nova execução, após encerrar o servidor, use HIER_LARGE=1 hierjepa (ou HIER_LARGE=1 bash ~/HierV3/iniciar.sh na instalação por ZIP). O teto sobe para 52 milhões. O perfil MoE50 usa d=m=320, z=600, L=2, K=2, V=1024, GR, NG=8192, delta e 64 especialistas com dois ativos. Estimativa de 4.880.856 pesos em uma rota usual, variável conforme token e loop. O modelo completo ocupa memória mesmo com rotas esparsas. Reserve mais de 2 GB de disco para pesos, Adam, temporários e cópia anterior. O pico no telefone é desconhecido. Não há checkpoint grande treinado. Prefira o perfil pequeno no Android.

## Verificação e reprodução

    cd ~/HierV3
    bash testar-v3.sh
    bash reproduzir-v3.sh

O segundo comando é demorado e escreve em uma pasta nova. Os logs originais estão em docs/exp*.jsonl e docs/ctrl*.jsonl. Veja Resultados-V3.md, docs/CONVERSAS.md e as licenças em docs/. Os relatórios V1, V2 e Roll anterior e os scripts testar.sh e reproduzir.sh documentam etapas anteriores. Para testar apenas um passo grande em ambiente com memória suficiente use HIER_LARGE=1 python tests/scale.py. Os testes de navegador usam Playwright e Chromium em computador e não são dependências do aplicativo.
