# HierJEPA 5.2 • beta 4

## Conta do Colab

Com o painel parado, execute `hierjepa5 atualizar --sem-abrir && hierjepa5 colab`. No topo de Treinar toque em Entrar e abra a página do Google. Cole o código de autorização somente no painel local. A CLI tenta renovar o acesso salvo. Se a máquina exigir consentimento para o Drive, autorize no navegador e confirme no painel. Sair remove a autorização local da CLI e pode limpar vínculos locais. Confira o uso da GPU no Colab.

O cofre do GNOME e a chave de desbloqueio ficam juntos na pasta privada ~/.hj5-linux/private do Ubuntu para permitir a reabertura automática. Quem tiver acesso aos arquivos desse usuário pode acessar a conta. Não compartilhe a pasta nem seus backups. A versão anterior descartava as credenciais ao fechar.

Os controles de recuperação ficam em Gerenciar sessão. Se a CLI marcar uma execução antiga como ocupada, o painel só aceita o marcador dessa mesma execução com identidade da máquina confirmada, resultado recuperado e verificado, e kernels ociosos. Em caso de dúvida, confira a máquina em Abrir no Colab.

## Acompanhar o treino

O painel aponta a etapa atual e a hora do último sinal recebido. O percentual de preparação conta os exemplos lidos, incluindo a validação. O percentual de treino usa os passos do otimizador. O sinal periódico de 15 segundos indica que o processo de controle respondeu. Confira se as contagens continuam avançando.

O registro conserva os últimos 240 eventos e aceita filtros, cópia e exportação em TXT. O gráfico mostra até 240 medições. A estimativa de unidades considera a tarifa por hora informada e o tempo restante estimado. A GPU vinculada pode continuar consumindo créditos após o treino.

Se o painel 5.2 beta 2 já estiver no Colab, use uma segunda sessão do Termux para atualizar a tela sem parar o processo.

```bash
curl -fsSL --retry 3 https://raw.githubusercontent.com/HenriqueIthallo/HierJEPA/beta-v5/install.sh -o "$HOME/hj5-install.sh" && bash "$HOME/hj5-install.sh" --ao-vivo
```

Recarregue a página. O processo anterior só fornece as medições que já conhecia. A instalação completa fica pronta para a próxima abertura com `hierjepa5 colab`.

## Usar uma A100 já aberta

Se a solicitação falhou no passo zero, abra `hierjepa5 colab` e toque em **Usar A100 ativa** na execução. Para um novo treino marque **Usar a GPU já ativa no Colab** e escolha o tipo correto. Confirme somente se a máquina é sua, está ociosa e é a única desse tipo na conta. Autorize o Drive no Termux se solicitado. A CLI pode informar se uma tarefa local está rodando, mas pode desconhecer atividades no navegador.

Este modo experimental usa a API Python interna do google-colab-cli 0.8.1. Ele procura a GPU na conta autenticada, reutiliza um nome local ou cria um vínculo local para a sessão descoberta. Se não encontrar exatamente uma GPU do tipo escolhido, interrompe a tentativa. Não há reserva automática alternativa. O botão Desvincular libera o painel e preserva a sessão no Colab. Encerre a GPU no Colab depois do treino para evitar gastos adicionais.

## Treinar com PT550

Salve HierJEPA-PT550.zip sem extrair na raiz de Meu Drive. O ZIP é fornecido separadamente. No notebook escolha PT550 e GPU ou use o painel do Termux com Colab e marque o ZIP do Drive. Uma época percorre 400 mil trechos da Wikipédia, 100 mil conversas UltraChatBR e 50 mil soluções Orca Math em português. Diálogos e soluções incluem conteúdo sintético e traduções. Os 5.500 exemplos de validação ficam separados. A avaliação rápida amostra até oito registros por categoria no contexto padrão.

O treino completo começa com pesos novos. Cada registro tem memória independente. As categorias alternam em lotes embaralhados. O erro de texto cobre o documento inteiro. Em conversas e matemática, apenas respostas e fins de resposta são alvos da entropia cruzada. A perda auxiliar JEPA também pode usar o contexto. Com 4096 todos os registros do pacote cabem inteiros. A janela máxima e o número de épocas influenciam o custo de GPU.

No Termux, cole o comando abaixo. A instalação baixa a versão beta-v5, instala dependências, compila o leitor, testa e inicia o painel em http://127.0.0.1:8775. A V4 permanece separada.

```bash
pkg install -y curl && curl -fsSL --retry 3 https://raw.githubusercontent.com/HenriqueIthallo/HierJEPA/beta-v5/install.sh -o "$HOME/hj5-install.sh" && bash "$HOME/hj5-install.sh"
```

- `hierjepa5` abre o painel local. O piloto fornecido só copia dígitos.
- `hierjepa5 atualizar` ou `hierjepa5 update` instala a versão mais recente desta linha e abre o painel.
- `hierjepa5 teste` testa o piloto em três distâncias.
- `hierjepa5 terminal` inicia o modo texto.
- `hierjepa5 ~/storage/downloads/modelo.hj5` abre seu modelo V5. Autorize o armazenamento com `termux-setup-storage` para ler Downloads.
- Ctrl+C encerra o servidor.

[Notebook de treino no Colab](https://colab.research.google.com/github/HenriqueIthallo/HierJEPA/blob/beta-v5/HierJEPA-5.ipynb). No modo legado linguagem_50M, substitua SUA_EXECUCAO pelo nome da pasta da V4 se for aproveitar o cache.

## Análise de influência

A partir da versão 5.1, a aba **Análise** executa os testes localmente no leitor HJ51. O último relatório fica em `~/.hierjepa5/data/analysis51.json` e pode ser exportado pelo painel. Um contexto de 100K em CPU pode ser lento. Para uma primeira medida, use o piloto. O arquivo HJ41 continua disponível para conversa, sem instrumentação de análise.

- **Influência por componente** mantém os pesos fixos e zera uma contribuição residual por vez. A via de memória inclui a projeção de saída do bloco. O teste sem recorrência substitui a agregação pelas representações locais. O mapa separa as vias de memória e MLP, os preditores de 16 e 128 tokens e cada ciclo de refinamento. Componentes desativados na arquitetura são omitidos. O brilho usa escala logarítmica relativa à maior divergência observada.
- **Ablação adversarial** ordena grupos por divergência KL, remove a metade com menor influência individual e pesquisa restaurações conjuntas em escalas 0, 0,25, 0,5, 0,75 e 1. A busca alterna amostras aleatórias e mudanças de uma coordenada com semente 51. O ponto inicial também concorre. Repete a comparação com uma formulação diferente sem ajustar as escalas de novo. Uma divergência pequena sugere testar redundância em mais tarefas. A busca finita não prova que o grupo seja dispensável.
- **Memória por distância** testa o primeiro token com 1, 3 ou 10 dígitos distintos. O preenchimento consiste em repetições da palavra “texto”. O contexto exibido conta os tokens do prompt incluindo os marcadores. A opção longa acrescenta três distâncias, até cerca de 100 mil tokens.
- O acerto considera o primeiro token mais provável de todo o vocabulário. P é a média das probabilidades do token correto. CE é a perda média em nats. A divergência KL usa a distribuição completa como referência e é calculada sobre 1.024 tokens possíveis. O leitor executa todos os ciclos, sem saída antecipada. O estado é zerado entre exemplos.
- O JSON inclui os resultados, a identificação SHA-256 do arquivo e, na busca adversarial, os índices removidos e a máscara mais prejudicial encontrada. Os índices começam em zero e seguem a lista names. A análise não altera os pesos e não consome créditos do Colab.

É uma adaptação experimental em grupos funcionais inspirada em [Adversarial Ablation](https://asher.earth/blog/mechanistic_faithfulness). Não implementa DCP nem garante um circuito mínimo. A tarefa sintética não mede competência em conversas. Para repetir os testes de regressão, compile o leitor como abaixo e execute `python test_analysis.py`.

## No painel

- Treinar permite ajustar a saída da rede INT4 com SGD no Termux. Esse modo congela a rede base e adiciona uma matriz FP32 ao arquivo exportado. Cada passo usa uma amostra, com no máximo 128 tokens de resposta. Validação em até quatro exemplos. Arquivos ajustados exigem leitor beta 2 ou posterior.
- Conversar mantém o histórico no navegador, separado por modelo, e envia os tokens de resposta conforme são gerados. Limpe a conversa para começar um contexto novo.
- Modelos importa e exporta HJ51 e HJ41. O leitor V4 é exclusivo para inferência e aceita até 8.192 tokens. O número de parâmetros da V4 inclui o preditor de treino ausente na exportação. A exclusão de um modelo da lista não apaga seu checkpoint na pasta de treino.
- Dados recebe arquivos TXT com um registro por linha ou JSONL. O limite no painel é 24 MiB por arquivo. O conjunto de exemplo só contém dígitos. Para conversa geral forneça dados adequados.
- A pasta ~/.hierjepa5/data guarda modelos e execuções fora do diretório do aplicativo. Não apague essa pasta ao atualizar. Interrompa o treino com Pausar antes de fechar o processo. A retomada usa o estado local ou o Drive. O arquivo de inferência não contém o otimizador.

## Treino completo pelo painel

Encerre o servidor com Ctrl+C e use um dos comandos abaixo. No primeiro uso, a preparação do Ubuntu via proot-distro e dos pacotes pode exigir vários GB. Por padrão a distribuição é hier-colab, compartilhada com a V4. Os ambientes Python e os arquivos do aplicativo ficam separados.

- `hierjepa5 cpu` prepara o PyTorch no Linux e inicia o painel. Escolha Neste celular · rede inteira. Comece com 168 mil parâmetros.
- `hierjepa5 colab` prepara a CLI e inicia o painel. Selecione Google Colab, toque em Conectar e confira a autenticação no terminal. Use datasets que você pode enviar. A GPU pode consumir créditos. Pausar mantém a reserva. A conclusão solicita o encerramento da GPU após o download. Em caso de falha confira as sessões no Colab. O botão Recuperar busca uma exportação concluída, não acompanha um processo remoto em tempo real depois de perder a conexão. Evite iniciar outro treino sem conferir a sessão.
- No painel o contexto da rede inteira é fixo por execução. Use o script Python para o currículo progressivo. O cache V4 é opcional no notebook. O painel cria o próprio cache com os dados selecionados.

## Colab e Linux

O notebook contém o código de treino. O modo piloto é um exercício sintético em CPU. Para testar a rede de 50M use um runtime com GPU e selecione o modo de linguagem. O notebook busca o cache da execução anterior se ele foi preservado. Na ausência do cache, coloque train.jsonl e dev.jsonl em Meu Drive/HierJEPA5/dados. Cada linha contém um objeto como um dos seguintes, em UTF-8.

```json
{"text":"Texto de treinamento."}
{"messages":[{"role":"user","content":"Quanto é dois mais dois?"},{"role":"assistant","content":"Quatro."}]}
```

Use conjuntos separados e variados. A conversão reserva a validação antes de remover duplicatas exatas por primeira pergunta ou documento. O treino usa janelas de tokens empacotadas, possivelmente atravessando conversas. Não use dados sensíveis. Para estudos rigorosos separe também por fonte e meça em um teste independente.

Em Linux use Python 3.11 ou 3.12, NumPy e PyTorch 2.6 ou superior. Dentro da pasta HJ5

```sh
python -m pip install numpy torch
g++ -std=c++17 -O3 -fPIC -shared native.cpp -o libhj5.so
python verify.py
python train.py --out novo-piloto
python train.py --no-memory --out sem-memoria
python train.py --no-jepa --out sem-jepa
python bench.py novo-piloto/modelo.hj5 sem-memoria/modelo.hj5 sem-jepa/modelo.hj5
python prepare.py dados cache
python train.py --data cache --size 50M --steps 100 --contexts 512 --out primeira-serie --save 25
```

Retome com o mesmo comando e --resume. O estado inclui otimizador, RNG Python e passo. Para manter o cronograma, mantenha o total de passos. Use uma nova pasta para cada experimento. Cada salvamento substitui estado.pt nessa pasta. A exportação ocorre no fim do treino. A validação usa oito amostras determinísticas com até 2.048 tokens. Para uma comparação justa mantenha o contexto fixo e o mesmo conjunto.

## O que foi implementado

- Oito blocos de 736 canais na versão de 50.048.000 parâmetros. O piloto tem dois blocos de 64 canais. Mistura local com o token anterior e memória associativa linear causal, com chaves positivas, escrita seletiva e leitura normalizada por cabeça de 16 canais. Durante o treino há blocos triangulares de até 64 tokens. Na geração incremental o estado de cada camada tem tamanho fixo. É uma implementação própria, sem reprodução exata de Falcon ou GLT.
- Preditores de representações médias dos blocos seguintes de 16 e 128 tokens, com alvo destacado do gradiente. Ambos influenciam o cálculo dos logits. Penalização de baixa variância. O piloto usa exemplos curtos e, a cada dez passos, exemplos com preenchimento mais longo.
- Refinamento com pesos compartilhados, de 1 até 4 ciclos sorteados no treino. Na leitura móvel, saída antecipada se a probabilidade máxima atingir 0,95. O limiar é heurístico. Compare com --loops 1, --no-reg, --no-jepa e --no-memory em execuções independentes.
- Currículo experimental configurável com --contexts 512,2048,8192,16384,32768,65536,131072. Cada fase recebe aproximadamente a mesma quantidade de passos. Acima de 8192 aumenta o número de tokens por passo. A memória temporária do treino cresce com a sequência. Experimente cada tamanho em separado antes de iniciar uma série longa. Não há garantia de caber em uma A100 de 40 GB.

## Resultados locais

Uma semente, 400 passos por piloto. Resposta exata com fim de turno no leitor INT4. A pergunta contém um dígito, seguido de 0, 128 ou 1024 repetições da palavra “texto”. O teste mede cópia em condições simples, sem números concorrentes.

| Tokens de entrada | Completo | Sem memória | Sem JEPA |
|---|---:|---:|---:|
|24|10/10|1/10|10/10|
|408|10/10|1/10|10/10|
|3.096|2/10|1/10|1/10|

A arquitetura sem memória mantém a mistura do token anterior. Desativar JEPA remove o uso dos preditores e sua perda auxiliar. O teste sugere benefício da memória nessa tarefa. Não demonstra vantagem consistente do JEPA. Os modelos de controle podem ser recriados com os comandos acima.

O teste de 131.072 tokens só verificou execução e limite do leitor com pesos aleatórios e largura 16. O perfil 50M passou por um passo em CPU com dados sintéticos, validação e exportação. Não há modelo conversacional de 50M treinado neste pacote. O notebook, GPU e Android não foram testados em seus ambientes de destino.
