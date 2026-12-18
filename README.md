# HierJEPA 4 • beta 6

Aplicação local com três abas, opção de executar treinos no Google Colab por meio da CLI oficial, notebook alternativo e leitor C++ para os pesos V4. A linha estável permanece em main. As instalações, portas e os dados das duas versões ficam separados.

## Primeiro teste no Android

No Termux normal, fora da distribuição Linux, execute:

```bash
pkg install -y curl && curl -fsSL https://raw.githubusercontent.com/HenriqueIthallo/HierJEPA/beta-v4/install.sh -o ~/hj4.sh && bash ~/hj4.sh && hierjepa4
```

Abra http://127.0.0.1:8774 e toque em Conversar. O Ensaio-300 é uma rede de 123.712 parâmetros com pesos reais. A geração ainda é fragmentada. Para experimentar o treino anterior no celular, toque em Neste celular e Começar treino. Esse caminho usa V3, janela de 48 e CPU. Os arquivos .jepa continuam na área Avançado. Os arquivos .hj4 são de inferência, sem otimizador, e ficam em Modelos.

Para a integração remota, pare o servidor com Ctrl+C e execute no Termux:

```bash
hierjepa4 colab
```

A primeira abertura prepara um Ubuntu 24.04 isolado chamado hier-colab pelo proot-distro recente, instala compilador, Python e google-colab-cli 0.8.1. Requer rede e espaço para a distro e dependências. Se já tiver Ubuntu 24.04 instalado e quiser usar essa distribuição, use HIER_DISTRO=ubuntu hierjepa4 colab. Essa opção instala dependências nela. Não use proot dentro de proot. Para atualizar a beta execute hierjepa4 update com o servidor parado.

1. Espere o endereço local aparecer. Abra a mesma porta 8774. Selecione Google Colab e Conectar ao Google. Confira no terminal o link oficial. Cole o código de autorização somente no prompt da CLI local. Não o envie ao chat. A chave do cofre temporário é descartada no encerramento, então pode ser necessário autenticar novamente.
2. Escolha Teste leve, 3 passos e a base pequena. Confira as regras aplicáveis ao seu ambiente. Confirmar o início solicita a GPU escolhida (T4 por padrão), se disponível. A disponibilidade e a duração não são garantidas. Não existe cobrança ou compra implementada no aplicativo. O uso de recursos da conta é controlado pelo Google.
3. O painel envia código, corpus público, opções do treino e sinais de controle. Se usar o Drive, autorize no terminal. Os arquivos ficam em MyDrive/HierJEPA/ID. A montagem dá ao código da sessão acesso ao Drive. Confira o código antes de aceitar. Sem Drive, a cópia de treino fica em disco temporário. Não monte seu Drive em ambientes não confiáveis.
4. Depois da preparação, a máquina treina até a meta ou até receber a pausa. A conexão do telefone é necessária para enviar a pausa, acompanhar, obter a exportação e encerrar a máquina. Confira a confirmação da pausa e o último passo salvo. Uma máquina reservada pode continuar consumindo recursos.
5. Para retomar a execução mais recente, use Continuar. Em caso de VM perdida, use Verificar sessão perdida, depois Continuar com o Drive. Iniciar outro treino substitui o ponteiro do painel para a sessão anterior. Guarde o ID. Ao mudar de sessão, preserve os dados e versões. Arquivos grandes podem exceder limites de transferência da CLI.

## Usar uma máquina aberta com a CLI • experimental

Se a reserva pela CLI falhar após preparar a troca, deixe apenas um notebook vazio e ocioso conectado à GPU desejada na mesma conta. Não rode células de treino. No Termux, com o servidor local parado, execute `hierjepa4 update && hierjepa4 colab`. Recarregue a página. Se houver uma sessão antiga no painel, confirme primeiro se ela terminou pelo Colab e use **Verificar sessão perdida** apenas se realmente acabou.

Com a cópia já verificada, nenhuma sessão local ativa e o treino incompleto, escolha a GPU no formulário e toque em **Vincular A100 aberta à CLI** (ou a GPU correspondente). Confira o terminal. Após a confirmação do vínculo, pressione **Continuar** e autorize a montagem do Drive se solicitada. Acompanhe o passo nos logs do HierJEPA. Não use outro treino na mesma pasta.

A integração usa funções internas de google-colab-cli 0.8.1. Só registra no armazenamento local da CLI uma máquina da conta autenticada, sem alias local e com correspondência única de GPU. Não importa código do notebook. O treinamento usa os comandos normais de montagem, envio, execução e download. A disponibilidade dos comandos depende do runtime e da versão. O vínculo não garante que o Colab aceite a execução. O modo vinculado não encerra a máquina automaticamente. Ao terminar, confira o download, desvincule e encerre a sessão pelo Colab para evitar consumo adicional. Testes offline com sessões de teste em `python tests/test_link_cli.py`.

## Trocar de GPU no Colab pela beta 5

1. Em um treino salvo no Drive, toque em **Pausar**. Aguarde a confirmação do passo salvo e o fim do download dos pesos. Mantenha a máquina reservada.
2. Para atualizar da beta 4, use Ctrl+C no servidor local. No Termux normal rode `hierjepa4 update && hierjepa4 colab`. Recarregue a página, confirme 4.0 β5 e conecte a mesma conta se solicitado.
3. Em **Google Colab**, toque em **Preparar troca de GPU**. Isso verifica o checkpoint e grava uma cópia dos dados tokenizados em `MyDrive/HierJEPA/<execução>/cache-v5`. Reserve mais quatro bytes por token de treino e validação, além dos checkpoints. Os dados tokenizados podem ser decodificados. Mantenha a pasta privada. Em caso de erro preserve a máquina e confira o espaço disponível e a montagem do Drive.
4. Após a verificação, escolha T4, L4 ou A100 e **Continuar**. A confirmação libera a máquina anterior antes de solicitar a nova. A reserva pode falhar. Se necessário confira as sessões do Colab e retome pelo Drive com outra GPU. Não inicie dois treinos na mesma pasta.
5. Autorize a montagem no terminal se solicitado. Confira o dispositivo recebido, a mensagem de retomada e o avanço do passo. A CLI solicita uma nova sessão própria. A seleção em um notebook avulso não troca o hardware da sessão da CLI.

AdamW fundido vem habilitado em CUDA e pode ser desligado em **Desempenho e salvamento**. A mistura de estados usa addcmul e ignora deslocamentos que só produziriam zeros. A medição automática nos logs usa passos reais por faixa de contexto após pelo menos dez passos e cinco segundos. Compare médias com contexto semelhante. O ganho depende da máquina. A troca de precisão pode alterar a trajetória numérica.

Em **Estimar unidades do Colab**, informe a tarifa individual exibida pelo Google. O cálculo multiplica as horas restantes pela tarifa, sem consultar saldo ou contratar recursos. O campo é local e limpa ao mudar a GPU. A projeção exclui o tempo de migração e pode mudar quando o contexto aumentar.

Teste offline com NumPy e PyTorch instalados usando `python tests/test_beta5.py`. Compara a retomada em outra pasta com a execução contínua em CPU e rejeita dados corrompidos. Não consome unidades.

## Atualizar da beta 3 sem começar de novo

1. Toque em **Pausar** e aguarde **Pausado • máquina ainda ativa**. Confira o passo salvo. Mantenha a máquina do Colab ativa.
2. Pare somente o servidor local com Ctrl+C. No Termux normal, rode `hierjepa4 update && hierjepa4 colab`. Reabra http://127.0.0.1:8774 e confira **4.0 β4**.
3. Toque em **Reconectar ao Google** e use o novo código apenas no terminal. Use a mesma conta e autorize a montagem do Drive se a execução original usava Drive.
4. Toque em **Continuar**. Confira a mensagem **Retomando do passo**. O formato .hj4 serve para conversar. A retomada usa o arquivo .pt e o comprovante .ok da pasta de treino.

## Se a rede cair

A beta 5 inicia um único treino no kernel do Colab. O modelo continua em memória durante as validações. O telefone pode se desconectar sem precisar disparar outro bloco a cada dois minutos. A execução só continua enquanto o Google mantiver o processo e a máquina ativos. Consulte os [limites do Colab](https://research.google.com/colaboratory/faq.html). Os limites podem interromper um treino longo. O painel não cria outra máquina automaticamente.

Quando o fluxo de saída falha, o painel tenta buscar o estado da execução pela CLI. São até seis tentativas consecutivas. Ao recuperar a rede, reabra a página e, se necessário, use **Acompanhar sessão** ou **Reconectar ao Google**. O painel recupera até 200 eventos recentes e verifica o identificador da tentativa. Se a máquina realmente terminou, confira a cópia no Drive e use **Verificar sessão perdida** antes de **Continuar**. Sem Drive, perder a máquina perde os checkpoints remotos.

**Pausar** envia uma solicitação à execução atual. Sem rede, não conte com a pausa até receber confirmação. O salvamento aguarda o passo em curso ou o término da preparação. A exportação para o celular ocorre ao pausar ou terminar. Ao atingir a meta, o painel tenta encerrar a máquina depois de baixar e verificar o modelo. Se o telefone estiver offline ou houver falha, verifique a máquina no Colab. Pausar mantém a reserva.

## Desempenho e salvamento

Em **Treinar → Google Colab**, as opções aparecem antes de começar ou continuar.

- **Automática** seleciona FP16 com GradScaler na T4, BF16 em GPUs mais recentes compatíveis e FP32 na CPU. FP32 também pode ser escolhido para investigar instabilidade.
- **Salvar progresso** oferece 2, 5, 10 ou 15 minutos entre salvamentos. O padrão é 5. Os dois checkpoints mais recentes são mantidos. O tempo inclui possíveis atrasos de validação, sincronização e gravação.
- **Comparar torch.compile** é opcional. Consome tempo da máquina para comparar os mesmos dados com e sem compilação a cada mudança de contexto. Não altera os pesos durante a comparação.
- O painel mostra a precisão, o microlote, a média da execução e o pico de memória alocada. A utilização vem de amostras do nvidia-smi quando disponível. A estimativa usa o ritmo desde o início do laço de treino, incluindo os salvamentos anteriores.

## Acompanhar o treino

Em **Treinar → Google Colab**, veja a fase atual, o horário das mensagens, o passo observado e o último passo com checkpoint confirmado. A seção **Logs do Colab** mostra até 200 eventos recentes, com filtros, rolagem opcional, cópia e exportação do filtro atual. Login e autorizações ficam no terminal. Confira o TXT antes de compartilhá-lo. Em **Desempenho**, expanda **Mais métricas** para ver GPU, memória, lote, contexto e outras leituras disponíveis. A curva mostra até 240 amostras recentes. Validação aparece apenas quando medida.

O painel consulta o servidor local a cada 1,6 s enquanto a página está visível. O treinador emite os primeiros passos, amostras em intervalos de cerca de 3 s e os checkpoints. Se ficar silencioso, o processo da máquina tenta emitir um sinal a cada 15 s. Um sinal confirma comunicação, sem garantir avanço. Após 40 s sem sinal, confira a sessão. A rede e a própria CLI podem atrasar a saída. O histórico recente fica em `cloud4/monitor.json` na pasta de dados local e recomeça ao iniciar outro treino.

**Abrir no Colab** usa [colab url](https://github.com/googlecolab/google-colab-cli) para abrir uma página vazia conectada à mesma máquina. Use a mesma conta e mantenha o link privado. Não reinicie o ambiente nem execute outro treino. Em **Arquivos**, abra a pasta da execução em `/content`. O arquivo temporário `atividade.log` registra etapas e medições em UTC, com rotação em 1 MiB. Atualize ou reabra o arquivo para reler. Após o primeiro salvamento, `metrics.jsonl` e `status.json` ficam na subpasta `job` ou, se autorizado, em `/content/drive/MyDrive/HierJEPA/ID`. O histórico do terminal não aparece automaticamente no notebook.

Na beta 2, para obter o link enquanto a máquina está ativa, abra outra aba do Termux e execute o seguinte na instalação padrão.

```bash
sessao=$(python -c 'import json,pathlib;print(json.loads((pathlib.Path.home()/".hierjepa4/data/cloud4/job.json").read_text())["session"])')
[ -n "$sessao" ] && proot-distro login hier-colab -- /root/.hier-linux/env/bin/colab url -s "$sessao"
```

## Alternativa quando o proot ou o login falhar

[Abrir o notebook no Colab](https://colab.research.google.com/github/HenriqueIthallo/HierJEPA/blob/beta-v4/HierJEPA.ipynb). Rode as células em ordem. O padrão é um teste curto. Exporte mobile.hj4 e importe no painel local em Modelos. A CLI não é necessária para esse caminho.

## Limites da beta

A CLI oficial declara Linux e macOS. A execução real no Android via proot, o cofre, o login, a montagem, as transferências grandes e a execução em GPU ainda precisam de validação no dispositivo e na conta do usuário. Nenhuma conta foi conectada durante a construção. A interface só recebe estados confirmados dos processos. A área de treino remoto gerencia uma execução por vez.

Arquitetura experimental nova de contexto longo, sem atenção e sem destilação. O controle V3 continua separado. Não há conversão automática V3 → V4. Não implementamos todas as hipóteses do plano. Consulte [notas técnicas e medições](docs/BETA4.md), [atribuição do UltrachatBR](docs/CONVERSAS.md) e [código da CLI](https://github.com/googlecolab/google-colab-cli).
