# HierJEPA 4 • engenharia e validação

## Arquitetura

O limite da V3 e a recorrência serial tornam cara a reprodução exata em GPU. A V4 testa um aluno diferente com 13 blocos residuais causais e defasagens de 1, 2, 4 até 4.096. Cada bloco lê o estado do bloco anterior no instante atual e um estado passado desse mesmo bloco anterior, ponderado por uma porta sigmoide por canal. Aplica RMSNorm, transformação linear e tanh com residual 0,1. Campo receptivo máximo de 1 + soma das defasagens = 8.192 tokens. O leitor C++ mantém buffers circulares e aceita até 8.192 posições no total. A interface reserva no mínimo 64 posições para a resposta. Campo receptivo não garante recuperação.

O tokenizer BPE de 1.024 símbolos vem de dialogos.jepa. Sem transferência de pesos de linguagem. A matriz de entrada é compartilhada com a saída. A CE ignora os turnos do usuário. Um preditor linear compartilhado usa o último estado de um bloco para prever a média normalizada dos estados do próximo, com alvo sem gradientes. Tamanhos 16 e 128, MSE média com peso 0,08. Esse alvo contextual também vê o prefixo. É uma adaptação experimental. Os logits causais não leem o alvo. Ainda faltam ablações de SIGReg, delta, MoE, recirculação, INT, quatro vias e quantização nessa nova rede.

Usamos AdamW, clipping, FP16 com GradScaler na T4, BF16 quando disponível nativamente em GPUs CUDA compatíveis e FP32 em CPU. 8.192 posições por atualização na receita padrão. Para mais de quatro passos o currículo progride de 512 a 2.048 e 8.192. A contagem inclui perguntas, tokens especiais e repetições. Os passos curtos usam janela completa. O microlote é ajustado à memória disponível, com acumulação de gradientes. Dividir o lote não resolve a memória de uma sequência longa. O painel limita opções ao alvo de 50M. Os tamanhos maiores do código Python são experimentos não validados e não abrem no leitor móvel.

## Dados

A base usa o recorte de 12 mil conversas, reservando teste e validação antes de deduplicar perguntas normalizadas. Acrescenta 1.500 multiplicações e 1.500 exercícios de saída Python gerados por regras. A opção expandida procura até 100 mil diálogos adicionais de [UltrachatBR](https://huggingface.co/datasets/recogna-nlp/UltrachatBR), 20 mil documentos de [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) por_Latn e 3 mil de [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), com filtros básicos, mais o treino de [GSM8K](https://huggingface.co/datasets/openai/gsm8k). As fichas de UltrachatBR e GSM8K indicam MIT. As coleções FineWeb indicam ODC-By, com direitos próprios do material original. Usar para pesquisa e preservar as atribuições. Os dados adicionais são lidos do Hugging Face e não são redistribuídos aqui.

A amostragem usa janelas do fluxo concatenado com marcadores, permitindo cruzar fronteiras. Há deduplicação exata parcial, sem garantia contra paráfrases ou contaminação entre fontes. Revisões externas podem mudar. Um hash diferente bloqueia a retomada para evitar troca silenciosa. O cache é local à VM. O modo expandido pode gastar bastante tempo com download e tokenização. Não representa 1 bilhão de tokens distintos. Não há garantia de fluência após qualquer quantidade de passos.

## Resultados locais, CPU Linux

- Ensaio-300: 2.457.600 posições processadas. CE de validação 5,4621 no passo 100 e 4,6679 no 300, em uma janela fixa de 8.192. É um diagnóstico pequeno, não uma medida global. A amostra de texto continua fragmentada.
- A entrada de 8K passou no teste de causalidade. Maior diferença absoluta de logits PyTorch e C++ nas posições verificadas de um modelo aleatório de teste, aproximadamente 0,00000101. Os gradientes foram finitos. Retomar gerou exportação idêntica no teste determinístico. O checkpoint corrompido foi descartado.
- Recuperação de dígito no Ensaio-300: 1 acerto em dez em cada distância de 512, 2.048, 4.096 e 8.000 tokens. Sem evidência de memória útil de longo alcance.
- Perfil de 50.150.976 parâmetros: apenas uma atualização real de 8.192 tokens em CPU. Não há modelo de 50M pronto para conversa.
- Piloto de 934.752 parâmetros: três passos no cache de amostra com 100 conversas extras, 20 documentos e 10 itens GSM8K. A ingestão da coleção inteira não foi validada.
- Testes de painel em Chromium 360 × 800 em Linux. A CLI 0.8.1 foi instalada em ambiente virtual e as opções dos comandos conferidas. Sem login, consumo remoto ou medição de GPU.

## Reproduzir com Python e PyTorch no Linux

Execute a partir da raiz. Use Python 3.12, PyTorch e NumPy. O módulo datasets é necessário apenas para ampliação.

```bash
bash build.sh
python v4/train.py runs/a --cache runs/dados --steps 300
python tests/check4.py runs/dados
python tests/memorizar.py
python tests/retencao.py
python v4/train.py runs/grande --cache runs/dados --profile 50M --steps 1
```

O teste de 50M exige bastante memória. Nunca carregue checkpoints de treino desconhecidos no Drive. Não use arquivos .hj4 como arquivos de retomada. Logs brutos em docs/v4-*. O treino completo de 1B e a comparação com Transformers ainda não foram feitos.

## Monitor da beta 3

Em Linux, o teste de integração executou o código de um bloco em CPU com o cache pequeno, desativando somente a exigência de GPU do script remoto. Em Chromium a 360 px, houve leitura de progresso no passo 3 de 150 antes de o processo terminar. No final, a interface confirmou o passo 150, CE de treino 5,063 e CE de validação 5,093. O teste também conferiu a exportação SHA-256, o registro temporário, a recarga de página, a troca de gráfico, os filtros e o TXT, com inspeção de largura a 320 px. Trata-se de uma verificação do monitor. Não foi medido desempenho em Colab.

Para repetir os testes, use Python 3.12, PyTorch e NumPy com o motor local compilado. Execute a partir da raiz.

```bash
python tests/test_monitor.py
python v4/data.py local/cache-pequeno
python tests/test_monitor.py local/cache-pequeno
python tests/check4.py local/cache-pequeno
```

## Beta 4 • treinamento contínuo

O processo do Colab permanece em primeiro plano durante um único comando da CLI. Não há serviço externo de controle. O monitor recebe eventos pelo fluxo do processo e usa arquivos do próprio runtime para recuperar leituras após interrupção do fluxo. Cada tentativa tem um identificador e um marcador de pausa próprios. O processo mantém uma trava exclusiva no diretório da execução durante o treino. O encerramento do runtime, a expiração da conta e a disponibilidade de GPU permanecem sob controle do Colab. O ciclo de recuperação só consulta a sessão existente.

Cada passo usa as mesmas janelas sorteadas pelo índice global da atualização. Enquanto o modelo processa um lote, uma thread prepara o próximo em memória de CPU, fixada para transferências CUDA. O lote lógico continua em 8.192 posições. Para decidir o primeiro microlote, o motor usa uma estimativa conservadora da memória livre. Se faltar memória no forward ou backward, descarta os gradientes parciais e repete a mesma amostra com menos sequências. A CE é ponderada pela quantidade de posições supervisionadas e a perda latente pelo número de sequências. O motor não divide uma única sequência. Falhas na atualização do otimizador ou na validação exigem retomar o último checkpoint válido.

Em FP16, o motor desfaz a escala antes de limitar o gradiente. Se o gradiente não for finito, reduz a escala e tenta o mesmo passo até oito vezes. O checkpoint inclui a escala e o estado do AdamW. Checkpoints anteriores sem escala são aceitos com escala inicial nova. Os hashes da configuração, dados e BPE precisam corresponder. O ajuste de precisão pode mudar a trajetória numérica.

O benchmark opcional mede a mediana das últimas três de cinco chamadas de forward e backward para cada modo. Verifica perdas e normas dos gradientes com tolerância relativa de 2% e absoluta de 0,0002. Seleciona o modo compilado quando o tempo mediano cai mais de 3% e os controles passam. Esse critério não inclui a amortização da compilação. Em caso de falha, tenta a execução normal. A comparação não mede a qualidade linguística.

### Testes locais desta versão

- Em CPU Linux, a retomada de um checkpoint do perfil 50M avançou do passo 1 para o 2, com validação, gravação, verificação e releitura do AdamW. Esse teste usou o cache pequeno do projeto.
- No perfil teste em FP32, um passo da beta 3 seguido de cinco da beta 4 produziu pesos, estado do otimizador e exportação idênticos aos seis passos sem interrupção da beta 4.
- Na comparação opcional em CPU, perfil teste, contexto de 8.192, a mediana foi 91,8 ms no modo normal e 70,9 ms no compilado. A primeira chamada compilada levou 44,2 s. São leituras pontuais dessa máquina. Nenhum ganho na T4 foi medido.
- A suíte offline verificou divisão do lote com máscaras desiguais, leitura repetida do registro sem duplicação, execução sem leitor de saída, pausa por arquivo e retomada. O transporte nessa suíte é o sistema de arquivos local. Login, queda real de rede, Drive, T4, GradScaler em GPU e transferência pela CLI em Android precisam de verificação em dispositivo.

Acrescente aos testes da seção anterior os comandos abaixo. O segundo executa o benchmark opcional e requer um diretório novo para medir desde o primeiro passo.

```bash
python tests/test_beta4.py local/cache-pequeno
python v4/train.py local/ensaio-compile --cache local/cache-pequeno --steps 3 --compare
```
