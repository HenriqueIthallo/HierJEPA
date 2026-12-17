# JEPA Language Lab · Termux 1.0

Treine no próprio aparelho, sem conta, chaves ou servidor remoto. O Python serve o painel em 127.0.0.1 e chama o motor C++17 em CPU pela biblioteca ctypes. Após instalar Python e Clang, a rede, os dados e o painel funcionam offline.

## Instalação no Android

Salve JepaLab.zip na pasta Download. No Termux, execute termux-setup-storage se ainda não concedeu acesso e aceite a permissão do Android. Em seguida rode um comando de cada vez.

    pkg update
    pkg install -y python clang unzip
    unzip -qo "$HOME/storage/downloads/JepaLab.zip" -d "$HOME"
    bash "$HOME/JepaLab/iniciar.sh"

O primeiro início compila a biblioteca e descompacta as conversas no diretório privado do Termux. Não tente compilar na pasta de armazenamento compartilhado. Abra http://127.0.0.1:8765 no navegador do mesmo aparelho. Mantenha o Termux aberto. O aplicativo não envia dados para a internet. Não exponha o servidor na rede.

Para abrir novamente, use bash "$HOME/JepaLab/iniciar.sh". Para mudar a porta, rode PORT=8770 bash "$HOME/JepaLab/iniciar.sh" e abra http://127.0.0.1:8770. Evite iniciar duas cópias na mesma pasta. Em caso de erro de permissão na pasta Download, use termux-setup-storage. Verifique o nome real com ls "$HOME/storage/downloads".

## Primeiro treino

1. Abra Treino. O painel inicial mostra um checkpoint real de 5.000 passos treinado no computador. O gráfico do modelo de conversas mostra a última fase da sessão.
2. Para reaproveitar esses pesos, toque em Continuar. Mantenha Conversas PT-BR · 12k e Instruções + JEPA. Comece com 100 passos adicionais e taxa 0,0005. Confirme em Iniciar treino. A sessão nova preserva o arquivo anterior e reinicia a curva da taxa.
3. Para começar com pesos aleatórios, escolha Novo treino. Use Leve ou Debug para testar o aparelho. Compacto usa BPE e pode levar mais tempo. Experimente lote 3, janela 64 e 1 loop. O modo Instruções usa apenas a perda textual mascarada. Instruções + JEPA soma a previsão de um trecho da resposta e a regularização SIGReg.
4. Veja a perda medida e o passo salvo. Pause antes de gerar ou trocar modelos. Retomar recupera a meta interrompida e conserva o passo do agendador. O botão Salvar grava ao concluir a atualização corrente. O servidor também salva no início, a cada 250 passos ou cerca de 40 segundos, ao pausar e ao concluir.
5. Em Gerar, mantenha Formato de instrução habilitado para o modelo de conversas. Os textos são amostras numéricas do modelo, que ainda pode inventar palavras ou fatos. Não é um assistente confiável. O histórico guarda até 15 amostras neste navegador. Continuar texto usa a pergunta e o texto anterior como novo prompt.
6. Em Modelos, exporte o .jepa para Downloads. É uma cópia com pesos, momentos AdamW, configurações e tokenizador. O arquivo não contém seu corpus particular. Se mudar de aparelho, importe primeiro os mesmos dados originais e depois os pesos. SHA-256 detecta corrupção, sem autenticar a procedência.
7. Para desligar, pause e aguarde a confirmação de salvamento. No Termux, use Ctrl+C. O Android pode interromper o processo em segundo plano. Não há garantia de execução com tela apagada. Se o aparelho aquecer ou ficar lento, faça uma pausa e diminua a janela e o tamanho do modelo.

## Dados já incluídos

- Conversas PT-BR · 12k. Recorte de UltraChatBR, sintético e traduzido. A partição de treino tem 10.800 conversas, a de validação 600 e a de teste 600. São duas rodadas completas por conversa. Consulte docs/CONVERSAS.md. Não precisa baixar a base separada.
- Português GSD. Frases de blogs e notícias. Extração dos campos text da base Universal Dependencies Portuguese-GSD, com remoção de duplicatas e linhas menores que 16 caracteres. Mantidas as partições de origem. 9.574 / 1.199 / 1.191. Atribuição e licença do treebank em docs/UD-GSD.md e docs/UD-GSD-LICENSE.txt. Esta extração mantém CC BY-SA 4.0. O README da fonte ressalva os direitos dos textos subjacentes. Fonte em https://github.com/UniversalDependencies/UD_Portuguese-GSD
- Dom Casmurro, Machado de Assis. Texto literário de domínio público, grafia histórica, dividido por capítulo. 132 / 8 / 8. Removidos capa, sumário e marcações de ênfase. Edição digital número 55752, https://www.gutenberg.org/ebooks/55752 . Transcrição creditada a Laura Natal Rodriguez e Marc D'Hooghe.

Para reproduzir os dados básicos rode python reproduzir_dados.py PASTA a partir da raiz instalada. PASTA precisa conter original.txt da edição digital e ud/pt_gsd-ud-{train,dev,test}.conllu. Verifique os hashes em docs/SHA256.txt. Para o recorte conversacional veja docs/CONVERSAS.md.

## Seus dados

Em Dados, toque em Importar e selecione UTF-8 com até 16 MiB por arquivo e ao menos 10 linhas distintas. Em TXT cada linha é um documento. Em JSONL use um objeto por linha. Exemplos de formato:

    {"input":"Qual é a capital de Minas Gerais?","output":"Belo Horizonte."}
    {"a":"A caixa contém uma chave.","b":"Há uma chave dentro da caixa."}

Use o primeiro formato em Instruções, o segundo em Duas vistas. A opção Texto causal prevê o próximo token. Híbrido usa CE + futuro ou CE + pares. O modo JEPA futuro e o modo Duas vistas treinam apenas representações. O decoder não aprende a escrever nesses modos isolados. Os dados pessoais e checkpoints ficam em local/. Para remover todos os dados, faça backups antes de desinstalar.

## Implementação e limites

O modelo principal usa encoder seletivo, memória recorrente, RMSNorm, processador latente de pesos compartilhados, decoder GRU e tabela de saída compartilhada. O preditor JEPA existe à parte. Não há Transformer, atenção, professor, destilação ou API de geração. SIGReg usa projeções gaussianas de norma unitária, quadratura de 17 pontos entre -5 e 5 e recomputação por exemplo. Os dois lados usam um único encoder. A perda preditiva interrompe o gradiente do alvo, preservando o gradiente de regularização. A versão móvel guarda os vetores finais de cada vista, sem reter o grafo de todos os exemplos ao mesmo tempo.

O modo conversacional sorteia uma das duas rodadas por amostra. O treino tem contexto truncado. Em janelas internas, parte da resposta pode servir como contexto para a continuação. A entropia cruzada pontua exclusivamente tokens de resposta e o fim. No modo com JEPA o trecho posterior também serve de alvo latente. Como a amostragem é aleatória com reposição, passos não equivalem a épocas completas.

O backend executa em CPU FP32, um exemplo de cada vez, com lote lógico acumulado. Para esta versão, o limite de execução é de 10,5 milhões de parâmetros principais. Perfis maiores servem como estimativa. Comece pequeno. Tempos e uso de RAM variam conforme aparelho, versão do Android e demais aplicativos. O estimador mostra os quatro vetores FP32, sem temporários, corpus ou Android. O tokenizador BPE aprende em uma amostra de até cerca de 120 mil caracteres da partição de treino ao criar o modelo pelo painel. Pode escolher um vocabulário menor que o máximo se acabarem os pares frequentes. O modo bytes contabiliza bytes como tokens. Não compare diretamente perplexidades com tokenizadores diferentes.

O servidor local cobre o treinamento e inferência solicitados no celular. Não implementa toda a plataforma de pesquisa do PDF. WebGPU, treino misto, quantização, MoE, baselines comparativos, importação direta de repositórios externos e PWA não estão incluídos. O painel exige o servidor em execução. As telas de arquitetura e console ficam integradas a Novo treino e ao botão no topo. A PCA e o cosseno são exploratórios.

## Testes e reprodução

    bash build.sh
    python tests/check.py
    clang++ -std=c++17 -O2 tests/grad.cpp -o verificar_grad
    ./verificar_grad

Em Linux com GCC use g++ no lugar de clang++. Os registros e o protocolo estão em docs/. Os scripts treinar_exemplo.py, treinar_dialogos.py e treinar_hibrido.py reproduzem os treinos dos modelos incluídos. Use uma cópia separada do projeto, pois eles regravam os exemplos. Execute primeiro treinar_dialogos.py e depois treinar_hibrido.py. Os resultados binários podem diferir entre implementações da biblioteca C++, compiladores e versões de Python. O usuário não precisa rodar esses scripts para usar o painel.

