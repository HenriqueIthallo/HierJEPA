# Hierarchical Language JEPA V2 • Termux

Laboratório de pesquisa em português. O modelo inicial é um experimento pequeno que ainda produz fragmentos. O treinamento e a geração funcionam na CPU e não usam APIs externas ou destilação.

## Instalação

Salve HierJEPA-V2.zip em Download. No Termux, conceda acesso uma vez com `termux-setup-storage`. Execute as linhas abaixo. O comando de extração preserva arquivos que já existem.

    pkg install -y unzip
    cd "$HOME"
    unzip -n ~/storage/downloads/HierJEPA-V2.zip
    bash HierJEPA/iniciar.sh

Abra http://127.0.0.1:8766 no aparelho. O script instala Python e Clang se necessário e compila o motor. A primeira instalação pode precisar de internet. O processamento posterior dos dados incluídos é local. Para reabrir, use `bash ~/HierJEPA/iniciar.sh`. Pare o servidor com Ctrl+C após pausar e confirmar o salvamento. Use `PORT=8770 bash ~/HierJEPA/iniciar.sh` se a porta estiver ocupada.

A distribuição alternativa HierJEPA-V2.sh já contém o ZIP. Para ela basta `bash ~/storage/downloads/HierJEPA-V2.sh`. Use apenas um formato. O instalador escolhe outro diretório se encontrar uma cópia modificada. Anote o caminho mostrado. Em ambos os formatos use a pasta privada do Termux para compilar.

## Primeiro experimento

1. A sessão HierJEPA PT-BR carrega hier.jepa com 1.000 passos. Em Gerar, teste uma pergunta curta com Formato de instrução. As estratégias além do decoder original têm custo extra. Para comparar mantenha semente, temperatura e orçamento fixos. O histórico local do navegador contém até 15 saídas. Apagar o histórico e limpar a conversa são operações separadas.
2. Continuar cria uma sessão derivada dos pesos e momentos atuais. Em Novo treino o modelo começa aleatório. Comece com Compacto, 100 passos, contexto 48, lote 4, 1 loop, escalas 4 e 16, taxa 0,002, uma thread, FP32. Para testar o aparelho experimente 60% de tempo ativo. O sistema dorme entre passos, sem impor frequência à CPU. Threads adicionais atuam no AdamW. O indicador de CPU mede tempo do processo em relação ao tempo de parede e pode ultrapassar 100%.
3. Para comparar o efeito da hierarquia use a mesma configuração e troque a duração do segmento para 0. Para isolar o objetivo textual selecione Instruções. Para texto sem rótulo escolha Híbrido. Duas vistas requer objetos com campos a e b. O gráfico só altera a métrica exibida.
4. A validação usa amostras fixas de dev, em geral quatro lotes. O arquivo de exemplo usou oito. Métricas com tokenizadores, máscaras ou dados diferentes não são comparáveis. Reserve o teste final para uma decisão já tomada.
5. Pause antes da inferência. Em Modelos exporte a sessão .jepa antes de desinstalar o Termux. Importe arquivos V1 por essa mesma tela. O modelo continua na arquitetura original. Os novos pesos hierárquicos exigem um novo treino. Para retomar um conjunto personalizado, guarde e reimporte também os dados originais pelo mesmo método. A pasta ~/JepaLab da V1 permanece separada.
6. A previsão de duração usa a média de tempo por passo dos registros recentes. Validação, compilação, gravação e mudanças térmicas podem aumentar o tempo. O limite térmico em 0 fica desativado. Acima de zero exige sensor de CPU/SoC legível. Se o Android restringir os sensores, o painel informa indisponibilidade e o treino com limite térmico falha de forma explícita. Android pode suspender o processo em segundo plano.
7. Em Latentes compare pelo menos quatro frases e inclua controles com palavras parecidas e sentidos diferentes. O plano pode coincidir entre frases curtas por ainda estar no primeiro ciclo. O resultado de PCA varia com as frases incluídas.

## Dados e privacidade

O recorte UltraChatBR contém conversas sintéticas traduzidas, duas rodadas, 10.800/600/600 por partição. Atribuições e limitações em docs/CONVERSAS.md e nas fichas de licença. GSD e Dom Casmurro usam as fontes descritas em docs/MANUAL-V1.md, seção de dados. A licença CC BY-SA 4.0 do GSD permanece aplicável ao recorte. O histórico da V1 em docs não orienta a instalação V2.

A tela Dados aceita TXT, JSON e JSONL até 16 MiB. Use um documento por linha ou uma lista JSON. Exemplos de objetos são `{"input":"pergunta","output":"resposta"}` e `{"a":"primeira vista","b":"segunda vista"}`. Mínimo de dez grupos. Para conjuntos grandes, na pasta instalada execute uma das opções abaixo com o treino pausado e atualize o navegador.

    python importar.py caminho.jsonl
    python importar.py caminho.parquet
    python importar.py gsm8k
    python importar.py mbpp

A CLI lê TXT, JSONL e Parquet em fluxo, usando SQLite temporário para deduplicar e ordenar. Parquet exige pyarrow instalado separadamente e não foi testado no Android. Listas JSON usam RAM proporcional ao arquivo. Limite de 65.536 caracteres por campo na CLI. Os índices de treino ocupam oito bytes por linha, além de caches, dados temporários e buffers. Não medi a escala de bilhões de tokens. A divisão é própria por hash ordenado, aproximadamente 80/10/10. Reimportar um corpus expandido pode alterar grupos. Evite misturar partições de versões diferentes.

Os dois últimos comandos acessam o GitHub externo somente por solicitação. GSM8K (Cobbe et al., MIT, https://github.com/openai/grade-school-math) usa train em inglês para matemática e raciocínio. MBPP (Austin et al., CC BY 4.0, https://huggingface.co/datasets/google-research-datasets/mbpp) usa os IDs 601–974 do treino para programação em inglês. A conversão reorganiza pergunta e resposta e subdivide o treino oficial. Código de terceiros é texto, nunca executado. URLs e esquemas conferidos na web. O download pelo Termux não foi medido. O pacote contém as conversas e textos PT-BR offline.

HTTP restrito a loopback. Há verificação de Host e de origem e um token local nos POSTs. Não exponha a porta ou compartilhe o diretório local. Pesos, arquivos e histórico ficam sem criptografia adicional. As somas SHA-256 verificam integridade, sem autenticar a autoria. Os arquivos .jepa são binários com metadados JSON, pesos e estado do otimizador. A retomada usa gravação completa temporária, fsync e substituição com uma versão anterior .prev. Ao abrir um checkpoint danificado o servidor tenta a cópia anterior. A gravação é periódica e integral, sem deltas de pesos.

## Reprodução

Dentro de HierJEPA, após a instalação, rode:

    bash testar.sh
    python benchmark.py 160
    python benchmark.py --cpu
    python avaliar.py
    python quant.py

O treino original pode ser repetido em uma cópia separada com `python train_v2.py 1000`. Esse comando regrava hier.jepa. Os scripts treinar_* são da V1 e também gravam modelos de exemplo. Os testes de navegador opcionais precisam de Playwright e Chromium no computador, uma sessão limpa e servidor V2 ativo. Defina CHROMIUM com o caminho do executável e rode tests/mobile.py fora da pasta dos seus dados. Não rode testes de interface na instalação com trabalhos em andamento.

Consulte docs/PESQUISA.md, docs/ARQUITETURA.md e docs/RESULTADOS.md. Configurações em perfis.json, geradas com jl.PRESETS. A definição efetiva para novos modelos está em jl.py e no formulário web.
