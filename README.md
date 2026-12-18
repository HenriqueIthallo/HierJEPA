# HierJEPA 4 • beta de testes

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
2. Escolha Teste leve, 3 passos e a base pequena. Confira as regras aplicáveis ao seu ambiente. Confirmar o início solicita uma T4, se disponível. A disponibilidade e a duração não são garantidas. Não existe cobrança ou compra implementada no aplicativo. O uso de recursos da conta é controlado pelo Google.
3. O painel envia exclusivamente código e corpus públicos da distribuição. Se usar o Drive, autorize no terminal. Os arquivos ficam em MyDrive/HierJEPA/ID. A montagem dá ao código da sessão acesso ao Drive. Confira o código antes de aceitar. Sem Drive, a cópia de treino fica em disco temporário. Não monte seu Drive em ambientes não confiáveis.
4. A preparação dos dados acontece antes dos blocos e pode demorar. A pausa aguarda o fim do bloco, planejado para cerca de 120 s mais preparação, validação e exportação. O último passo pode levar mais tempo. O aplicativo local precisa permanecer em execução para despachar o bloco seguinte. Pausar deixa a VM ativa. Ao concluir, o app tenta baixar o modelo e encerrar a máquina. Em qualquer falha, confira as sessões no Colab e encerre as máquinas ociosas.
5. Para retomar a execução mais recente, use Continuar. Em caso de VM perdida, use Verificar sessão perdida, depois Continuar com o Drive. Iniciar outro treino substitui o ponteiro do painel para a sessão anterior. Guarde o ID. Ao mudar de sessão, preserve os dados e versões. Arquivos grandes podem exceder limites de transferência da CLI.

## Alternativa quando o proot ou o login falhar

[Abrir o notebook no Colab](https://colab.research.google.com/github/HenriqueIthallo/HierJEPA/blob/beta-v4/HierJEPA.ipynb). Rode as células em ordem. O padrão é um teste curto. Exporte mobile.hj4 e importe no painel local em Modelos. A CLI não é necessária para esse caminho.

## Limites da beta

A CLI oficial declara Linux e macOS. A execução real no Android via proot, o cofre, o login, a montagem, as transferências grandes e a execução em GPU ainda precisam de validação no dispositivo e na conta do usuário. Nenhuma conta foi conectada durante a construção. A interface só recebe estados confirmados dos processos. A área de treino remoto gerencia uma execução por vez.

Arquitetura experimental nova de contexto longo, sem atenção e sem destilação. O controle V3 continua separado. Não há conversão automática V3 → V4. Não implementamos todas as hipóteses do plano. Consulte [notas técnicas e medições](docs/BETA4.md), [atribuição do UltrachatBR](docs/CONVERSAS.md) e [código da CLI](https://github.com/googlecolab/google-colab-cli).
