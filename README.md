# HierJEPA · Termux

Laboratório experimental de linguagem para Android. Treino e geração locais com motor C++17, interface web e 12 mil conversas em português do UltrachatBR. Os modelos incluídos têm treinamento inicial e ainda geram texto fragmentado.

## Instalar no Termux

```bash
pkg install -y curl && curl -fsSL https://raw.githubusercontent.com/HenriqueIthallo/HierJEPA/main/install.sh -o "$HOME/hierjepa-install.sh" && bash "$HOME/hierjepa-install.sh"
```

| Comando | Uso |
|---|---|
| `hierjepa` | Inicia o servidor local |
| `hierjepa update` | Verifica e instala a versão mais recente da main |
| `hierjepa version` | Mostra versão e commit |
| `hierjepa help` | Lista os comandos |

Abra **http://127.0.0.1:8768**. Para atualizar, pause e salve o treino, pare o servidor com Ctrl+C, rode `hierjepa update` e abra com `hierjepa` novamente. O treino funciona offline depois da instalação.

As versões ficam em `~/.hierjepa/releases`. A atualização testa a compilação e o carregamento do modelo antes de ativar o novo código. As sessões ficam em `~/.hierjepa/data`. Se já existir `~/HierV3/local` na primeira instalação, a pasta de dados passa a apontar para ela. Preserve a pasta antiga e exporte seus modelos antes de mudar de versão. Não execute as duas versões simultaneamente sobre os mesmos dados.

O instalador baixa o repositório público. Nenhum dado de treino local é enviado. A verificação SHA-256 detecta arquivos inconsistentes, mas não substitui uma assinatura do autor. O teste automatizado em Linux não mede o desempenho no Android físico.

## Documentação

- [Arquitetura e treinamento](LEIA-ME.md)
- [Resultados de 18 experimentos](Resultados-V3.md)
- [Origem e limites dos diálogos sintéticos traduzidos](docs/CONVERSAS.md)
- [Atribuição UltrachatBR](docs/MIT-ULTRACHATBR.txt) e [UD Portuguese GSD](docs/UD-GSD.md)

Para verificar o motor localmente, rode `cd ~/.hierjepa/current && bash testar-v3.sh` com o servidor parado.

Os textos auxiliares GSD e Dom Casmurro de versões anteriores são opcionais e ficam fora deste repositório. Se você já instalou a V3, o servidor reconhece os arquivos em ~/HierV3/corpus. Também é possível guardá-los em ~/.hierjepa/data/corpus. Os testes históricos que dependem desses textos exigem as fontes locais. O modelo V3 e o treino Roll usam as conversas incluídas.
