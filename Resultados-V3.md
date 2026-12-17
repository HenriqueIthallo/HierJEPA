# HierJEPA V3 | Resultados locais

**Conclusão provisória.** As quatro vias juntas com n-gramas reduziram a entropia cruzada (CE) frente às duas bases nas três sementes. Só as quatro vias pioraram a média. Somar delta e especialistas aumentou o tempo e não melhorou a CE média. O ganho ainda é pequeno e não demonstra compreensão, planejamento ou fluência.

## Mesmo orçamento de tokens

| Variante | Pesos | CE 23 | CE 47 | CE 77 | CE média ↓ | Acerto top-1 | CPU média (s) | Δ CE pergunta trocada |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 32128 | 3.8630 | 3.8927 | 3.9226 | 3.89276 | 20.17% | 7.42 | 0.00420 |
| GR | 32256 | 3.8987 | 3.8860 | 3.9989 | 3.92789 | 19.95% | 8.26 | 0.00602 |
| NG | 36480 | 3.8052 | 3.8831 | 3.9452 | 3.87785 | 20.92% | 7.29 | 0.00393 |
| GR+NG | 36608 | 3.7819 | 3.8527 | 3.8937 | 3.84276 | 21.40% | 8.67 | 0.00604 |
| Completo | 41088 | 3.8071 | 3.8808 | 3.8769 | 3.85494 | 21.43% | 10.83 | 0.00395 |
| Base larga | 36894 | 3.8260 | 3.9255 | 3.9371 | 3.89619 | 20.43% | 9.12 | 0.00599 |

GR usa quatro vias residuais com portas. NG acrescenta tabelas de bigramas e trigramas. Completo inclui ambos mais memória delta e 8 especialistas, 2 por loop. Base larga amplia a rede de 32 para 35 dimensões, z de 16 para 18, para aproximar o número de parâmetros de GR+NG.

## Método

- 18 treinos em CPU Linux x86-64. Três sementes com os mesmos índices por variante em cada semente. Dois loops, duas camadas, Roll com quatro saltos, AdamW 0,002 fixo, 1.200 passos de quatro exemplos, 153.600 alvos textuais por execução. Tempo CPU do treino, com processos concorrentes. O custo computacional não foi igualado. Não use estes tempos para estimar desempenho no celular.
- UltrachatBR sintético traduzido, com 12 mil conversas separadas por conversa em 10.800/600/600. O ensaio usa só o primeiro par, 10.771 elegíveis no treino e os primeiros 128 elegíveis de validação. Até 13 tokens finais da pergunta, 32 iniciais da resposta. BPE de 512 símbolos reaproveitado do treino anterior, sem transferência de pesos neurais.
- Acerto e CE em nats calculados com prefixo verdadeiro, 4.096 alvos de validação. A pergunta foi trocada pela próxima em ordem circular, preservando a resposta. Δ positivo indica vantagem da pergunta correta. GR+NG favoreceu a pergunta certa em média em 77 de 128 casos, com efeito pequeno. A validação guiou a escolha. O teste final não foi usado nesta comparação. Não houve avaliação humana, teste de significância ou comparação nova com Transformers.
- Amostra de GR+NG, semente de treino 23, geração 21, pergunta “Como funciona a chuva?”:

> A Gritra somecerientes mas reergia mresoses e sobedos de sepual e sobre o sepe [ Ado de re

A saída ainda é fragmentada. Estes checkpoints servem para pesquisa e continuação de treino.

## Engenharia

- Diferenças centrais em FP64, 1.122 coordenadas, maior erro absoluto 1,23114 × 10⁻⁹. Checkpoints V3 e MoE mudaram no treino, retomaram com a mesma atualização e passaram nas verificações de causalidade, cache e geração INT4/INT8. Esses testes não medem a perda de qualidade por quantização.
- Chromium em Linux, larguras de 360, 390 e 1.280 pixels. Não foi usado um aparelho físico.
- O perfil de 51.092.512 parâmetros completou um passo após inicialização aleatória, lote 1 e 32 alvos, em 0,868 s, pico RSS de 840.256 KiB (821 MiB arredondados). Não inclui salvar o modelo ou uso sustentado. Não representa treinamento de um assistente de 51 milhões.
- Logs em docs/ e scripts de reprodução descritos em LEIA-ME.md. Para investigar o ganho, repita com mais sementes e textos longos, controle o tempo de CPU e avalie uma partição inédita após fixar a configuração.
