# Roll-Language • resultados do experimento

## Pergunta

Aplicar o mesmo preditor várias vezes no treino melhora a previsão textual sem adicionar cálculo à geração? Adaptação própria inspirada no [Roll-JEPA](https://github.com/teee000/Roll-JEPA). Na robótica o preditor usa sequências de ações demonstradas. Nesta adaptação, a partir da pergunta ele avança sem ler os tokens da resposta, que seriam um atalho para o alvo. Há uma comparação latente apenas no fim dos 16 tokens. Atribuir quatro tokens a cada salto é uma hipótese, pois não há alvos intermediários.

## Método

Todos usam a mesma rede hierárquica de 32.128 parâmetros alocados, com estados de 32 e 16 dimensões, duas camadas, um loop e escalas 4/16. Os controles mantêm os preditores alocados mesmo quando inativos. A inicialização é aleatória para cada semente 23, 47 e 77. O vocabulário usa bytes e as primeiras 248 fusões BPE da V2, 512 entradas no total. Sem copiar pesos de linguagem. O treino sorteia com reposição as mesmas conversas para cada variante de uma semente. São 10.771 grupos de treino elegíveis com ao menos 32 tokens de resposta. Usa-se a primeira rodada, até os 13 últimos tokens da pergunta, marcadores e 32 tokens da resposta. AdamW com taxa 0,002 constante, lote 4 e clipping 1. Os experimentos de 2.000 passos reiniciam com as mesmas sementes e incluem os primeiros 400 passos.

- CE usa a previsão causal ao longo da resposta inteira.
- V2 aplica ao mesmo texto o objetivo Instruções + JEPA com SIGReg, previsão curta e longa e alvo destacado. Mantivemos os cortes iguais aos demais experimentos, diferentes da amostragem padrão do painel.
- Dupla supervisiona a primeira metade a partir da pergunta e a segunda a partir da primeira metade, com estado reiniciado no início da resposta para o segundo ramo. O custo textual é a média sobre os mesmos 32 alvos. A separação elimina o acesso direto à pergunta nesse ramo.
- Direta usa Dupla mais 0,08 vezes a MSE entre a previsão a partir da pergunta e o estado do segundo ramo após 16 tokens. A previsão aplica uma vez tanh(Wz+b).
- Roll4 usa a mesma perda e compartilha W e b por quatro aplicações sucessivas. Os dois lados recebem gradientes, sem EMA, SIGReg ou stop-gradient nos três tratamentos de supervisão dupla. O decoder segue causal. O preditor auxiliar não é chamado durante a geração. Os loops configuráveis da V2 no painel pertencem ao encoder.

## Avaliação

Na inferência de avaliação, cada pergunta é seguida pelos 32 tokens reais em ordem causal e sem reinicialização intermediária. A CE é em nats por token. Menor é melhor. Δ é CE com a próxima pergunta na lista, em rotação circular, menos CE com a original. Positivo favorece a pergunta correta. Δ4 restringe a comparação aos primeiros quatro tokens. Vitórias são a fração em que a pergunta correta reduziu a CE média da resposta. São diagnósticos de sensibilidade ao contexto. O resultado pode refletir diferenças de assunto, comprimento e forma. O posto é calculado sobre 12 perguntas e depende da amostra. Os tempos de CPU incluem treino e preparação das janelas. Execuções concorrentes e variação da máquina limitam a comparação dos tempos.

### 400 passos • 64 perguntas de validação • 51200 alvos por execução

|Método|CE média|CE por semente, 23 / 47 / 77|Acerto|Δ|Δ4|Vitórias|Posto|CPU (s)|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|CE|4.92681|4.7350 / 4.9616 / 5.0838|7.26%|0.00358|0.01907|59.38%|8.30|1.75|
|V2|4.90529|4.7514 / 4.9110 / 5.0534|8.37%|0.00327|0.02309|55.73%|8.07|2.68|
|Dupla|4.99659|4.8406 / 5.0970 / 5.0521|6.62%|0.00244|0.02157|56.25%|8.46|2.53|
|Direta|4.88012|4.7432 / 4.8771 / 5.0200|8.30%|0.00283|0.02237|55.73%|8.38|2.18|
|Roll4|4.90432|4.7891 / 4.9384 / 4.9855|8.28%|0.00414|0.03029|64.06%|8.18|2.17|

Amostra Roll4 da semente 23 para “Como funciona a chuva?” com 48 tokens no máximo.

    Anos tilna tiongasmas sovntor Dcoapao  p  mo mas dee, ter car vísl

### 2000 passos • 256 perguntas de teste • 256000 alvos por execução

|Método|CE média|CE por semente, 23 / 47 / 77|Acerto|Δ|Δ4|Vitórias|Posto|CPU (s)|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|CE|3.70503|3.6834 / 3.6970 / 3.7346|22.24%|0.00721|0.05519|59.64%|7.98|9.27|
|V2|3.65924|3.6432 / 3.6342 / 3.7003|22.95%|0.00643|0.04782|58.59%|7.92|13.82|
|Dupla|3.72097|3.6848 / 3.7158 / 3.7623|22.18%|0.00695|0.05106|61.20%|8.24|10.87|
|Direta|3.69428|3.6803 / 3.6434 / 3.7592|22.32%|0.00515|0.03954|58.07%|7.90|10.88|
|Roll4|3.65592|3.6567 / 3.6449 / 3.6661|22.84%|0.00629|0.04708|60.29%|8.36|11.49|

Amostra Roll4 da semente 23 para “Como funciona a chuva?” com 48 tokens no máximo.

    A matortériam o tersámar a Foninisita e funciam de várias significativo de pessoais de desenhoeno

## Limites

Três sementes em modelo pequeno, perguntas truncadas e trechos curtos. As mesmas perguntas foram usadas para todas as sementes dentro de cada etapa. Não houve avaliação humana, teste de planejamento longo ou controle por FLOPs. Tempos de Android permanecem desconhecidos. O teste em precisão dupla de roll.hpp produziu Roll4 FP64 checks=190 maxerr=1.05603e-09. Os logs brutos estão em docs/roll-*.jsonl e docs/long-*.jsonl.

## Interpretação

Aos 2.000 passos, a diferença de CE média entre Roll4 e V2 é 0,00332, cerca de 0,09%. A V2 teve CE menor em duas sementes e maior acerto médio. A vantagem média de Roll4 depende da semente 77. A perda de Roll4 foi menor que a do controle Dupla nas três sementes. Isso sugere que a previsão auxiliar pode ajudar dentro do esquema duplo. O efeito exclusivo de repetir o preditor fica menos claro quando comparamos Direta e Roll4. O tempo médio de CPU do Roll4 foi cerca de 17% menor que o da V2 neste ensaio, que também difere na regularização e nas passagens pelo encoder. O contraste médio com perguntas trocadas foi ligeiramente menor no Roll4 do que na V2. Nenhuma dessas métricas comprova melhora semântica. O checkpoint entregue foi definido pela semente 23, sem escolha pelo desempenho no teste.
