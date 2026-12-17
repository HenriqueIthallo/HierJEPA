# Conversas PT-BR 12k

Recorte de pesquisa para treino local de modelos de linguagem. Há 12.000 conversas com IDs distintos, primeiras perguntas distintas e duas rodadas completas por conversa. São 24.000 pares de pergunta e resposta, 48.000 mensagens. A separação por conversa preserva as duas rodadas na mesma partição.

| Partição | Conversas | Pares |
| --- | ---: | ---: |
| train | 10.800 | 21.600 |
| dev | 600 | 1.200 |
| test | 600 | 1.200 |

O JSONL é UTF-8. Cada linha contém id, split e messages. Cada elemento de messages possui role (user ou assistant) e content. A sequência segue user, assistant, user, assistant. A cópia embutida no JepaLab está em JSONL comprimido com gzip. A cópia independente está em ZIP com um arquivo JSONL para cada partição. Basta baixar o pacote da aplicação para treinar.

## Origem e atribuição

Gabriel Lino Garcia, Pedro Henrique Paiola, João Otávio Frediani e colaboradores. UltrachatBR, 2023, DOI 10.57967/hf/1433. A ficha identifica o conjunto como MIT. Consulte UltrachatBR.md neste pacote para a citação e a descrição originais.

https://huggingface.co/datasets/recogna-nlp/UltrachatBR

Fonte primária em inglês de Ding e colaboradores, UltraChat, 2023. Diálogos sintéticos produzidos com modelos de linguagem. A tradução para português foi feita pelo projeto UltrachatBR com tradução automática. Há erros de tradução, variações regionais, vieses e afirmações factualmente incorretas. Os textos não foram revisados um a um. Não use as respostas como orientação especializada.

https://arxiv.org/abs/2305.14233

## Seleção reproduzível

Revisão consultada 3a1e6e3c990fa9a148630fe5efc8acee57fa27d2. O recorte foi feito a partir dos primeiros 93.000.001 bytes de train_0.jsonl e 85.000.001 bytes de cada arquivo train_1.jsonl, train_2.jsonl e train_3.jsonl. Use os nomes locais main0 a main3. Os hashes dos trechos estão em recorte.log. Execute recorte.py com o diretório desses arquivos como único argumento, em uma pasta contendo o subdiretório corpus.

Foram mantidas as primeiras duas rodadas de cada conversa válida. A seleção automatizada filtrou tamanho, problemas de conversão, padrões de idioma, respostas padronizadas, contatos e parte do conteúdo sensível. O filtro é heurístico. O recorte favorece diálogos menores para celular. Das 15.269 conversas aptas, as 12.000 mais curtas foram ordenadas por hash da primeira pergunta normalizada e separadas em treino, validação e teste. Perguntas iniciais e primeiras respostas duplicadas após normalização foram eliminadas. Não há garantia de ausência de paráfrases entre partições.

No aplicativo selecione Novo treino e mantenha Conversas PT-BR · 12k. O app extrai a cópia interna na primeira inicialização. A opção de importar JSONL simplificado é para outros dados que você queira acrescentar. Não é preciso importar este ZIP no painel.
