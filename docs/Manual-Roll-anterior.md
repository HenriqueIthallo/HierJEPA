# Roll-Language • teste isolado do HierJEPA

Este pacote usa a interface da V2 e traz um experimento novo pelo terminal. A implementação é uma adaptação para texto baseada na descrição em https://github.com/teee000/Roll-JEPA. Os resultados locais não reproduzem os números de robótica.

Para experimentar só o checkpoint, use o arquivo roll4-2000.jepa em Modelos → Importar na instalação V2. O formato é compatível porque a previsão recorrente fica fora da inferência. O painel exibe o modo Instruções, que é o modo textual configurado para uso posterior. A opção Continuar no painel inicia treino normal da V2. Os quatro saltos são aplicados exclusivamente no treino pelo script roll.py.

Para a cópia independente, extraia em uma pasta nova dentro do diretório pessoal do Termux.

    pkg install -y unzip
    cd "$HOME"
    unzip -n ~/storage/downloads/Roll-Language.zip
    cd Roll-Language
    bash iniciar.sh

Abra http://127.0.0.1:8767 no mesmo celular. Aguarde a compilação. Se necessário, libere acesso ao Download com termux-setup-storage. Para reproduzir os testes, pare o servidor e execute bash reproduzir.sh. Para uma rodada curta após compilar, use python roll.py 23 400. Os resultados aparecem em JSON no terminal. O script completo também grava os resultados em local. Apenas a semente 23 grava os checkpoints Roll4 da rodada. Repetir uma rodada pode substituir a saída anterior do experimento em local. Os checkpoints de referência na raiz permanecem intactos.

A instalação requer internet apenas se faltarem pacotes. A V2 original continua separada. Consulte Relatorio-Roll.md para os números e docs/CONVERSAS.md para a origem das conversas. As outras notas em docs descrevem a V2 de origem. Os testes foram feitos em CPU Linux x86-64. O Termux físico não foi testado.
