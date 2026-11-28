# Declaração de uso de inteligência artificial

Equipe: Gabriel Rocha Silva, João Pedro Meira e João Victor Gomes Pereira. Declaração conforme a seção 16 do
enunciado.

## Ferramenta, finalidade e partes afetadas

| Ferramenta | Finalidade | Partes afetadas |
|---|---|---|
| Claude (Anthropic), assistente de programação | adaptação e simplificação do código do projeto JARVIS-MTG (de Gabriel Rocha Silva, também desenvolvido com apoio de IA) para a estrutura pedida no enunciado; escrita de módulos, testes automatizados, gerador de amostras e script de avaliação; depuração e correções; rascunho da documentação e do roteiro da apresentação | código (`src/`, `app.py`, `camera.py`, `tools/`, `tests/`) e documentação (`README.md`, `docs/`) |

## Como os resultados foram revisados e validados
- **Testes automatizados:** 63 testes (`python -m pytest`) cobrindo entradas inválidas, câmera ausente,
  pré-processamento, detecção (IoU > 0,9), homografia de ida e volta, mapeamento de coordenadas, rastreamento,
  métricas, catálogo, níveis de confiança, OCR, a pipeline completa, o modo ao vivo e 5 testes com fotos reais de cartas.
- **Avaliação quantitativa** em fotos reais de cartas e em cenas sintéticas com verdade de referência (`tools/avaliar.py`), com os números em
  [METRICAS.md](METRICAS.md).
- **Erros encontrados nos testes e corrigidos:** cartas próximas unidas num só contorno, identificação errada de uma
  carta cortada pela borda ("mm o" → "Mó"), travamento da interface, imagem congelando durante o OCR, faixa do nome
  desenhada do lado errado após rotação e cantos mal ordenados a 45°. Todos estão descritos no
  [diário](DIARIO_DESENVOLVIMENTO.md).
- **Execução manual** da interface e do modo ao vivo com imagens, vídeo, webcam e arquivos inválidos (capturas em
  `docs/capturas/`).
- **Revisão pela equipe:** cada integrante revisou a parte pela qual é responsável (tabela no README) e deve saber
  explicá-la na defesa.

## Responsabilidade
A equipe é responsável por compreender e explicar todo o código entregue: a pipeline completa, o
pré-processamento e o motivo de cada operação, a detecção por contornos e a homografia, a interpretação das saídas
(níveis de confiança), o mapeamento de coordenadas, o modo ao vivo e as métricas.
