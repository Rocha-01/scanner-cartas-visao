# Roteiro da apresentação (10–15 min + demonstração)

Segue a estrutura da seção 13 do enunciado. Figuras prontas em `docs/capturas/`.

| # | Slide | Conteúdo | Material |
|---|---|---|---|
| 1 | Título | Scanner de Cartas — visão computacional; equipe | `interface_resultado.png` |
| 2 | Problema e público | catalogar coleção física / estoque de loja; digitar nomes é lento; resultado esperado = nome + confiança, sem chute | README › Problema |
| 3 | Entradas e saídas | foto/vídeo/webcam → posição, carta corrigida, nome, nível | `etapas_pipeline.jpg` |
| 4 | Dados e privacidade | catálogo Scryfall (34.990 cartas EN/PT); cenas sintéticas (por que: verdade exata, sem direitos de imagem); tudo local | README › Ética |
| 5 | Arquitetura | diagrama dos módulos | ARQUITETURA.md (mermaid) |
| 6 | Pipeline | as 9 etapas | PIPELINE.md |
| 7 | Pré-processamento | redimensionar, cinza, CLAHE, gaussiano, Canny, morfologia — justificativa de cada uma + varredura (sem blur: revocação 0,57) | `comparacao_multiplas_01.jpg`, METRICAS.md |
| 8 | Método visual | contornos → quadrilátero → teste 63:88 → separação por erosão → homografia | `etapas_pipeline.jpg` (1–6) |
| 9 | OCR e interpretação | ROI do nome, pré-proc. da ROI, Tesseract, catálogo, níveis ALTA/MÉDIA/BAIXA | `etapas_pipeline.jpg` (7–9) |
| 10 | Computação Gráfica | espaços de coordenadas (carta, trabalho, imagem, interface); camadas e transparência; mapa de calor; suavização | ARQUITETURA.md › Espaços |
| 11 | Interface | parâmetros, modos de visualização, clique na carta, tratamento de falhas (mostrar arquivo corrompido) | `interface_*.png` |
| 12 | Métricas | P/R/F1, IoU, CER, acurácia, 0 identificações erradas; tempos (detecção 7 ms × OCR 670 ms); vídeo | METRICAS.md |
| 13 | Acertos, erros e limitações | cartas encostadas, fundo escuro, reflexo, "mm o" → "Mó" e a correção | `saida_*.jpg` |
| 14 | Evolução e dificuldades | JARVIS (20 mil linhas) → versão simplificada; problemas e soluções | DIARIO_DESENVOLVIMENTO.md |
| 15 | VLM | não utilizado e por quê | PIPELINE.md §9 |
| 16 | Contribuições e créditos | tabela da equipe; fontes; uso de IA | README, USO_DE_IA.md |
| — | Demonstração ao vivo | 1) foto real `91xdX91Fg6L.jpg` (grade de 15 cartas); 2) clicar numa carta; 3) modo comparação; 4) mexer no blur/Canny e ver a detecção mudar; 5) vídeo com trajetória; 6) abrir `data_samples/invalidos/imagem_corrompida.jpg` | `python app.py` |
| — | Tempo real com a webcam | mostrar 2–3 cartas físicas, girar uma (ID e orientação se mantêm), tampar a câmera (aviso), tecla M (mapa de calor), inventário no painel e o CSV gerado | `python camera.py` |

## Plano B
- Vídeo curto de segurança: gravar a tela com a demonstração acima (Win + Alt + R na Xbox Game Bar).
- Se o Tesseract não estiver instalado no computador da apresentação, a aplicação abre mesmo assim e detecta as
  cartas; mostrar os resultados registrados em `results/`.

## Perguntas prováveis
- *Por que não YOLO?* — carta tem forma e proporção conhecidas; o método clássico é explicável, não precisa de
  dataset anotado nem GPU e roda em ~7 ms. A avaliação mostra onde ele falha (cartas encostadas, fundo escuro).
- *Como sabe que a identificação está certa?* — só exibe nome com nome exato no catálogo ou similaridade alta e com
  folga para o 2º candidato; textos curtos nunca passam de BAIXA; 0 erros exibidos como confiáveis no teste.
- *O que é a homografia?* — matriz 3×3 que leva os 4 cantos da carta na foto aos 4 cantos de um retângulo
  630×880; a inversa leva pontos da carta de volta para a foto.
- *Por que dados sintéticos?* — verdade de referência exata e sem problema de direitos; limitação discutida.
