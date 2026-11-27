# Diário de desenvolvimento

Equipe: Gabriel Rocha Silva, João Pedro Meira e João Victor Gomes Pereira.

Registro das decisões e da evolução. As etapas do enunciado (proposta → protótipo → intermediária → final) também
aparecem no histórico de commits do repositório.

## Ponto de partida: JARVIS-MTG (`pc-scanner`)
O projeto pessoal JARVIS-MTG, de Gabriel Rocha Silva, tem um módulo em Python que identifica cartas físicas pela câmera, com ~20 mil linhas:
detecção, OCR, reconhecimento pela ilustração (índice visual de 36 mil artes), rastreamento de várias cartas com
estado de jogo, zonas da mesa, comandos de voz e integração com um motor de regras (Forge, Java).

Para o trabalho, o escopo foi reduzido ao núcleo de **visão computacional** exigido pelo enunciado:

| Mantido (adaptado) | Removido | Motivo da remoção |
|---|---|---|
| detecção por contornos + perspectiva | reconhecimento pela ilustração (banco de 800 MB) | dados grandes, fora do escopo; o OCR basta para o problema |
| OCR do nome (Tesseract) + pré-processamento da ROI | voz (Vosk), motor de regras, Forge, zonas, estado de jogo | não são visão computacional |
| rastreamento (reduzido a IoU + suavização + trajetória) | rastreador de 1.900 linhas com oclusão e pendências | complexidade desnecessária para a demonstração |
| catálogo de nomes (CSV de 646 KB) | banco SQLite do app Android (45 MB) exportado por `adb` | reprodutibilidade: o catálogo vai junto no repositório |
| gerador de cenas sintéticas | — | ampliado com verdade de referência e casos-limite para as métricas |

Novidades em relação à base: **várias cartas por quadro**, separação de cartas unidas por erosão, CLAHE no quadro,
visualizações (camadas com transparência, mapa de calor, comparação), mapeamento de coordenadas explícito,
interface nova com parâmetros ajustáveis, avaliação quantitativa (P/R/F1, IoU, CER, acurácia, tempos, varredura).

## Etapa 1 — Proposta
Problema, público, entrada/saída, técnica (OpenCV clássico + Tesseract), fontes de dados (catálogo Scryfall,
cenas sintéticas), divisão de tarefas (README › Equipe).

## Etapa 2 — Protótipo visual
- Aquisição e validação (`src/acquisition`), pré-processamento (`src/preprocessing`), detecção e perspectiva.
- Primeira saída visual: contornos sobre a imagem.

## Etapa 3 — Versão intermediária
- OCR + catálogo + nível de confiança; interface Tkinter com parâmetros; gerador de amostras; primeira avaliação.
- **Resultado:** F1 = 1,0 e 100 % de acurácia nas 24 imagens iniciais — bom demais para mostrar limitações.
  Decisão: acrescentar a categoria *limites* (6 imagens em que se espera falha).
- **Problema 1:** em `multiplas_04.jpg`, duas cartas próximas viraram um único contorno (unidas pela sombra) e não
  foram detectadas. **Solução:** separação por erosão progressiva + dilatação de volta (`_split_blob`). F1 subiu de
  0,89 para 0,925 (as falhas restantes são todas de *limites*).
- **Problema 2:** a interface travava ao abrir o vídeo ("main thread is not in main loop"): a thread de
  processamento lia variáveis do Tk. **Solução:** a thread usa só cópias simples das opções.
- **Problema 3:** o painel da direita empurrava a imagem (o `Text` tinha 80 colunas; `grid_propagate` não vale para
  filhos com `pack`). **Solução:** `pack_propagate(False)` e largura fixa.

## Etapa 4 — Versão final
- **Problema 4 (erro de identificação real):** no vídeo, a 3ª carta, ainda entrando pela borda, foi lida como
  "mm o" e identificada como a carta "Mó" (similaridade 0,80, nível MÉDIA) — um nome errado exibido como provável.
  **Soluções:** (a) texto aproximado com menos de 5 caracteres nunca passa de BAIXA; (b) sem OCR enquanto a carta
  toca a borda do quadro; (c) trilhas MÉDIA são relidas a cada 30 quadros, guardando a melhor leitura.
  Resultado: 3 de 3 trilhas com o nome correto e 0 identificações erradas.
- Varredura de parâmetros, figuras, documentação, 36 testes automatizados.

## Modo ao vivo (identificação em tempo real pela câmera)
- Criado `camera.py` (janela OpenCV com painel, teclas, controles deslizantes e inventário em CSV).
- **Problema 5:** com o OCR no mesmo laço, a imagem congelava 0,5–1 s a cada carta lida. **Solução:** OCR numa
  thread própria com fila (`async_ocr.py`); o pior quadro passou para ~70 ms.
- **Problema 6:** só ~9 quadros/s. Medindo cada parte do laço: o `ImageDraw.text` do Pillow levava ~4 ms por rótulo
  num quadro inteiro (0,4 ms numa área pequena). **Solução:** sprites de texto em cache colados com mistura alfa.
  Resultado: ~19 ms por quadro.
- **Problema 7:** numa carta que girou 90° depois de lida, a faixa do nome era desenhada do lado oposto: a ordem dos
  cantos era refeita pela posição a cada quadro. **Solução:** o rastreador mantém a identidade dos cantos e trava a
  orientação depois da identificação. Efeito colateral encontrado no teste: uma carta que entrou cortada pela borda
  ficou com a orientação errada travada e não foi lida — corrigido travando só depois de identificar.
- **Problema 8 (achado por um teste novo):** com a carta parada a ~45°, `order_points` (canto escolhido por soma e
  diferença das coordenadas) repetia um canto; a perspectiva saía cruzada e o OCR nunca lia a carta. **Solução:**
  ordenar os cantos pelo ângulo em torno do centro. Teste de regressão de 0° a 135°; a revocação por quadro no
  vídeo subiu de 0,996 para 1,000.
- Nesta máquina havia 3 "câmeras": uma tampada/escura, uma virtual (imagem parada) e uma preta. Daí o aviso
  automático de imagem escura/congelada/desfocada e a tecla C para trocar de câmera.

## Dificuldades e aprendizados
- O conjunto sintético é fácil para o OCR; foi preciso criar casos-limite para ter erros a analisar.
- A métrica mais importante para o usuário não é a acurácia, e sim **não mostrar um nome errado como confiável**.
- Rodar o OCR em todo quadro inviabiliza o tempo real; o rastreamento permite ler cada carta uma vez.
- As fontes do OpenCV (`putText`) não têm acentos: os rótulos são desenhados com Pillow.
