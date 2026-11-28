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

## Fotos reais de cartas
A equipe acrescentou 7 fotos reais (grades digitalizadas, foto de produto, carta antiga, carta em português,
miniaturas). Teste da versão anterior nelas: **0 de 22 cartas legíveis identificadas** — a versão estava ajustada
às cenas sintéticas. A partir daí as fotos reais viraram o conjunto principal e as sintéticas foram para
`data_samples/sinteticas/` (continuam medindo a localização com IoU).

- **Problema 9:** a grade de 15 cartas virava um único contorno. Causa vista na máscara: a morfologia forte preenche
  cartas reais (muita textura) e une as vizinhas. **Solução:** contornos de todos os níveis (`RETR_CCOMP`), uma
  máscara de bordas finas, e uma seleção que descarta "grupos" e duplicatas aninhadas → 15/15 cartas detectadas.
- **Problema 10:** o recorte fixo do nome caía fora do título quando o contorno era a moldura interna (carta PT) ou
  incluía a margem (Bee Sting). **Solução:** o Tesseract localiza as linhas de texto no topo da carta (psm 6) e cada
  linha é testada no catálogo. Grade: 14/15; foto de produto: 4/5.
- **Problema 11:** *Magitek Scythe* não era lido: o CLAHE realçava a arte logo abaixo do título e o OCR juntava os
  dois. **Solução:** tons de cinza simples primeiro, CLAHE depois. Foto de produto: 5/5.
- **Problema 12:** *Accursed Witch* não existia no catálogo — é uma carta de duas faces ("Accursed Witch // Infectious
  Curse"). **Solução:** indexar cada face. Efeito colateral pego pelos testes: "Lightning Bolt" passou a casar com a
  face de "Emeritus of Conflict // Lightning Bolt" — corrigido dando prioridade ao nome completo.
- **Problema 13 (o mais grave):** nomes errados exibidos como MÉDIA — Bee Sting → "Exaustão", miniatura → "Fardo",
  "LE ad" → face "Lead". **Soluções:** texto aproximado precisa de ≥ 6 letras; nome exato com < 6 letras e OCR inseguro
  vira BAIXA; a regra usa o nome da face que casou; cartas com < 120 px de largura não passam pelo OCR. Resultado: 0
  erradas.
- **Problema 14:** o título branco do *Bee Sting* (1997) não separava da textura verde em tons de cinza. **Solução:**
  segmentação por cor no HSV (brilho alto, saturação baixa) → "Bee Sting", confiança 88.
- **Problema 15:** as mudanças pioraram as cenas sintéticas (F1 0,925 → 0,845; vídeo 3/3 → 1/3). Causas: a caixa da
  arte (retângulo com quase a proporção de carta) fazia a carta ser descartada como "grupo"; a máscara adaptativa só
  rodava quando nada era achado; a regra de tamanho mínimo (180 px) bloqueava as cartas do vídeo (~160 px); e o
  maior contorno incluía a sombra e "tocava" a borda da imagem. **Soluções:** grupo só com cobertura ≥ 80 %; as três
  máscaras sempre; mínimo de 120 px; entre quase-duplicatas fica a de melhor forma. Resultado: F1 0,943 (melhor que
  o original), vídeo 3/3, e os casos-limite "cartas encostadas" e "fundo escuro" passaram a funcionar.
- **Problema 16:** lentidão (30–40 s nas grades). **Solução:** OCR das cartas em paralelo, parar no primeiro ALTA,
  menos tentativas com a carta de cabeça para baixo → grade em ~12 s, foto de produto em ~4,5 s.
- Resultado final nas fotos reais legíveis: **20 de 22 cartas, 0 erradas**. As 2 restantes: um contorno errado
  (Blightcaster) e um nome que não existe nos dados da Scryfall.

## Gravação da câmera da equipe
A equipe gravou 65 s da interface usando a webcam (sem celular/câmera disponível depois). Problemas vistos:
quadriláteros "fantasmas" na textura da mesa, a carta real trocando de número e perdendo o nome, e a fila do OCR
parada em 3. O painel "1. Original" do modo comparação deu quadros limpos da câmera para medir.

- **Problema 17:** a textura iluminada da mesa (carpete) virava uma mancha na máscara de bordas cujo contorno passava no
  teste de proporção — quase sempre pela máscara adaptativa, que a rodada anterior passou a usar sempre. Medidas
  testadas: apoio do perímetro em bordas (não separou), estrutura do conteúdo (não separou), **solidez** do contorno
  (separou: manchas ≤ 0,86, cartas ≥ 0,88). Gravação limpa: 111 → 0 quadros com detecção falsa.
- **Problema 18:** cartas "piscando" e trocando de número. **Soluções:** só mostrar trilhas vistas em 3 quadros;
  reidentificação (a carta que some por instantes volta com o mesmo ID e nome).
- **Problema 19:** a leitura completa levava 5–8 s por carta; na câmera, leituras de regiões falsas entupiam a fila.
  **Soluções:** leitura em etapas (~1–2 s), 2 threads, prioridade para cartas sem nome, descarte de leituras de cartas
  que sumiram, consenso entre leituras.
- Como não havia câmera, foi criada uma **câmera simulada** com cartas reais e a mesa de carpete, avaliada em tempo
  real. Ela reproduziu o problema (130 de 200 quadros com detecção falsa) e mostrou dois erros novos de nome errado,
  ambos corrigidos: "BY anal og" → "Canal" (similaridade mínima passou de 0,72 para 0,82) e "Oready" → face "Ready"
  (casamento aproximado só para nomes com ≥ 8 letras). Resultado: 0 detecções falsas perto, 1 longe; 0 nomes errados.
- **Limite medido:** com a carta a ~170 px de largura (a distância da gravação), a leitura é instável; a ~250 px a
  Forgeborn Oreads sai certa em ~78–82 % dos quadros. A câmera passou a abrir em 1080p e o rótulo pede "aproxime a carta".
- **Problema 20:** o modo ao vivo caiu para ~9 quadros/s. Medição: 80 % do tempo na separação de cartas unidas (5 erosões
  com elementos de até 51×51 px sobre a imagem inteira, disparadas pelas manchas de textura). **Solução:** recorte da
  mancha + transformada de distância (uma conta substitui as erosões). Detecção: 64 → 22 ms por quadro.
- O inventário passou a mostrar o nome como está na carta (antes mostrava o nome em português de uma carta em inglês).

## Teste com a câmera real (celular como webcam)
Com o celular disponível como câmera 0, os testes foram feitos direto na câmera e em duas gravações de 15 s (que
viraram amostras de avaliação: `data_samples/video/camera_real_*.mp4`). A versão anterior **nunca** leu o nome.

- **Problema 21:** o celular envia a imagem em pé com faixas pretas; a área entre as faixas tem quase a proporção de
  uma carta e virava uma "carta" do tamanho da tela, que escondia a verdadeira. **Solução:** cortar as faixas na
  aquisição e descartar quadriláteros com 3 cantos nos cantos da imagem.
- **Problema 22:** mesmo assim a carta não era detectada: a textura da mesa enchia as máscaras de bordas curtas
  ligadas à borda da carta. Testados: Canny com limiar por percentil (19 de 61 quadros), segmentos longos por Hough
  (0–1 de 61), **imagem reduzida 4×** (55 de 61). A reduzida pegava carta + sombra (trapézio): preencher as regiões e
  aplicar abertura apagou a sombra (56 de 60 quadros, contorno exato do sleeve). Entrou como reserva da escala normal
  (para não piorar as cenas sintéticas), com os cantos refinados por retas ajustadas às bordas na escala normal.
- **Problema 23:** a carta corrigida saía de cabeça para baixo e só a 3ª etapa de leitura acertava (~9 s).
  **Solução:** estimar a orientação antes do OCR pela posição da caixa de texto clara (20 de 21 cartas reais com o
  sinal certo; a exceção não chega ao limiar). 1º nome: 11 s → ~3 s.
- **Problema 24:** num quadro isolado uma máscara pegava carta + sombra (contorno 50 % maior) e a média do
  rastreador estragava o recorte por vários quadros. **Solução:** ignorar saltos bruscos de tamanho que não persistem.
- **Problema 25:** na 2ª gravação o sleeve encostava na borda da imagem e a carta era dada como "cortada" (sem OCR).
  **Solução:** ler mesmo assim — se o contorno passou no teste de proporção, o corte é pequeno.
- **Problema 26:** a 1ª imagem da câmera é preta; o recorte das faixas era decidido nela e corrigido 30 quadros
  depois, mudando as coordenadas (a carta "trocava de número"). **Solução:** não decidir em quadro escuro.
- **Problema 27:** quadriláteros pequenos na sombra apareciam com "aproxime a carta". **Solução:** exigir conteúdo
  (contraste interno ≥ 20; cartas verdadeiras ≥ 25, falsos ≤ 23).
- Tentativas descartadas: ordenar as etapas pelo tamanho da carta e pôr o título localizado primeiro — pioraram a
  câmera real ou zeraram as cartas de longe na câmera simulada. A escolha final favorece a câmera real; na simulada,
  a Thirst for Meaning de perto melhorou (~47 → ~80 %) e a Forgeborn Oreads de perto piorou (~78 → ~33 %).
- Resultado: câmera real com 1 ID por carta, 0 detecções falsas, 0 nomes errados, ~80–85 % dos quadros com o nome
  certo; fotos reais e cenas sintéticas sem nenhuma alteração.

## Dificuldades e aprendizados
- **Ajustar só com dados sintéticos engana:** a versão com 100 % nas sintéticas acertava 0 % das cartas reais.
- O conjunto sintético é fácil para o OCR; foi preciso criar casos-limite para ter erros a analisar.
- A métrica mais importante para o usuário não é a acurácia, e sim **não mostrar um nome errado como confiável**.
- Rodar o OCR em todo quadro inviabiliza o tempo real; o rastreamento permite ler cada carta uma vez.
- As fontes do OpenCV (`putText`) não têm acentos: os rótulos são desenhados com Pillow.
