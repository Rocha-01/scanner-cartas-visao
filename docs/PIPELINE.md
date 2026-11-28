# Pipeline — etapas, operações e justificativas

Cada etapa abaixo corresponde a um módulo em `src/`. Os parâmetros entre parênteses podem ser alterados na
interface (aba **Parâmetros**) sem editar o código; os padrões estão em `src/config.py`.

## 1. Aquisição
`src/acquisition/sources.py`

| Fonte | Classe/função | Observações |
|---|---|---|
| Imagem | `load_image` | lê os bytes e decodifica com `cv2.imdecode` (funciona com caminhos acentuados no Windows) |
| Vídeo | `VideoSource` | `cv2.VideoCapture`; confere se o 1º quadro é legível; repete ao terminar (opcional) |
| Webcam | `CameraSource` | tenta DirectShow e depois Media Foundation (Windows); até 1920×1080; tolera até 30 quadros perdidos seguidos; corta as **faixas pretas** de celular usado como webcam (`BarCropper`/`content_box`: linhas/colunas com 99 % dos pixels < 24 de cinza; não decide em quadro todo preto) |
| Demonstração | `data_samples/` | 30 imagens, 1 vídeo e arquivos inválidos |

## 2. Validação e preparação da entrada
`_check_file` e `validate_frame`:
- arquivo inexistente, vazio, maior que 200 MB ou com extensão não suportada → mensagem específica;
- arquivo que não decodifica (corrompido) → "não é uma imagem";
- resolução menor que 64 px no menor lado → "resolução muito baixa";
- tons de cinza e BGRA são convertidos para BGR; tipos diferentes de `uint8` são normalizados para 0–255;
- câmera ausente ou ocupada → mensagem com o que verificar (conexão, outro programa, permissão do Windows).

Todos os casos são cobertos por `tests/test_aquisicao.py` e usam os arquivos de `data_samples/invalidos/`.

## 3. Pré-processamento do quadro
`src/preprocessing/pipeline.py` — o resultado de cada operação fica guardado em `PreprocessResult` e pode ser visto
na interface (modos *Bordas* e *Comparação*).

| # | Operação | Por que é necessária neste problema | Parâmetro |
|---|---|---|---|
| 1 | **Redimensionamento com proporção mantida** (`INTER_AREA`) | O tempo do Canny e da busca de contornos cresce com a área. Fixar o maior lado em 960 px deixa o tempo previsível (≈ 5 ms) com qualquer câmera, e a área reduz o aliasing. A imagem nunca é ampliada e nunca é distorcida (a proporção da carta é usada na detecção). | `work_size` |
| 2 | **Conversão BGR → tons de cinza** | A borda da carta é uma variação de brilho; a cor não ajuda a encontrá-la e triplicaria o custo. | — |
| 3 | **CLAHE** (equalização adaptativa de histograma com limite de contraste, blocos 8×8) | Sombras da mão e luz desigual deixam parte da borda com pouco contraste. O CLAHE equaliza localmente; o limite evita amplificar o ruído. | `clahe_clip` |
| 4 | **Filtro gaussiano** | Remove o ruído do sensor e a textura fina da mesa (madeira, feltro), que gerariam bordas falsas no Canny. Sem ele a revocação cai de 0,886 para 0,571 (ver METRICAS.md). | `blur_kernel` |
| 5 | **Detector de bordas de Canny** | Produz bordas finas e contínuas com histerese: o limiar superior inicia uma borda, o inferior a continua. | `canny_low`, `canny_high` |
| 6 | **Morfologia: dilatação + fechamento** (elemento retangular) | O contorno da carta tem falhas (cantos arredondados, reflexos, pontos fracos). A dilatação engrossa as bordas e o fechamento une segmentos próximos, formando um contorno fechado. | `morph_kernel` |
| 7 | **Limiarização adaptativa** (alternativa) | Usada só quando o Canny não encontra nenhuma carta (pouco contraste global): binariza pelo vizinhança local e aplica Canny sobre o resultado. | — |

## 4. Método de visão computacional
### 4.1 Detecção das cartas — `src/models/card_detector.py`
1. **Três máscaras**, todas geradas no pré-processamento: (a) Canny + morfologia forte — fecha falhas no contorno;
   (b) **bordas finas** — Canny só levemente dilatado (3×3); (c) limiarização adaptativa — pouco contraste e
   desfoque. A (b) foi criada para fotos reais: numa grade de cartas digitalizadas a morfologia forte "preenche" as
   cartas (muita textura) e une as vizinhas num bloco só, enquanto o contorno fino de cada carta continua fechado
   (ver `docs/capturas/etapas_pipeline_real.jpg`, painel 4).
2. `cv2.findContours(RETR_CCOMP)` em cada máscara: **todos** os contornos, inclusive os internos, sabendo quais são
   externos. Descarta os menores que a área mínima (`min_area_pct`) e o que ocupa a imagem inteira.
3. `approxPolyDP` com tolerância crescente (2 % a 5 % do perímetro) até obter **4 vértices convexos**; se não der
   (cantos arredondados), usa o retângulo de área mínima desde que o contorno o preencha em ≥ 88 %.
4. Aceita o quadrilátero se a razão lado menor / lado maior estiver a até `max_aspect_error` (20 %) de
   63/88 = 0,716. Isso rejeita objetos quadrados, folhas de papel, celulares etc.
5. **Separação de cartas unidas:** se um contorno grande falha nos testes, ele é preenchido e erodido com raios
   crescentes (4 a 25 px) até se dividir; cada parte é dilatada de volta com o mesmo elemento estruturante
   (limitada à máscara original) e testada de novo. Só para contornos externos. Resolveu 2 cartas perdidas em
   `multiplas_04.jpg` e 4 das 5 cartas sobrepostas da foto de produto real.
6. **Seleção entre os candidatos das três máscaras** (`_select`):
   - *grupo*: um quadrilátero que contém candidatos separados entre si, de tamanhos parecidos, que juntos cobrem
     ≥ 80 % dele (ou 3 ou mais) é um grupo de cartas, não uma carta — a grade inteira e duas cartas encostadas (que
     juntas têm quase a proporção de uma carta deitada) são descartadas. A caixa da arte e a caixa de texto de UMA
     carta também são retângulos separados, mas cobrem só ~65 % dela;
   - *duplicatas aninhadas*: a borda e a moldura interna da mesma carta são ambas 63:88 — fica a maior (a borda);
     entre quase-duplicatas (< 15 % de diferença de área, mesma carta vista por máscaras diferentes) fica a de melhor
     forma, porque a maior pode incluir a sombra.
7. **Solidez** do contorno (área ÷ área da envoltória convexa): manchas de textura (carpete, madeira) que a
   morfologia transforma em blocos têm contorno serrilhado e passavam no teste de proporção. Exigido ≥ 0,88 nas
   máscaras preenchidas e ≥ 0,80 nas bordas finas (medido na gravação da câmera da equipe: manchas ≤ 0,86; cartas
   ≥ 0,88 e, nas fotos reais, ≥ 0,86).
8. **Moldura da imagem** (`_is_frame`): quadrilátero com 3+ cantos nos cantos da imagem é descartado. Com o celular
   em pé (imagem ~9:16), a moldura tem quase a proporção de uma carta e "engolia" a carta verdadeira na seleção.
9. **Escala reduzida, como reserva** (`coarse_mask` + `refine_quad`): a imagem é reduzida para ~200 px no maior lado
   (média por área), passa por Canny sem CLAHE, as regiões fechadas são preenchidas e uma abertura 7×7 apaga linhas
   finas encostadas (borda de sombra, faixa entre a carta e a borda da imagem). Em mesas com textura (câmera real),
   a textura fina some e a borda da carta, longa, fica — a escala normal não achava a carta nenhuma vez. Os cantos
   achados (precisão de ~4 px) são **refinados** na escala normal: para cada lado, reta robusta (Huber) sobre os
   pixels de borda a até 2 px reduzidos do lado; os cantos são as intersecções. Só entra onde a escala normal não
   achou carta (competindo com ela, trocava contornos bons por piores nas cenas sintéticas).
10. **Conteúdo** (`content_contrast`): desvio-padrão do cinza no miolo da região corrigida (63×88) ≥ 20. Medido:
    cartas verdadeiras ≥ 25 (fotos, sintéticas, vídeos, câmera); quadriláteros falsos na sombra/mesa ≤ 23.
11. Os cantos são convertidos do espaço de trabalho para a imagem original (divisão pela escala).

Saída por carta: 4 cantos, fração de área, erro de proporção, preenchimento (`fill`), score geométrico, ângulo.

### 4.2 Correção de perspectiva — `warp_card`
`cv2.getPerspectiveTransform` calcula a homografia H que leva os 4 cantos (ordenados em sentido horário a partir
do superior-esquerdo; se a carta estiver deitada a ordem é girada 90°) para o retângulo 630×880.
`cv2.warpPerspective` (interpolação cúbica) gera a carta "de frente". A inversa H⁻¹ é guardada para projetar
elementos da carta de volta na imagem (a faixa do nome desenhada na tela).

### 4.3 Região de interesse e OCR — `src/models/identifier.py`, `src/preprocessing/ocr_prep.py`
Em fotos reais o contorno escolhido nem sempre é a borda exata da carta (pode ser a moldura interna, incluir a
margem do escaneamento ou cortar o topo), então a faixa do nome é procurada em várias tentativas, da mais barata
para a mais cara, parando na primeira leitura ALTA:

1. faixa fixa x ∈ [5,5 %; 80 %], y ∈ [4,7 %; 10 %] da carta corrigida (medida no JARVIS-MTG; o limite direito
   exclui o custo de mana);
2. **título localizado pelo OCR**: o Tesseract em modo bloco (`--psm 6`) lê os 20 % superiores da carta e devolve
   cada linha com sua caixa; as linhas são testadas de cima para baixo no catálogo e a melhor é relida, recortada
   justa. Primeiro em tons de cinza simples — com CLAHE, a textura da arte logo abaixo do título se misturava a ele
   (medido: "Magitek Scythe" só foi lido sem CLAHE) —, e com CLAHE como tentativa posterior;
3. três janelas verticais alternativas (y ∈ [1,7; 7 %], [7,7; 13 %], [0; 10 %]);
4. faixa mais estreita (até 70 % da largura);
5. as tentativas 1–2 com a carta girada 180°.

Cartas com menos de 120 px de largura na imagem não passam pelo OCR (o nome teria ~5 px de altura e só geraria
lixo). Numa imagem com várias cartas, o OCR roda em paralelo (4 processos do Tesseract).

Pré-processamento da ROI:
1. ampliação para ~110 px de altura (o Tesseract funciona melhor com letras de 30–40 px);
2. Non-Local Means (remove ruído preservando bordas das letras);
3. CLAHE e inversão automática se o texto for claro sobre fundo escuro;
4. nitidez (*unsharp mask*) e **limiarização adaptativa** gaussiana;
5. remoção dos componentes conectados que tocam a borda (restos da moldura, não letras);
6. margem branca de 20 px;
7. variação **"branco"** — segmentação por cor no HSV (brilho > 170 e saturação < 70) para títulos em letras brancas
   sobre fundo colorido e texturizado (cartas antigas, molduras escuras). A limiarização em tons de cinza não separa
   o branco da textura verde do *Bee Sting* (1997); o critério de cor separa (lido "Bee Sting", confiança 88).

Tesseract com `--psm 7` (uma linha) e idiomas `eng+por`, saída TSV (texto e confiança 0–100 por palavra).
Se a leitura não for boa, repete com a carta girada 180° (carta de cabeça para baixo).

### 4.4 Busca no catálogo — `src/models/catalog.py`
- Normalização: minúsculas, sem acentos e só letras/dígitos ("Anel Solar" = "anelsolar").
- Exato: dicionário com os 60 mil nomes (34.990 em inglês + 25.103 em português) **e cada face das cartas duplas**
  ("Accursed Witch // Infectious Curse" também é indexada como "Accursed Witch" e "Infectious Curse": a carta física
  mostra só a face). Em empate, o nome completo de uma carta vem antes da face de outra (*Lightning Bolt* ×
  *Emeritus of Conflict // Lightning Bolt*).
- Aproximado: pré-seleção dos 150 nomes com mais **trigramas** em comum e ordenação por
  `difflib.SequenceMatcher.ratio()` (0–1).
- Prefixos: se o OCR juntar ao nome lixo do custo de mana ("Counterspell 7 UU"), tenta "Counterspell 7" e
  "Counterspell" — só quando as palavras descartadas parecem ruído.

## 5. Interpretação das saídas
`classify()` transforma OCR + similaridade num nível:

| Nível | Regra | Exibição |
|---|---|---|
| ALTA | nome exato no catálogo e confiança do OCR ≥ 60 | verde, nome exibido |
| MÉDIA | nome exato com OCR fraco; ou similaridade ≥ 0,85 com folga ≥ 0,08 para o 2º; ou ≥ limiar com folga ≥ 0,12 | amarelo, "confira" |
| BAIXA | candidatos fracos/ambíguos; similaridade < 0,82; texto com menos de 6 letras; nome exato com menos de 6 letras e OCR inseguro; casamento aproximado com nome de menos de 8 letras | laranja, **não identificada** |
| NENHUMA | nada legível, OCR desligado ou indisponível | azul |

As regras de nomes curtos vieram de erros reais: no vídeo, uma carta entrando pela borda foi lida como "mm o" e
casou com "Mó"; nas fotos reais, lixo do OCR casou com "Exaustão" ("E. x STO"), "Fardo" (carta de 95 px) e com a
face "Lead" ("LE ad"). No vídeo, o OCR também não roda enquanto a carta toca a borda do quadro.

**Rastreamento (vídeo)** — `src/models/tracker.py`: associação gulosa pela IoU entre os quadriláteros (≥ 0,3);
trilhas sem detecção por 8 quadros são removidas; os cantos são realinhados (evita "pulo" quando a carta gira) e
suavizados por média móvel exponencial: `cantos = α·novo + (1−α)·anterior` (`smoothing` = α). O OCR roda no
máximo uma vez por quadro, só em trilhas ainda não identificadas (e, para MÉDIA, a cada 30 quadros para tentar
confirmar), guardando sempre a melhor leitura.

### Modo ao vivo: orientação antes do OCR e saltos de tamanho
- **Orientação** (`orientation_score`): antes de ler, compara a fração de pixels "de caixa de texto" (entre os 30 %
  mais claros e pouco saturados) no terço de cima e no de baixo da carta corrigida. > 0,30 em 2 quadros seguidos =
  carta de cabeça para baixo: a ordem dos cantos da trilha gira 180° e a 1ª leitura já sai em pé. Fotos reais: cartas
  em pé de −0,75 a −0,25 (exceção: uma arte clara, +0,24); a carta da câmera real de cabeça para baixo: +0,55.
  Antes, a 1ª leitura pela câmera real era feita de cabeça para baixo e o nome só vinha na 3ª etapa (~9 s).
- **Saltos de tamanho:** numa trilha estável, uma detecção com área 1,35× maior ou menor (carta + sombra num quadro
  isolado) conta como vista, mas não muda o contorno — salvo se persistir por 5 quadros (a carta foi aproximada).
- **Etapas** (ao vivo): 0 = faixa fixa normal e estreita (~1 s); 1 = título localizado pelo OCR; 2 = janelas
  verticais + título com CLAHE; 3 = cabeça para baixo (só corrige uma orientação estimada errada).
- Carta encostada na borda da imagem também é lida: se o contorno passou no teste de proporção, o corte é pequeno
  (na câmera real, só o sleeve saía da imagem). O aviso "carta cortada pela borda" aparece se a leitura falhar.

### Modo ao vivo: confirmação, reidentificação, leitura em etapas e consenso
- **Confirmação:** uma trilha só aparece e vai para o OCR depois de vista em 3 quadros (detecções que piscam somem).
- **Reidentificação:** trilhas com nome que se perdem ficam 60 quadros num "cemitério"; uma detecção nova no mesmo
  lugar (IoU > 0,3) volta com o mesmo ID, o nome e os votos — a carta não recomeça a leitura a cada oclusão.
- **Leitura em etapas:** a leitura completa leva 5–8 s; na câmera cada leitura faz só uma etapa (faixa fixa + título
  localizado; janelas + CLAHE; cabeça para baixo; faixa estreita), ~1–2 s, e a próxima leitura da mesma carta tenta
  a etapa seguinte. Duas threads de OCR; prioridade para cartas sem nome; leituras de cartas que sumiram são
  descartadas sem rodar.
- **Consenso:** cada leitura vota na carta mais parecida (similaridade ≥ 0,80, nome com ≥ 8 letras se não for exato);
  duas leituras de etapas/quadros diferentes concordando confirmam o nome como MÉDIA.

### Modo ao vivo: OCR em segundo plano e orientação
`src/models/async_ocr.py` — detectar e rastrear leva ~7 ms, mas o OCR leva ~0,5 s. No modo ao vivo
(`analyze_frame(..., async_ocr=True)`), a carta corrigida é copiada para uma fila (no máximo 2 pendentes) e lida por
uma thread própria; o laço da câmera continua desenhando os quadros e, quando a leitura termina, ela é aplicada à
trilha com o mesmo ID (resultados de antes de um "reiniciar rastreamento" são descartados por um número de geração).
Na avaliação (`tools/avaliar.py`) o OCR continua síncrono, para o resultado ser determinístico.

**Orientação durante a rotação:** a correção de perspectiva de uma imagem estática ordena os cantos pela posição.
No vídeo isso fazia a carta corrigida "virar" 90° no meio de uma rotação e a faixa do nome ser desenhada no lado
errado. Agora o rastreador mantém a identidade de cada canto (`_align` + `warp_card(ordered=True)`); enquanto o nome
não foi lido a ordem é recalculada a cada quadro, e depois de identificada a orientação fica travada (se o nome foi
lido com a carta girada 180°, a ordem dos cantos é girada uma vez).

**Diagnóstico da câmera** (`src/acquisition/quality.py`): em 30 quadros, brilho máximo < 12 → "imagem escura";
diferença entre quadros < 0,05 → "imagem congelada" (câmera virtual); variância do Laplaciano < 8 → "desfocada".

## 6. Conversão em elementos gráficos
`src/visualization/overlay.py` — composição em camadas:
1. imagem original;
2. preenchimento do polígono de cada carta na cor do nível, misturado com `addWeighted` só dentro da máscara dos
   polígonos (`overlay_alpha`);
3. contorno (mais grosso e magenta na carta selecionada), 4 cantos (o superior-esquerdo branco indica a orientação
   detectada) e a faixa do nome projetada de volta com H⁻¹;
4. trajetória do centro (linha com esmaecimento: mais escura no passado);
5. rótulo `#id nome · nível similaridade` com fundo, e legenda. O texto usa Pillow porque as fontes do OpenCV não
   têm acentos ("Anel Solar", "Véu de Pássaros"). Cada texto é renderizado uma vez num *sprite* pequeno (guardado em
   cache) e colado com mistura alfa: desenhar direto no quadro custava ~4 ms por rótulo (o custo no Pillow cresce
   com o tamanho da imagem) e derrubava o modo ao vivo para ~9 quadros/s; com os sprites, ~19 ms por quadro no total.

Outras visualizações: máscara de bordas com os contornos aceitos; **mapa de calor** da densidade de bordas
(gaussiano grande sobre o Canny + `COLORMAP_JET`, misturado com a imagem); **comparação** 2×2 (original,
cinza+CLAHE+blur, Canny+morfologia, resultado); painel da carta corrigida com a ROI, a ROI colorida e a entrada
binarizada do OCR.

## 7. Interface
`app.py` (Tkinter). A análise roda numa *thread* separada; a interface consulta uma fila a cada 15 ms e descarta
quadros atrasados (fila de tamanho 2), então a janela não congela durante o OCR. A thread não acessa nenhuma
variável do Tk (só cópias simples das opções), porque o Tkinter não é seguro entre threads.

Mapeamento interface → imagem para o clique: `ViewMapper` (escala uniforme + deslocamento do letterbox).

## 8. Métricas
Ver [METRICAS.md](METRICAS.md).

## 9. VLM
**Não utilizado.** O enunciado o define como opcional. Para este problema a saída precisa ser um nome que exista
no catálogo, verificável caractere a caractere; o OCR + busca exata/aproximada atende a isso localmente, em
~0,5 s, sem custo, sem enviar imagens para fora e com taxa de identificações erradas mensurável (0 no conjunto de
teste). Um VLM poderia ser um aprofundamento futuro para *descrever* a carta, mas não foi implementado e,
portanto, não é parte da avaliação.
