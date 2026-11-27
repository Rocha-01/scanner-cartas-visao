# Pipeline — etapas, operações e justificativas

Cada etapa abaixo corresponde a um módulo em `src/`. Os parâmetros entre parênteses podem ser alterados na
interface (aba **Parâmetros**) sem editar o código; os padrões estão em `src/config.py`.

## 1. Aquisição
`src/acquisition/sources.py`

| Fonte | Classe/função | Observações |
|---|---|---|
| Imagem | `load_image` | lê os bytes e decodifica com `cv2.imdecode` (funciona com caminhos acentuados no Windows) |
| Vídeo | `VideoSource` | `cv2.VideoCapture`; confere se o 1º quadro é legível; repete ao terminar (opcional) |
| Webcam | `CameraSource` | tenta DirectShow e depois Media Foundation (Windows); 1280×720; tolera até 30 quadros perdidos seguidos |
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
1. `cv2.findContours(RETR_EXTERNAL)` na máscara: só os contornos mais externos (ignora a arte e o texto internos).
2. Descarta contornos menores que a área mínima (`min_area_pct`) e o que ocupa a imagem inteira.
3. `approxPolyDP` com tolerância crescente (2 % a 5 % do perímetro) até obter **4 vértices convexos**; se não der
   (cantos arredondados), usa o retângulo de área mínima desde que o contorno o preencha em ≥ 88 %.
4. Aceita o quadrilátero se a razão lado menor / lado maior estiver a até `max_aspect_error` (20 %) de
   63/88 = 0,716. Isso rejeita objetos quadrados, folhas de papel, celulares etc.
5. **Separação de cartas unidas:** se um contorno grande falha nos testes, ele é preenchido e erodido com raios
   crescentes (4 a 25 px) até se dividir; cada parte é dilatada de volta com o mesmo elemento estruturante
   (limitada à máscara original) e testada de novo. Resolveu 2 cartas perdidas em `multiplas_04.jpg`.
6. Os cantos são convertidos do espaço de trabalho para a imagem original (divisão pela escala).

Saída por carta: 4 cantos, fração de área, erro de proporção, preenchimento (`fill`), score geométrico, ângulo.

### 4.2 Correção de perspectiva — `warp_card`
`cv2.getPerspectiveTransform` calcula a homografia H que leva os 4 cantos (ordenados em sentido horário a partir
do superior-esquerdo; se a carta estiver deitada a ordem é girada 90°) para o retângulo 630×880.
`cv2.warpPerspective` (interpolação cúbica) gera a carta "de frente". A inversa H⁻¹ é guardada para projetar
elementos da carta de volta na imagem (a faixa do nome desenhada na tela).

### 4.3 Região de interesse e OCR — `src/models/identifier.py`, `src/preprocessing/ocr_prep.py`
A faixa do nome fica em x ∈ [5,5 %; 80 %] e y ∈ [4,7 %; 10 %] da carta corrigida (medido em cartas reais no
JARVIS-MTG; o limite direito exclui o custo de mana). Um 2º recorte até 70 % é tentado se o 1º falhar.

Pré-processamento da ROI:
1. ampliação para ~110 px de altura (o Tesseract funciona melhor com letras de 30–40 px);
2. Non-Local Means (remove ruído preservando bordas das letras);
3. CLAHE e inversão automática se o texto for claro sobre fundo escuro;
4. nitidez (*unsharp mask*) e **limiarização adaptativa** gaussiana;
5. remoção dos componentes conectados que tocam a borda (restos da moldura, não letras);
6. margem branca de 20 px.

Tesseract com `--psm 7` (uma linha) e idiomas `eng+por`, saída TSV (texto e confiança 0–100 por palavra).
Se a leitura não for boa, repete com a carta girada 180° (carta de cabeça para baixo).

### 4.4 Busca no catálogo — `src/models/catalog.py`
- Normalização: minúsculas, sem acentos e só letras/dígitos ("Anel Solar" = "anelsolar").
- Exato: dicionário com os 60 mil nomes (34.990 em inglês + 25.103 em português).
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
| BAIXA | candidatos fracos/ambíguos, ou texto aproximado com menos de 5 caracteres | laranja, **não identificada** |
| NENHUMA | nada legível, OCR desligado ou indisponível | azul |

A regra dos 5 caracteres foi criada depois de um erro real no vídeo: uma carta entrando pela borda foi lida como
"mm o" e casou com a carta "Mó" (similaridade 0,80). No vídeo, o OCR também não roda enquanto a carta toca a borda
do quadro.

**Rastreamento (vídeo)** — `src/models/tracker.py`: associação gulosa pela IoU entre os quadriláteros (≥ 0,3);
trilhas sem detecção por 8 quadros são removidas; os cantos são realinhados (evita "pulo" quando a carta gira) e
suavizados por média móvel exponencial: `cantos = α·novo + (1−α)·anterior` (`smoothing` = α). O OCR roda no
máximo uma vez por quadro, só em trilhas ainda não identificadas (e, para MÉDIA, a cada 30 quadros para tentar
confirmar), guardando sempre a melhor leitura.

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
