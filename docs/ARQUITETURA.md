# Arquitetura

## Visão geral

```mermaid
flowchart LR
    subgraph Entrada["1-2 · Aquisição e validação (src/acquisition)"]
        A1[Imagem] --> V[validate_frame]
        A2[Vídeo] --> V
        A3[Webcam] --> V
    end
    subgraph Pre["3 · Pré-processamento (src/preprocessing)"]
        P1[Redimensionar<br/>proporção mantida] --> P2[Cinza + CLAHE] --> P3[Gaussiano] --> P4[Canny] --> P5[Dilatação +<br/>fechamento]
    end
    subgraph CV["4-5 · Visão e interpretação (src/models)"]
        D1[Contornos →<br/>quadriláteros 63:88] --> D2[Homografia<br/>630×880]
        D2 --> O1[ROI do nome →<br/>pré-proc. OCR] --> O2[Tesseract] --> O3[Catálogo<br/>exato + trigramas] --> O4[Nível de<br/>confiança]
        D1 --> T[Rastreador IoU +<br/>suavização EMA]
    end
    subgraph Vis["6 · Representação (src/visualization)"]
        G1[Camadas: preenchimento α,<br/>contornos, ROI, trajetória, rótulos]
        G2[Bordas / mapa de calor /<br/>comparação]
    end
    subgraph UI["7 · Interface (app.py)"]
        U1[Tkinter + thread de processamento]
    end
    subgraph Met["8 · Métricas (src/metrics, tools/avaliar.py)"]
        M1[IoU, P/R/F1, CER,<br/>acurácia, ms, FPS]
    end
    V --> P1
    P5 --> D1
    O4 --> G1
    T --> G1
    G1 --> U1
    G2 --> U1
    U1 -. parâmetros .-> Pre
    U1 -. parâmetros .-> CV
    CV --> M1
```

## Módulos

| Módulo | Responsabilidade | Depende de |
|---|---|---|
| `src/config.py` | caminhos relativos à raiz; `Params` (imutável) com todos os parâmetros da interface | — |
| `src/acquisition/sources.py` | ler imagem/vídeo/câmera, validar e padronizar o quadro (`InputError`) | OpenCV |
| `src/preprocessing/pipeline.py` | redimensionar, cinza, CLAHE, gaussiano, Canny, morfologia | config |
| `src/preprocessing/ocr_prep.py` | preparar a ROI do nome para o OCR | — |
| `src/models/card_detector.py` | contornos → quadriláteros de carta; separação por erosão; homografia | preprocessing |
| `src/models/ocr.py` | chamar o Tesseract (subprocesso, TSV) e localizar o executável | — |
| `src/models/catalog.py` | carregar o CSV e buscar nomes (exato + trigramas + `difflib`) | text |
| `src/models/text.py` | normalização e limpeza de texto | — |
| `src/models/identifier.py` | ROI → OCR → catálogo → nível de confiança; carta girada 180° | ocr, catalog |
| `src/models/tracker.py` | IDs entre quadros, suavização, orientação dos cantos, trajetória, quando rodar o OCR | metrics.geometry |
| `src/models/async_ocr.py` | fila + thread de OCR para o modo ao vivo | identifier |
| `src/acquisition/quality.py` | aviso de câmera escura, congelada ou desfocada | — |
| `src/pipeline.py` | `ScannerPipeline.analyze_image` / `analyze_frame` (orquestra tudo e mede o tempo de cada etapa) | todos acima |
| `src/visualization/mapping.py` | `ViewMapper` (imagem ↔ interface), `card_to_image` (carta ↔ imagem) | — |
| `src/visualization/overlay.py` | desenho em camadas, bordas, mapa de calor, comparação | pipeline |
| `src/metrics/` | IoU de polígonos, associação predição↔verdade, Levenshtein/CER, FPS | — |
| `src/synthetic.py` | cartas e cenas sintéticas com verdade de referência | — |
| `app.py` | interface, threads, eventos de clique, salvar resultado | pipeline, visualization |
| `camera.py` | modo ao vivo (janela OpenCV), controles deslizantes, teclas, inventário CSV | pipeline, visualization |
| `tools/avaliar.py` | métricas no conjunto de teste, varredura de parâmetros, relatório | pipeline, metrics |

## Espaços de coordenadas

```
CARTA (630×880) ──H⁻¹──► IMAGEM ORIGINAL ◄──÷ escala── TRABALHO (maior lado 960 px)
                               │
                               └──× s + deslocamento──► INTERFACE (canvas, letterbox)
```

- **Trabalho → original:** `p_original = p_trabalho / escala` (`PreprocessResult.to_original`).
- **Carta → original:** `cv2.perspectiveTransform(p, H⁻¹)` (`card_to_image`), usada para desenhar a ROI do nome.
- **Original → interface:** `s = min(L_canvas / L_img, A_canvas / A_img)`, `p_ui = p·s + (desl_x, desl_y)`;
  o clique faz o caminho inverso e `pointPolygonTest` decide qual carta foi clicada.

## Fluxo de execução no vídeo/câmera

```mermaid
sequenceDiagram
    participant UI as Interface (thread principal)
    participant W as Thread de processamento
    participant P as ScannerPipeline
    participant O as Thread de OCR
    UI->>W: iniciar (fonte, parâmetros)
    loop cada quadro
        W->>W: ler quadro (ignora quadro perdido)
        W->>P: analyze_frame(quadro, params)
        P->>P: pré-processar, detectar, rastrear
        P->>O: agenda OCR de ≤ 1 trilha não identificada (não espera)
        O-->>P: leituras prontas (aplicadas no quadro seguinte)
        P-->>W: FrameAnalysis
        W->>W: desenhar (modo atual)
        W-->>UI: fila (descarta o mais antigo se cheia)
    end
    UI->>UI: a cada 15 ms: mostra o último quadro e as métricas
```

## Decisões (resumo)
| Decisão | Alternativa | Motivo |
|---|---|---|
| Detecção clássica (contornos) | YOLO/segmentação treinada | Carta é um retângulo de proporção conhecida; método explicável, sem dataset anotado nem GPU, ~5 ms por imagem |
| Tesseract | EasyOCR | Sem PyTorch (~2 GB); roda em qualquer PC; já validado no JARVIS-MTG |
| Busca exata + trigramas + `difflib` | Levenshtein em todo o catálogo | 60 mil nomes: pré-seleção por trigramas reduz a 150 comparações |
| Tkinter | Streamlit/Gradio | Câmera ao vivo com baixa latência e clique sobre a imagem; já vem com o Python |
| Dados sintéticos para métricas | Fotos reais | Verdade de referência exata (cantos e nomes) e sem problemas de direitos de imagem |
| Sem VLM | VLM local/serviço | Opcional; a saída precisa ser verificável contra o catálogo (ver PIPELINE.md §9) |
