# Relatório de métricas (gerado por `tools/avaliar.py`)

Gerado em 2026-11-26 15:26. Ambiente: Catálogo: 34990 cartas; OCR: tesseract v5.5.3.20260724 (eng+por).

## Imagens — resumo

| Métrica | Valor |
|---|---|
| Imagens / cartas na verdade de referência | 30 / 35 |
| Detecção — precisão / revocação / F1 (IoU ≥ 0,5) | 0.969 / 0.886 / 0.925 |
| Falsos positivos / falsos negativos | 1 / 4 |
| IoU médio das detecções corretas | 0.966 |
| OCR — CER médio | 0.082 |
| OCR — nomes lidos sem nenhum erro | 83.9 % |
| Identificação — acurácia top-1 (cartas detectadas) | 93.5 % |
| Identificação — cobertura (ALTA ou MÉDIA) | 93.5 % |
| Identificações erradas exibidas como ALTA/MÉDIA | 0 |
| Tempo total por imagem (mediana) | 352.1 ms |
| Tempo de OCR + busca por carta (média) | 659.1 ms |

Tempo médio por etapa (ms): redimensionar = 1.3, cinza+clahe+blur = 0.7, canny+morfologia = 1.1, contornos = 3.8, perspectiva+ocr = 761.2, total = 768.7

## Por categoria

| Categoria | TP | FP | FN | Acurácia top-1 | CER médio |
|---|---|---|---|---|---|
| fácil | 8 | 0 | 0 | 100 % | 0.000 |
| perspectiva/rotação | 6 | 0 | 0 | 100 % | 0.000 |
| difícil | 4 | 0 | 0 | 100 % | 0.033 |
| várias cartas | 10 | 0 | 0 | 100 % | 0.005 |
| limites | 3 | 1 | 4 | 33 % | 0.782 |
| negativo | 0 | 0 | 0 | — | — |

## Casos com erro ou incerteza

| Arquivo | Verdade | OCR | Previsto | Nível | CER |
|---|---|---|---|---|---|
| dificil_01.jpg | Nyxborn Eidolon | Nx born Eidolon | Nyxborn Eidolon | MÉDIA | 0.133 |
| multiplas_03.jpg | Tirano da Discórdia | Tirano da Discérdia | Tirano da Discórdia | MÉDIA | 0.053 |
| limite_01_carta_pequena.jpg | Coordinated Charge | — | — | NÃO DETECTADA | 1.0 |
| limite_02_desfoque_extremo.jpg | Cackling Observer | — | — | NENHUMA | 1.0 |
| limite_03_cartas_encostadas.jpg | Archangel of Strife | — | — | NÃO DETECTADA | 1.0 |
| limite_03_cartas_encostadas.jpg | Véu de Pássaros | — | — | NÃO DETECTADA | 1.0 |
| limite_04_fundo_escuro.jpg | Knight of Sursi | E E DE EE DS SSD HAO | — | BAIXA | 1.067 |
| limite_05_perspectiva_extrema.jpg | Elvish Archdruid | — | — | NÃO DETECTADA | 1.0 |
| limite_06_reflexo_no_nome.jpg | Armadura de Placas | Armad:.... de Placas | Armadura de Placas | MÉDIA | 0.278 |

## Vídeo (data_samples/video/mesa_demo.mp4)

| Métrica | Valor |
|---|---|
| quadros | 120 |
| revocacao por quadro | 1.000 |
| trocas de id | 0 |
| trilhas com nome correto | 3/3 |
| ms por quadro medio | 55.1 |
| ms por quadro mediana | 7.2 |
| fps processamento | 138.2 |

## Varredura de parâmetros (detecção, OCR desligado)

| Configuração | Precisão | Revocação | F1 | IoU médio | ms/imagem |
|---|---|---|---|---|---|
| padrão (blur 5, Canny 40/140) | 0.969 | 0.886 | 0.925 | 0.966 | 6.4 |
| sem blur (kernel 1) | 0.952 | 0.571 | 0.714 | 0.961 | 5.7 |
| blur forte (kernel 15) | 0.968 | 0.857 | 0.909 | 0.924 | 5.7 |
| Canny sensível (10/40) | 0.905 | 0.543 | 0.679 | 0.959 | 5.8 |
| Canny rígido (150/300) | 1.000 | 0.943 | 0.971 | 0.908 | 5.3 |
| sem CLAHE (clip 0.1) | 0.969 | 0.886 | 0.925 | 0.975 | 4.7 |
| sem morfologia (kernel 1) | 0.969 | 0.886 | 0.925 | 0.957 | 4.6 |
| tolerância proporção 5% | 0.963 | 0.743 | 0.839 | 0.965 | 5.1 |
