# Relatório de métricas (gerado por `tools/avaliar.py`)

Gerado em 2026-11-27 17:53. Ambiente: Catálogo: 34990 cartas; OCR: tesseract v5.5.3.20260724 (eng+por).

## Fotos reais (conjunto principal — data_samples/imagens)

Identificação: uma carta conta como certa quando o nome exibido como ALTA ou MÉDIA é a carta da verdade de referência; errada quando é exibido um nome que não está na imagem.

| Conjunto | Imagens | Cartas | Certas | Erradas | Precisão | Revocação | F1 | ms/imagem (mediana) |
|---|---|---|---|---|---|---|---|---|
| Resolução suficiente | 4 | 22 | 20 | 0 | 1.000 | 0.909 | 0.952 | 7146 |
| Todas (inclui baixa resolução) | 7 | 55 | 21 | 0 | 1.000 | 0.382 | 0.553 | 5363 |

| Arquivo | Resolução | Esperadas | Detectadas | Certas | Erradas | Não identificadas | ms |
|---|---|---|---|---|---|---|---|
| 91xdX91Fg6L.jpg | 2012x1668 | 15 | 15 | 14 | 0 | Blightcaster | 11496 |
| 91e1eEo2AoL.jpg | 2560x2560 | 5 | 5 | 5 | 0 | — | 1949 |
| Bee_Sting_card_from_Portal-354x472_large.jpg | 354x472 | 1 | 1 | 1 | 0 | — | 5363 |
| dfc-1.jpg | 599x837 | 1 | 1 | 0 | 0 | Investigador de Segredos (fora do catálogo: Investigador de Segredos) | 8930 |
| images (1).jpg | 491x407 | 15 | 10 | 0 | 0 | baixa resolução — 15 carta(s) | 33 |
| images (2).jpg | 485x412 | 15 | 1 | 0 | 0 | baixa resolução — 15 carta(s) | 6686 |
| images.jpg | 447x447 | 3 | 1 | 1 | 0 | baixa resolução — 2 carta(s) | 5032 |

## Cenas sintéticas (data_samples/sinteticas) — posição exata conhecida

| Métrica | Valor |
|---|---|
| Imagens / cartas na verdade de referência | 30 / 35 |
| Detecção — precisão / revocação / F1 (IoU ≥ 0,5) | 0.971 / 0.943 / 0.957 |
| Falsos positivos / falsos negativos | 1 / 2 |
| IoU médio das detecções corretas | 0.968 |
| OCR — CER médio | 0.058 |
| OCR — nomes lidos sem nenhum erro | 84.8 % |
| Identificação — acurácia top-1 (cartas detectadas) | 97.0 % |
| Identificação — cobertura (ALTA ou MÉDIA) | 97.0 % |
| Identificações erradas exibidas como ALTA/MÉDIA | 0 |
| Tempo total por imagem (mediana) | 381.7 ms |
| Tempo de OCR + busca por carta (média) | 1146.4 ms |

Tempo médio por etapa (ms): redimensionar = 1.0, cinza+clahe+blur = 0.6, canny+morfologia = 0.8, contornos = 6.3, perspectiva+ocr = 1343.5, total = 1352.8

## Por categoria

| Categoria | TP | FP | FN | Acurácia top-1 | CER médio |
|---|---|---|---|---|---|
| fácil | 8 | 0 | 0 | 100 % | 0.000 |
| perspectiva/rotação | 6 | 0 | 0 | 100 % | 0.050 |
| difícil | 4 | 0 | 0 | 100 % | 0.033 |
| várias cartas | 10 | 0 | 0 | 100 % | 0.000 |
| limites | 5 | 1 | 2 | 80 % | 0.294 |
| negativo | 0 | 0 | 0 | — | — |

## Casos com erro ou incerteza

| Arquivo | Verdade | OCR | Previsto | Nível | CER |
|---|---|---|---|---|---|
| perspectiva_05.jpg | Reprovação | Reprovação SO | Reprovação | ALTA | 0.3 |
| dificil_01.jpg | Nyxborn Eidolon | Nx born Eidolon | Nyxborn Eidolon | MÉDIA | 0.133 |
| limite_01_carta_pequena.jpg | Coordinated Charge | — | — | NÃO DETECTADA | 1.0 |
| limite_02_desfoque_extremo.jpg | Cackling Observer | fi Mu | — | BAIXA | 0.882 |
| limite_04_fundo_escuro.jpg | Knight of Sursi | Knight of Sursi oo | Knight of Sursi | ALTA | 0.2 |
| limite_05_perspectiva_extrema.jpg | Elvish Archdruid | — | — | NÃO DETECTADA | 1.0 |
| limite_06_reflexo_no_nome.jpg | Armadura de Placas | Armada... .. de Placas | Armadura de Placas | MÉDIA | 0.389 |

## Câmera ao vivo simulada (tempo real, OCR em segundo plano)

Cartas reais recortadas da grade, sobre mesa com textura de carpete e área iluminada, com ruído, desfoque,
JPEG, tremor e variação de exposição (`tools/gerar_amostras.py`). 200 quadros a 20 quadros/s.

| Vídeo | Carta | Quadros visível | Nome certo | Nome errado | 1º nome (s) | IDs |
|---|---|---|---|---|---|---|
| camera_simulada | Forgeborn Oreads | 200 | 0.0 % | 0 | — | 1 |
| camera_simulada | Thirst for Meaning | 148 | 45.9 % | 0 | 3.5 | 1 |
| camera_simulada | Rakdos Charm | 90 | 0.0 % | 0 | — | 3 |
| camera_simulada | *quadros com detecção falsa* | 0 de 200 | | | | 25.6 ms/quadro |
| camera_simulada_perto | Forgeborn Oreads | 200 | 77.5 % | 0 | 2.2 | 1 |
| camera_simulada_perto | Thirst for Meaning | 146 | 46.6 % | 0 | 3.5 | 1 |
| camera_simulada_perto | Rakdos Charm | 90 | 0.0 % | 0 | — | 2 |
| camera_simulada_perto | *quadros com detecção falsa* | 0 de 200 | | | | 24.7 ms/quadro |

## Vídeo (data_samples/video/mesa_demo.mp4)

| Métrica | Valor |
|---|---|
| quadros | 120 |
| revocacao por quadro | 0.986 |
| trocas de id | 0 |
| trilhas com nome correto | 3/3 |
| ms por quadro medio | 57.9 |
| ms por quadro mediana | 11.2 |
| fps processamento | 88.9 |

## Varredura de parâmetros (detecção, OCR desligado)

| Configuração | Precisão | Revocação | F1 | IoU médio | ms/imagem |
|---|---|---|---|---|---|
| padrão (blur 5, Canny 40/140) | 0.971 | 0.943 | 0.957 | 0.968 | 10.2 |
| sem blur (kernel 1) | 1.000 | 0.886 | 0.939 | 0.969 | 10.6 |
| blur forte (kernel 15) | 0.969 | 0.886 | 0.925 | 0.968 | 9.1 |
| Canny sensível (10/40) | 0.970 | 0.914 | 0.941 | 0.968 | 9.7 |
| Canny rígido (150/300) | 0.914 | 0.914 | 0.914 | 0.928 | 9.4 |
| sem CLAHE (clip 0.1) | 0.971 | 0.943 | 0.957 | 0.975 | 9.6 |
| sem morfologia (kernel 1) | 0.914 | 0.914 | 0.914 | 0.972 | 15.0 |
| tolerância proporção 5% | 0.966 | 0.800 | 0.875 | 0.968 | 9.9 |
