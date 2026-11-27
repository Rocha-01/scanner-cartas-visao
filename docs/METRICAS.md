# Avaliação e métricas

Os números abaixo foram gerados por `python tools/avaliar.py` em 2026-11-26 (ambiente do README). O relatório
completo, com todos os casos, está em [../results/relatorio_metricas.md](../results/relatorio_metricas.md); os
dados por carta em [../results/metricas_imagens.csv](../results/metricas_imagens.csv) e as imagens anotadas em
`results/saidas/`.

## Conjunto de teste

Gerado por `tools/gerar_amostras.py` (determinístico, sementes fixas). Cada imagem tem a **verdade de referência**
em `data_samples/imagens/verdade.json`: os 4 cantos exatos e o nome de cada carta.

| Categoria | Imagens | Cartas | O que testa |
|---|---|---|---|
| fácil | 8 | 8 | carta frontal, rotação ≤ 10° |
| perspectiva/rotação | 6 | 6 | rotação até 40°, topo 5–14 % mais estreito, 1 de cabeça para baixo, fundos madeira/feltro |
| difícil | 4 | 4 | desfoque σ = 2,2; ruído σ = 14; gradiente de luz 60 %; combinação |
| várias cartas | 4 | 10 | 2 ou 3 cartas, próximas |
| limites | 6 | 7 | **falha esperada**: carta pequena (1,7 % da imagem), desfoque σ = 5, cartas encostadas, fundo preto, perspectiva extrema, reflexo no nome |
| negativo | 2 | 0 | mesa vazia; objeto quadrado claro (não tem proporção de carta) |
| **vídeo** | 120 quadros | 3 | carta deslizando e girando, carta girando 90°, carta entrando pela borda |

Nomes: 20 em inglês e 20 em português sorteados do catálogo (só letras, 4–22 caracteres).

## Métricas escolhidas

| Tipo | Métrica | Definição |
|---|---|---|
| Qualidade — detecção | **Precisão, revocação, F1** | associação gulosa predição↔verdade com **IoU ≥ 0,5** entre os quadriláteros (`cv2.intersectConvexConvex`) |
| Qualidade — localização | **IoU médio** | média do IoU das detecções corretas (quão justo é o contorno) |
| Qualidade — OCR | **CER** | distância de Levenshtein / nº de caracteres do nome verdadeiro, após normalizar caixa e acentos |
| Qualidade — identificação | **Acurácia top-1** | % de cartas detectadas cujo 1º candidato (ALTA/MÉDIA) é a carta certa |
| Qualidade — segurança | **Identificações erradas exibidas** | cartas mostradas como ALTA/MÉDIA com o nome errado (o erro mais grave para o usuário) |
| Qualidade — vídeo | revocação por quadro, **trocas de ID**, nome correto por trilha | só quadros em que a carta está inteira na imagem |
| Desempenho | **ms por etapa**, ms por imagem, ms de OCR por carta, **quadros/s** | `time.perf_counter()` |

## Resultados — imagens

| Métrica | Valor |
|---|---|
| Detecção — precisão / revocação / F1 | **0,969 / 0,886 / 0,925** |
| Falsos positivos / falsos negativos | 1 / 4 (todos na categoria *limites*) |
| IoU médio | 0,966 |
| CER médio | 0,075 |
| Nomes lidos sem nenhum erro | 83,9 % |
| Acurácia top-1 | 93,5 % (29 de 31 cartas detectadas) |
| Identificações erradas exibidas como ALTA/MÉDIA | **0** |
| Tempo por imagem — mediana | 369 ms |
| OCR + busca por carta — média | 673 ms |

| Categoria | Acertos de detecção | FP | FN | Acurácia top-1 | CER médio |
|---|---|---|---|---|---|
| fácil | 8/8 | 0 | 0 | 100 % | 0,000 |
| perspectiva/rotação | 6/6 | 0 | 0 | 100 % | 0,000 |
| difícil | 4/4 | 0 | 0 | 100 % | 0,033 |
| várias cartas | 10/10 | 0 | 0 | 100 % | 0,005 |
| limites | 3/7 | 1 | 4 | 33 % | 0,715 |
| negativo | — | 0 | 0 | — | — |

Tempo médio por etapa (ms): redimensionar 1,3 · cinza+CLAHE+blur 0,8 · Canny+morfologia 1,3 · contornos 3,7 ·
perspectiva+OCR 774. **A detecção inteira custa ~7 ms; o OCR é > 99 % do tempo.**

## Resultados — vídeo (120 quadros, 960×540)

| Métrica | Valor |
|---|---|
| Revocação por quadro (cartas inteiras) | 1,000 (0,996 antes da correção da ordem dos cantos) |
| Trocas de ID | 0 |
| Trilhas com o nome correto no fim | 3 de 3 |
| Tempo por quadro — mediana / média | 6,4 ms / 52,7 ms |
| Taxa de processamento (mediana) | ≈ 156 quadros/s |

A média é maior que a mediana porque, nos poucos quadros em que o OCR roda, o quadro leva 0,5–1 s. Na interface,
com o desenho e a exibição, a taxa observada foi de ~16 quadros/s (limitada pelo FPS do vídeo, 20).

## Modo ao vivo (`camera.py`)

| Medida | Valor | Como |
|---|---|---|
| Tempo por quadro (análise + desenho + painel), mediana | 18,7 ms | vídeo de demonstração como câmera simulada, 110 quadros |
| Pior quadro | ~70 ms | idem — antes do OCR em segundo plano, o quadro com OCR levava 0,5–1 s |
| Cartas identificadas no inventário | 3 de 3, todas ALTA | idem |
| Webcam real 1280×720 | 32 quadros/s | 90 quadros; câmera tampada/sem luz (aviso "imagem escura" exibido) |

Evolução da taxa de quadros durante o desenvolvimento: 9 qps (texto desenhado no quadro inteiro pelo Pillow) →
16 qps limitados pelo vídeo de 20 qps, ~50 qps de capacidade (texto em sprites com cache).

## Varredura de parâmetros (efeito do pré-processamento na detecção, OCR desligado)

| Configuração | Precisão | Revocação | F1 | IoU médio |
|---|---|---|---|---|
| **padrão** (blur 5, Canny 40/140, CLAHE 2, morfologia 5) | 0,969 | 0,886 | 0,925 | 0,966 |
| sem blur (kernel 1) | 0,952 | **0,571** | 0,714 | 0,961 |
| blur forte (kernel 15) | 0,968 | 0,857 | 0,909 | 0,924 |
| Canny sensível (10/40) | 0,905 | **0,543** | 0,679 | 0,959 |
| Canny rígido (150/300) | 1,000 | 0,943 | **0,971** | **0,908** |
| sem CLAHE | 0,969 | 0,886 | 0,925 | 0,975 |
| sem morfologia | 0,969 | 0,886 | 0,925 | 0,957 |
| tolerância de proporção 5 % | 0,963 | 0,743 | 0,839 | 0,965 |

Leitura:
- **O filtro gaussiano é a operação mais importante**: sem ele a textura da mesa gera bordas que se unem ao contorno
  das cartas e a revocação cai 31 pontos. Blur excessivo arredonda os cantos e reduz o IoU.
- **Canny sensível** tem o mesmo problema (bordas do fundo). **Canny rígido** teve o maior F1 porque recupera casos
  da categoria *limites*, mas com IoU menor: ele perde a borda externa (preto sobre fundo escuro) e encontra a
  moldura interna — exatamente o que desloca a faixa do nome e faz o OCR falhar. Mantivemos 40/140 porque o
  objetivo final é ler o nome, não só detectar.
- **CLAHE e morfologia** não mudaram o F1 neste conjunto sintético (iluminação controlada, bordas nítidas); o
  CLAHE até reduz um pouco o IoU. Foram mantidos como precaução para câmera real (sombra da mão, luz desigual,
  cantos arredondados), mas **este conjunto não demonstra esse ganho** — é uma limitação da avaliação, e os dois
  podem ser desligados na interface (CLAHE 0,1; morfologia 1) para comparar ao vivo.
- **Tolerância de proporção** de 5 % é rígida demais com perspectiva: a carta inclinada parece mais "baixa".

## Análise dos erros

| Caso | O que aconteceu | Causa | Tipo |
|---|---|---|---|
| `limite_01_carta_pequena` | não detectada | carta com 1,7 % da área, abaixo do mínimo de 3 %. Com área mínima de 1 % ela é detectada, mas o OCR lê "NC a at - at" (BAIXA): o nome tem ~8 px de altura na imagem | FN |
| `limite_02_desfoque_extremo` | detectada, OCR vazio → NENHUMA | letras ilegíveis; o sistema **não chuta** | OCR |
| `limite_03_cartas_encostadas` | 1 detecção para 2 cartas | sem espaço entre elas não há "pescoço" para a erosão separar; duas cartas 63×88 lado a lado têm razão 0,70, quase a de uma carta deitada | FP + 2 FN |
| `limite_04_fundo_escuro` | detectada, OCR "TSS - ---e" → BAIXA | a borda preta some no fundo preto; o contorno achado é a moldura interna, a ROI do nome sai deslocada | OCR |
| `limite_05_perspectiva_extrema` | não detectada | topo 60 % mais estreito: a razão dos lados médios sai da tolerância de 20 % | FN |
| `limite_06_reflexo_no_nome` | OCR "Armad:.... de Placas" → MÉDIA, **correta** | reflexo apaga letras; a busca aproximada recupera o nome | acerto parcial |
| `dificil_01` (desfoque σ 2,2) | OCR "Nx born Eidolon" → MÉDIA, correta | idem | acerto parcial |
| vídeo (versão anterior) | carta entrando lida como "mm o" → "Mó" (MÉDIA, **errada**) | OCR de uma carta cortada pela borda + nome curto no catálogo | **corrigido**: textos < 5 caracteres não passam de BAIXA e não há OCR com a carta tocando a borda |

Em todos os erros de leitura, o nível exibido foi BAIXA ou NENHUMA: **nenhuma identificação errada foi apresentada
como confiável** no conjunto atual.

## Ameaças à validade
- Conjunto **sintético** e pequeno (35 cartas): mede o comportamento do método, não o desempenho esperado com fotos
  reais (reflexo de plástico protetor, cartas gastas, molduras antigas, desfoque de movimento real).
- A mesma fonte tipográfica foi usada em todas as cartas sintéticas; cartas reais usam a fonte *Beleren*.
- Os limiares padrão foram ajustados olhando este mesmo conjunto (não há conjunto de validação separado).
- Para uma avaliação com fotos reais, basta acrescentar as fotos em `data_samples/imagens/` e suas entradas em
  `verdade.json` (cantos e nome) e rodar `tools/avaliar.py` de novo.
