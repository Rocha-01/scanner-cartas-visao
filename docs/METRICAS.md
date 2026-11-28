# Avaliação e métricas

Números gerados por `python tools/avaliar.py` em 2026-11-27 (ambiente do README). Relatório completo em
[../results/relatorio_metricas.md](../results/relatorio_metricas.md); dados em
[../results/metricas_reais.csv](../results/metricas_reais.csv) e
[../results/metricas_sinteticas.csv](../results/metricas_sinteticas.csv); imagens anotadas em `results/saidas_reais/`
e `results/saidas_sinteticas/`.

A avaliação tem dois conjuntos com papéis diferentes:

| Conjunto | Pasta | O que mede | Verdade de referência |
|---|---|---|---|
| **Fotos reais** (principal) | `data_samples/imagens/` | se o sistema funciona com cartas de verdade | nomes das cartas em cada foto (`verdade_reais.json`, conferidos no catálogo) |
| Cenas sintéticas | `data_samples/sinteticas/` | precisão da localização (IoU) e casos-limite controlados | os 4 cantos exatos e o nome de cada carta (`verdade.json`) |

Anotar à mão os 4 cantos de 55 cartas reais seria impreciso; por isso a localização é medida nas cenas sintéticas e
a identificação é medida principalmente nas fotos reais.

## 1. Fotos reais

| Arquivo | Conteúdo | Resolução | Cartas |
|---|---|---|---|
| `91xdX91Fg6L.jpg` | grade de 15 cartas digitalizadas, lado a lado | 2012×1668 | 15 |
| `91e1eEo2AoL.jpg` | foto de produto: 5 cartas em pé, sobrepostas, fundo de tecido | 2560×2560 | 5 |
| `Bee_Sting_...jpg` | carta antiga (1997), título branco sobre verde, com margem | 354×472 | 1 |
| `dfc-1.jpg` | carta em português (face de carta dupla), imagem = a carta | 599×837 | 1 |
| `images (1).jpg` | a mesma grade de 15, em miniatura | 491×407 | 15 |
| `images (2).jpg` | outra grade de 15, em miniatura | 485×412 | 15 |
| `images.jpg` | cartas em português abertas em leque, miniatura | 447×447 | 3 legíveis a olho |

**Métrica:** uma carta conta como *certa* se o nome exibido com nível ALTA ou MÉDIA é a carta da verdade de referência;
*errada* se é exibido (ALTA/MÉDIA) um nome que não está na foto. Precisão = certas / (certas + erradas);
revocação = certas / cartas esperadas.

| Conjunto | Imagens | Cartas | Certas | Erradas | Precisão | Revocação | F1 |
|---|---|---|---|---|---|---|---|
| **Resolução suficiente** | 4 | 22 | **20** | **0** | **1,000** | **0,909** | **0,952** |
| Todas (com as 3 miniaturas) | 7 | 55 | 21 | 0 | 1,000 | 0,382 | 0,553 |

| Arquivo | Detectadas | Certas | Não identificadas | Tempo |
|---|---|---|---|---|
| grade 15 cartas | 15 / 15 | 14 | Blightcaster (contorno pegou só arte + texto → BAIXA) | ≈ 12 s |
| foto de produto | 5 / 5 | 5 | — | ≈ 4,5 s |
| Bee Sting | 1 / 1 | 1 (MÉDIA) | — | ≈ 6 s |
| Investigador de Segredos | 1 / 1 | 0 | lido corretamente pelo OCR, mas **ausente do catálogo** (Scryfall não tem esse nome PT) | ≈ 9 s |
| miniaturas (3 imagens) | 12 | 1 | cartas com ~95 px: OCR não é tentado (nome com ~5 px) | < 7 s |

### Antes × depois (mesmas fotos reais)

Medições nas 4 fotos legíveis (22 cartas), em ordem:

| Passo | Contornos | Certas | Erradas |
|---|---|---|---|
| Versão anterior (ajustada só nas cenas sintéticas) | 4 (a grade inteira e a foto inteira viravam "uma carta") | **0** | 0 |
| + hierarquia de contornos, máscara de bordas finas, faces de cartas duplas no catálogo, título localizado pelo OCR | 22 | 18 | 1 (Bee Sting → *"Exaustão"*) |
| + título em tons de cinza antes do CLAHE, 3 janelas verticais, nomes curtos mais rígidos, OCR em paralelo | 22 | 19 | 1 (*"LE ad"* → face *"Lead"*) |
| + títulos brancos por segmentação HSV, face × nome completo no catálogo | 22 | **20** | **0** |

Nas miniaturas, a versão intermediária também exibiu *"Fardo"* para uma carta de ~95 px; a regra de tamanho mínimo
(OCR só em cartas com ≥ 120 px de largura) eliminou esse tipo de erro.

## 2. Cenas sintéticas (posição exata conhecida)

30 imagens (35 cartas) em 6 categorias: fácil, perspectiva/rotação, difícil (desfoque, ruído, luz), várias cartas,
**limites** (casos em que se espera falha) e negativos (sem carta); e um vídeo de 120 quadros com 3 cartas.

| Métrica | Antes | Agora |
|---|---|---|
| Detecção — precisão / revocação / F1 (IoU ≥ 0,5) | 0,969 / 0,886 / 0,925 | **0,943 / 0,943 / 0,943** |
| Falsos positivos / falsos negativos | 1 / 4 | 2 / 2 |
| IoU médio das detecções corretas | 0,966 | 0,968 |
| OCR — CER médio | 0,075 | 0,058 |
| Identificação — acurácia top-1 | 93,5 % | 97,0 % |
| Identificações erradas exibidas como ALTA/MÉDIA | 0 | **0** |
| Vídeo — revocação por quadro / trocas de ID / nomes corretos | 1,000 / 0 / 3 de 3 | 1,000 / 0 / 3 de 3 |

Casos-limite resolvidos pelas melhorias feitas para as fotos reais: **cartas encostadas** (antes viravam "uma carta
deitada"; agora a regra de grupo descarta o contorno conjunto e cada carta é achada) e **fundo escuro** (antes a
faixa do nome saía deslocada; agora o título é localizado pelo OCR e a carta é identificada como ALTA).
Continuam falhando, como esperado: carta pequena (1,7 % da imagem), desfoque extremo e perspectiva extrema.

| Categoria | TP | FP | FN | Acurácia top-1 |
|---|---|---|---|---|
| fácil | 8 | 0 | 0 | 100 % |
| perspectiva/rotação | 6 | 0 | 0 | 100 % |
| difícil | 4 | 0 | 0 | 100 % |
| várias cartas | 10 | 0 | 0 | 100 % |
| limites | 5 | 2 | 2 | 80 % |
| negativo | 0 | 0 | 0 | — |

## 2b. Câmera ao vivo (gravação da equipe + câmera simulada)

**Gravação da equipe** (65 s capturados da tela, app no modo câmera): mostrou cartas "fantasmas" na textura da mesa,
a carta real trocando de número e o nome sumindo. O painel "1. Original" do modo comparação (quadros 974–1867)
contém a imagem limpa da câmera e foi usado para medir:

| Medida (899 quadros limpos) | Antes | Depois |
|---|---|---|
| Quadros com detecção falsa | 111 (12 %) | **0** |
| Números (IDs) diferentes dados à carta real | 6 | 2 |

No trecho em modo "Resultado" (620 quadros) as detecções falsas caíram de 419 para 138; as restantes vêm dos
contornos azuis desenhados pela versão antiga e gravados no vídeo (não existem numa câmera real).

**Câmera simulada** (`tools/gerar_amostras.py`): cartas reais (Forgeborn Oreads, Thirst for Meaning, Rakdos Charm,
recortadas da foto da grade) sobre mesa com textura de carpete, área iluminada e tigela branca; ruído, desfoque,
JPEG 55, tremor e variação de exposição; 200 quadros avaliados **em tempo real** (20 quadros/s, OCR em segundo plano).

| Vídeo | Carta | Nome certo (% dos quadros) | Nome errado | 1º nome | IDs |
|---|---|---|---|---|---|
| longe (~170 px) | Forgeborn Oreads | 0 % (aviso "aproxime a carta") | 0 | — | 1 |
| longe | Thirst for Meaning | 45,9 % | 0 | 3,5 s | 1 |
| longe | Rakdos Charm (deitada, encostada na área clara) | 0 % | 0 | — | 3 |
| perto (~250 px) | Forgeborn Oreads | **77,5 %** | 0 | 2,2 s | 1 |
| perto | Thirst for Meaning | 46,6 % | 0 | 3,5 s | 1 |
| perto | Rakdos Charm | 0 % | 0 | — | 2 |
| | **quadros com detecção falsa** | longe 0 de 200 · perto 0 de 200 (antes: **130 de 200**) | | | |

Avaliação em tempo real: as porcentagens variam alguns pontos entre execuções (Forgeborn de perto: 77,5–82 %). Tempo por quadro na câmera: 66 ms → **25 ms**, depois de trocar as 5 erosões da separação de cartas unidas por uma transformada de distância sobre o recorte da mancha.

Evolução nesta rodada (câmera simulada, longe): detecções falsas 130 → 3 (filtro de solidez) → 0–1 (confirmação em 3
quadros); uma versão intermediária exibiu nome errado (17 quadros "See Red"/"Canal"; depois 162 quadros "Ready",
casado com o fragmento "Oready") — corrigido com similaridade mínima 0,82 e casamento aproximado só para nomes com
≥ 8 letras. Versão final: **0 nomes errados**.

## 3. Desempenho

| Medida | Valor |
|---|---|
| Pré-processamento (redimensionar + cinza + CLAHE + blur + Canny + morfologia) | ≈ 2,5 ms |
| Busca de contornos (3 máscaras + seleção) | ≈ 20 ms (era ≈ 4 ms com 1 máscara) |
| OCR por carta (até 9 tentativas, para no primeiro ALTA) | ≈ 0,3–1,5 s; média 1,25 s nas sintéticas |
| Imagem com 5 / 15 cartas reais (OCR de 4 cartas em paralelo) | ≈ 4,5 s / ≈ 12 s |
| Vídeo — mediana por quadro | ≈ 11 ms (≈ 88 quadros/s de processamento) |
| Modo ao vivo (com painel) | ≈ 19 ms por quadro; OCR em segundo plano |

A mudança para fotos reais deixou o OCR mais caro por carta (mais tentativas quando a primeira falha). Duas medidas
compensam: as cartas são lidas em paralelo (4 processos do Tesseract) e a busca para no primeiro resultado ALTA — na
foto de produto o tempo caiu de 11,6 s para 4,5 s depois dessas duas medidas.

## 4. Varredura de parâmetros (detecção, cenas sintéticas, OCR desligado)

| Configuração | Precisão | Revocação | F1 | IoU médio |
|---|---|---|---|---|
| **padrão** (blur 5, Canny 40/140, CLAHE 2, morfologia 5) | 0,971 | 0,943 | 0,957 | 0,968 |
| sem blur (kernel 1) | 1,000 | 0,886 | 0,939 | 0,969 |
| Canny sensível (10/40) | 0,939 | 0,886 | 0,912 | 0,971 |
| Canny rígido (150/300) | 0,889 | 0,914 | 0,901 | 0,928 |
| sem CLAHE | 0,971 | 0,943 | 0,957 | 0,974 |
| sem morfologia (kernel 1) | 0,914 | 0,914 | 0,914 | 0,972 |
| tolerância de proporção 5 % | 0,966 | 0,800 | 0,875 | 0,968 |

Leitura: com três máscaras combinadas, o detector ficou bem menos sensível a cada parâmetro isolado (na versão de uma
máscara, tirar o blur derrubava a revocação de 0,886 para 0,571). A **morfologia** continua importante (F1 cai para
0,914 sem ela). O **Canny rígido** perde a borda externa e reduz o IoU. **Sem CLAHE** o F1 sintético sobe um pouco
(0,957); o CLAHE foi mantido porque ajuda nas sombras de fotos reais — e, na leitura do título, ele é usado só como
segunda tentativa, porque atrapalhou fotos reais (realça a textura da arte junto ao título).

## 5. Análise dos erros

| Caso | O que aconteceu | Causa |
|---|---|---|
| Blightcaster (grade real) | contorno pegou só arte + caixa de texto; título fora da carta corrigida → BAIXA | arte escura sem borda visível entre ela e a moldura; o retângulo interno tem proporção de carta |
| Investigador de Segredos | OCR leu o nome certo; nenhum candidato → BAIXA | dado ausente: na Scryfall essa carta não tem nome em português |
| Miniaturas (~95 px por carta) | cartas detectadas, OCR não tentado | nome com ~5 px de altura; o limite mínimo (120 px de largura) evita nomes inventados |
| Cartas em leque | uma só detecção | cartas sobrepostas sem contorno completo, título parcialmente coberto e baixa resolução |
| *"Exaustão"*, *"Fardo"*, *"Lead"* (versão intermediária) | nomes errados exibidos como MÉDIA | lixo do OCR casando com nomes curtos/faces; **corrigido** com as regras de segurança — 0 erros na versão final |
| Carta pequena / desfoque / perspectiva extrema (sintéticas) | não detectada ou ilegível | limites do método (ver README) |

## Ameaças à validade
- O conjunto real é pequeno (7 imagens, 55 cartas) e vem da internet (digitalizações e fotos de produto com boa luz).
  Fotos de celular com reflexo do plástico protetor, cartas gastas ou mão na frente devem ter desempenho menor.
- As melhorias foram desenvolvidas olhando as mesmas fotos reais em que são medidas (não há conjunto de validação
  separado). Para medir de forma independente, acrescente fotos novas da equipe em `data_samples/imagens/` e em
  `verdade_reais.json` e rode `tools/avaliar.py`.
