# Scanner de Cartas — Visão Computacional

Aplicação em Python que **localiza cartas colecionáveis (Magic: The Gathering) em fotos, vídeos ou na webcam,
corrige a perspectiva de cada uma, lê o nome com OCR e o identifica num catálogo local** de 34.990 cartas
(nomes em inglês e português). Os resultados aparecem sobre a imagem: contornos, cantos, faixa do nome, rótulos
coloridos pelo nível de confiança, trajetórias no vídeo, mapa de calor e comparação entre as etapas.

**Avaliado em fotos reais de cartas:** em 4 fotos com resolução suficiente (22 cartas — grade de 15 cartas, foto de
produto com cartas sobrepostas, carta antiga de 1997 e carta em português), **20 cartas foram identificadas e nenhuma
foi identificada errado** (precisão 1,00, revocação 0,91).

> Projeto final da disciplina de Visão Computacional e Inteligência Multimodal — equipe: **Gabriel Rocha Silva,
> João Pedro Meira e João Victor Gomes Pereira**. É uma versão **simplificada e
> reorganizada** do módulo `pc-scanner` do projeto pessoal JARVIS-MTG (ver [Origem e créditos](#fontes-e-créditos)).

![Grade de 15 cartas reais identificadas](docs/capturas/saida_real_91xdX91Fg6L.jpg)

## Sumário
- [Problema e público](#problema-e-público)
- [Funcionalidades](#funcionalidades)
- [Instalação](#instalação)
- [Execução](#execução)
- [Interface, controles e parâmetros](#interface-controles-e-parâmetros)
- [Pipeline](#pipeline)
- [Computação Gráfica](#relação-com-computação-gráfica)
- [Arquitetura e estrutura das pastas](#arquitetura-e-estrutura-das-pastas)
- [Métricas e resultados](#métricas-e-resultados)
- [Exemplos de entrada e saída](#exemplos-de-entrada-e-saída)
- [Limitações conhecidas](#limitações-conhecidas)
- [Ética e privacidade](#ética-e-privacidade)
- [Fontes e créditos](#fontes-e-créditos)
- [Uso de inteligência artificial](#uso-de-inteligência-artificial)
- [Equipe e contribuições](#equipe-e-contribuições)

## Problema e público

Quem tem uma coleção física de cartas precisa catalogá-la (para montar decks, vender, trocar ou controlar estoque
numa loja). Digitar o nome de centenas de cartas é lento e sujeito a erro. **Entrada:** foto, vídeo ou webcam de uma
ou mais cartas sobre uma mesa. **Saída:** a posição de cada carta, a carta "desentortada", o nome lido e o nome
identificado no catálogo, com um nível de confiança (ALTA / MÉDIA / BAIXA / NENHUMA).

**Público:** colecionadores, jogadores e lojas (contexto *comércio e controle de estoque*).
**Resultado esperado:** identificar corretamente as cartas legíveis e **avisar** — em vez de chutar — quando não
há evidência suficiente.

## Funcionalidades
- Entrada por **imagem**, **vídeo**, **webcam** ou **amostras de demonstração** que acompanham o projeto.
- Detecção de **várias cartas** por quadro (contornos de três máscaras + aproximação poligonal + teste da proporção
  63:88 mm + seleção pela hierarquia de contornos): cartas lado a lado numa grade, cartas encostadas, sobrepostas
  ou unidas pela sombra (separação por erosão).
- **Correção de perspectiva** (homografia) de cada carta para 630 × 880 px.
- **OCR local** (Tesseract) do nome: faixa fixa → **localização do título pelo OCR** quando o contorno achado não é
  exatamente a borda da carta → janelas alternativas e **segmentação por cor** para títulos brancos de cartas antigas;
  leitura com a carta girada 180°; várias cartas lidas em paralelo.
- **Busca aproximada** no catálogo (inglês e português, cada face de cartas duplas indexada) com nível de confiança
  e lista de candidatos; cartas pequenas demais na imagem não recebem nome inventado.
- **Modo ao vivo** (`camera.py`): identificação em tempo real pela webcam, com OCR em segundo plano (a imagem não
  congela), inventário das cartas identificadas na sessão (CSV) e aviso de câmera escura, congelada ou desfocada.
- **Rastreamento** no vídeo: ID estável por carta, cantos suavizados, orientação mantida durante a rotação e trajetória.
- 4 modos de visualização: resultado, bordas, mapa de calor e comparação lado a lado.
- Painel com a carta selecionada (clique na imagem), a ROI do nome, a entrada do OCR e os candidatos.
- Métricas de desempenho na tela (tempo por etapa, quadros/s) e salvamento do resultado (PNG + JSON).
- Mensagens claras para arquivo inválido, câmera ausente, OCR ausente e nenhuma carta detectada.

## Instalação

Requisitos: **Python ≥ 3.10** com Tkinter (incluso no instalador oficial do Windows/macOS) e o
**Tesseract OCR 5** com os idiomas `eng` e `por`. Sem o Tesseract a aplicação abre e detecta as cartas, mas não
lê os nomes.

```powershell
# 1) Ambiente Python (na pasta do projeto)
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2) Tesseract OCR — escolha UMA opção
winget install UB-Mannheim.TesseractOCR   # Windows (marque "Portuguese" em Additional language data)
scoop install tesseract                   # Windows, sem administrador (depois copie por.traineddata, ver abaixo)
sudo apt install tesseract-ocr tesseract-ocr-por   # Ubuntu/Debian
brew install tesseract tesseract-lang              # macOS

tesseract --list-langs                    # deve listar eng e por
```

Se o idioma `por` faltar, baixe `por.traineddata` de
[tessdata_best](https://github.com/tesseract-ocr/tessdata_best) para a pasta `tessdata` do Tesseract. Se o
executável não estiver no PATH, defina `TESSERACT_CMD` com o caminho completo (ex.:
`$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"`).

Não há pesos de rede neural para baixar: a detecção é feita com OpenCV clássico e o OCR usa os modelos
`.traineddata` do próprio Tesseract.

### Ambiente testado
| Componente | Versão |
|---|---|
| Windows 11 Pro | 10.0.26300 |
| Python | 3.15.0 (Tk 9.0) |
| opencv-python | 5.1.0 |
| numpy | 2.5.5 |
| pillow | 13.0.0 |
| pytest | 9.2.0 |
| Tesseract | 5.5.3 (`eng`, `por` do tessdata_best 4.1.0) |

## Execução

```powershell
python app.py                                             # abre a interface (carrega a 1ª amostra)
python app.py --imagem data_samples/imagens/91xdX91Fg6L.jpg
python app.py --video data_samples/video/mesa_demo.mp4
python app.py --camera 0

python camera.py                                          # MODO AO VIVO: identificação em tempo real pela webcam
python camera.py --camera 1                               # outra câmera (python camera.py --listar mostra quais existem)
python camera.py --video data_samples/video/camera_simulada_perto.mp4 # webcam simulada (cartas reais, mesa de carpete)

python -m pytest                                          # 63 testes automatizados
python tools/avaliar.py                                   # recalcula as métricas -> results/
python tools/gerar_amostras.py                            # recria as amostras sintéticas (determinístico)
python tools/gerar_figuras.py                             # recria as figuras de docs/capturas
```

## Modo ao vivo (câmera em tempo real)

![Modo ao vivo](docs/capturas/camera_ao_vivo.jpg)

<img src="docs/capturas/camera_real.jpg" width="260" alt="Câmera real: carta física identificada"> *Câmera real (celular como webcam): carta física em sleeve sobre mesa com textura, identificada como ALTA.*

`python camera.py` abre a webcam numa janela própria (OpenCV), mais leve que a interface completa. Coloque as
cartas sobre um fundo liso e contrastante, com um espaço entre elas e boa luz, sem reflexo sobre o nome.

- Cada carta ganha um contorno e um ID assim que aparece; enquanto o nome é lido o rótulo mostra **"lendo o nome…"**
  e, em ~0,5 s, o nome com o nível de confiança. A detecção roda em todos os quadros; o OCR roda numa thread separada,
  uma carta por vez, só para cartas ainda não identificadas e inteiras no quadro.
- O painel à direita mostra a carta selecionada (clique nela) com os candidatos e o **inventário da sessão**: cada
  carta física identificada (ALTA/MÉDIA) entra uma vez e é gravada em `results/inventario_<data-hora>.csv`.
- A janela **Parametros** tem controles deslizantes (Canny, blur, área mínima, similaridade, transparência e
  suavização) que valem no quadro seguinte.
- Avisos automáticos: imagem escura (câmera tampada/índice errado), congelada (câmera virtual) ou desfocada; no
  rótulo da carta, **"aproxime a carta"** quando ela está pequena demais para ler o nome.
- Robustez (corrigida a partir de uma gravação da câmera da equipe): manchas da textura da mesa não viram mais
  "carta" (filtro de **solidez** do contorno); uma carta só aparece depois de vista em **3 quadros**; se ela some por
  instantes (mão na frente) e volta no mesmo lugar, **mantém o número e o nome** (reidentificação); o OCR lê em
  **etapas curtas** (~1–2 s cada, 2 leituras ao mesmo tempo) e **duas leituras concordando** confirmam o nome.
- **Câmera real (celular como webcam):** testado com um celular como câmera 0 (DroidCam/Iriun e similares), que
  envia a imagem em pé com **faixas pretas** nas laterais — elas são cortadas automaticamente. Funciona sobre mesa
  com textura e com a carta em **sleeve**: a carta é procurada também numa versão reduzida da imagem (a textura fina
  some, a borda da carta fica), a orientação é estimada antes do OCR (a caixa de texto clara fica embaixo) e regiões
  sem conteúdo (sombra) são descartadas. Resultado nas gravações da câmera real: **1 ID por carta, 0 detecções
  falsas, 0 nomes errados, ~80–85 % dos quadros com o nome certo, 1º nome em ~2–3 s**.
- **Dica de uso:** a câmera abre em 1920×1080 quando suporta. Para ler o nome, a carta precisa ter **≈ 220 px ou mais
  de largura** na imagem — numa webcam a ~40–50 cm da mesa, isso é a carta ocupando ~1/6 da largura da imagem.

| Tecla | Ação |
|---|---|
| Q / Esc | sair |
| Espaço | pausar / continuar |
| S | salvar o quadro atual em `results/` |
| O | liga/desliga o OCR (só detecção) |
| M | muda a visualização (resultado, bordas, mapa de calor, comparação) |
| R | reinicia o rastreamento |
| C | próxima câmera |
| L | limpa o inventário |
| clique | seleciona uma carta |

Desempenho medido: ~19 ms por quadro com o painel (capacidade de ≈ 50 quadros/s); 32 quadros/s com a webcam
1280×720 desta máquina (limitada pela câmera). A interface completa (`app.py`) também abre a câmera, com o mesmo OCR
em segundo plano.

## Interface, controles e parâmetros

**Aba Entrada:** lista de amostras, *Abrir imagem…*, *Abrir vídeo…*, câmera (índice + *Procurar*), *Parar*,
*Analisar novamente* e *Salvar resultado* (grava `results/resultado_<data>.png` e `.json`).

**Aba Parâmetros** (alterações reprocessam a imagem automaticamente; no vídeo valem a partir do próximo quadro):

| Parâmetro | Padrão | Efeito |
|---|---|---|
| Maior lado da imagem de trabalho | 960 px | resolução do pré-processamento (velocidade × detalhe) |
| CLAHE — limite de contraste | 2.0 | força da equalização local (sombras, luz desigual) |
| Filtro gaussiano — kernel | 5 | suaviza ruído e textura da mesa antes do Canny |
| Canny — limiar inferior / superior | 40 / 140 | sensibilidade das bordas |
| Morfologia — kernel | 5 | fecha falhas no contorno da carta |
| Área mínima da carta | 3 % | ignora objetos pequenos |
| Tolerância da proporção 63:88 | 0.20 | quão "fora de proporção" um retângulo pode ser |
| Ler o nome com OCR | ligado | desligar deixa só a detecção (mais rápido) |
| Similaridade mínima com o catálogo | 0.82 | abaixo disso o resultado fica BAIXA (não identificado) |

**Aba Visualização:** modo (Resultado, Bordas, Mapa de calor, Comparação), transparência do preenchimento,
suavização dos cantos no vídeo e trajetória.

**Cores:** verde = ALTA (nome exato), amarelo = MÉDIA (provável, confira), laranja = BAIXA (não identificada),
azul = carta detectada sem leitura, magenta = carta selecionada. Clique numa carta para ver os detalhes; a barra
inferior mostra a coordenada do mouse na interface e na imagem original.

## Pipeline

Detalhes e justificativas em [docs/PIPELINE.md](docs/PIPELINE.md).

| # | Etapa | Implementação |
|---|---|---|
| 1 | Aquisição | `src/acquisition/sources.py` — imagem, vídeo, webcam (DirectShow/MSMF) |
| 2 | Validação e preparação | extensão, tamanho, decodificação, resolução mínima, conversão cinza/BGRA → BGR |
| 3 | Pré-processamento | redimensionamento com proporção → cinza → CLAHE → gaussiano → Canny → dilatação + fechamento |
| 4 | Método de visão | contornos de 3 máscaras → quadriláteros com proporção de carta → seleção pela hierarquia (grupos e duplicatas) → homografia → título (faixa fixa ou localizado pelo OCR) → OCR → catálogo |
| 5 | Interpretação | nível de confiança a partir do OCR e da similaridade; rastreamento por IoU no vídeo |
| 6 | Elementos gráficos | camadas: preenchimento translúcido, contornos, cantos, ROI projetada, trajetória, rótulos, legenda |
| 7 | Interface | Tkinter (`app.py`), processamento em thread separada |
| 8 | Métricas | `src/metrics/` + `tools/avaliar.py` |
| 9 | VLM | **não utilizado** (opcional no enunciado) — ver justificativa em [docs/PIPELINE.md](docs/PIPELINE.md#9-vlm) |

![Etapas numa foto real](docs/capturas/etapas_pipeline_real.jpg)

## Relação com Computação Gráfica

Implementados (8 dos 10 itens; o mínimo exigido é 4):

| Item | Onde |
|---|---|
| Mapeamento de coordenadas modelo ↔ imagem ↔ interface | `visualization/mapping.py` (`ViewMapper`, `card_to_image`); espaço de trabalho → original em `PreprocessResult.to_original` |
| Redimensionamento mantendo a proporção | `resize_keep_aspect` e letterbox do canvas |
| Transformação de perspectiva, rotação e escala | `warp_card` (homografia), rotação 180° no OCR, ROI projetada de volta com a homografia inversa |
| Composição por camadas e transparência | `draw_analysis` (mistura alfa só dentro dos polígonos) |
| Cores, máscaras, mapa de calor e legenda | cores por nível, `heatmap_view` (densidade de bordas, COLORMAP_JET), legenda |
| Contornos, pontos, linhas, trajetórias | contornos, cantos (o canto superior-esquerdo em branco), trajetória com esmaecimento |
| Atualização em tempo real e suavização entre quadros | thread de vídeo/câmera; média móvel exponencial dos cantos (`tracker.py`) |
| Seleção/recorte de ROI e comparação de etapas | ROI do nome; modo "Comparação lado a lado" (original × processada × bordas × resultado) |

## Arquitetura e estrutura das pastas

Diagrama e fluxo de dados em [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

```
scanner-cartas-visao/
├── app.py                      # interface gráfica completa (ponto de entrada)
├── camera.py                   # modo ao vivo: identificação em tempo real pela webcam
├── src/
│   ├── config.py               # caminhos relativos e parâmetros (dataclass Params)
│   ├── pipeline.py             # orquestra as etapas para imagem e vídeo
│   ├── synthetic.py            # gerador das cenas de teste com verdade de referência
│   ├── acquisition/            # imagem, vídeo, câmera, validação e diagnóstico do sinal da câmera
│   ├── preprocessing/          # pré-processamento do quadro e da ROI do OCR
│   ├── models/                 # detector, OCR (+ OCR em segundo plano), catálogo, identificação, rastreamento
│   ├── visualization/          # mapeamento de coordenadas e desenho em camadas
│   └── metrics/                # IoU, CER, FPS
├── data_samples/
│   ├── imagens/                # FOTOS REAIS de cartas + verdade_reais.json (nomes esperados)
│   ├── sinteticas/             # 30 cenas geradas por código + verdade.json (posição exata de cada carta)
│   ├── video/                  # mesa_demo.mp4 + verdade.json
│   ├── invalidos/              # arquivos propositalmente inválidos
│   └── catalogo_cartas.csv.gz  # catálogo (nome EN, nome PT, tipo, custo)
├── tests/                      # pytest (63 testes, inclui fotos reais e câmera)
├── tools/                      # gerar_amostras.py, avaliar.py, gerar_figuras.py
├── results/                    # relatório de métricas, CSV, JSON e saídas anotadas
├── docs/                       # pipeline, arquitetura, métricas, diário, uso de IA, roteiro, capturas, apresentação
├── requirements.txt
├── pytest.ini
└── .gitignore
```

Todos os caminhos são relativos à raiz (`src/config.py`), então o projeto funciona em qualquer pasta.

## Métricas e resultados

Metodologia e análise completas em [docs/METRICAS.md](docs/METRICAS.md); números brutos em
[results/relatorio_metricas.md](results/relatorio_metricas.md), [results/metricas_reais.csv](results/metricas_reais.csv)
e [results/metricas_sinteticas.csv](results/metricas_sinteticas.csv).

**1. Fotos reais (conjunto principal)** — 7 imagens, 55 cartas; verdade de referência = nomes esperados.

| Conjunto | Cartas | Certas | Erradas | Precisão | Revocação | F1 |
|---|---|---|---|---|---|---|
| Resolução suficiente (4 imagens) | 22 | **20** | **0** | 1,000 | 0,909 | 0,952 |
| Todas, inclusive 3 imagens de ~450 px (cartas com ~95 px) | 55 | 21 | 0 | 1,000 | 0,382 | 0,553 |

As 2 cartas legíveis não identificadas: *Blightcaster* (contorno errado na grade, exibida como BAIXA) e *Investigador
de Segredos*, lida corretamente pelo OCR mas ausente dos dados da Scryfall (nenhum nome é inventado). Antes das
melhorias desta versão, **nenhuma** das 22 cartas reais era identificada.

**2. Cenas sintéticas** — 30 imagens (35 cartas) com a posição exata de cada carta, para medir a localização:

| Métrica | Resultado |
|---|---|
| Detecção — precisão / revocação / F1 (IoU ≥ 0,5) | 0,971 / 0,943 / 0,957 |
| IoU médio das detecções corretas | 0,968 |
| Identificação — acurácia top-1 | 97,0 % |
| Identificações erradas exibidas como ALTA/MÉDIA | **0** |
| Vídeo (120 quadros) — revocação por quadro / trocas de ID / nomes corretos | 0,986 / 0 / 3 de 3 |

**Desempenho:** detecção ≈ 25 ms por imagem; OCR ≈ 0,3–1 s por carta (várias cartas em paralelo): ≈ 4,6 s para a foto de
5 cartas e ≈ 12 s para a grade de 15; modo ao vivo ≈ 12 ms por quadro (o OCR roda em segundo plano).

**3. Câmera real** — celular usado como webcam (câmera 0, 1280×720 com faixas pretas laterais), carta real em
português (*General Kudro de Drannith*) com sleeve sobre mesa com textura; duas gravações de 15 s
(`data_samples/video/camera_real_*.mp4`) avaliadas em tempo real, e um teste de 25 s direto na câmera.

| Medida | Antes desta rodada | Agora |
|---|---|---|
| Quadros em que a carta foi detectada | ~0 (a moldura da imagem virava "carta" e escondia a verdadeira) | **278 e 280 de 301** |
| Quadros com o nome certo (dos quadros com a carta) | 0 | **84,5 % e 79,6 %** |
| Nomes errados / detecções extras (falsas) / IDs da carta | — | **0 / 0 / 1** |
| Tempo até o 1º nome (desde que a carta aparece) | nunca | **2,2 s e 2,9 s** |
| Ao vivo direto na câmera (25 s) | — | ALTA em 2,1 s; nome certo em 577 de 591 quadros |

**4. Câmera ao vivo simulada** — webcam simulada a partir de cartas **reais** (recortadas da foto da grade) sobre uma
mesa com textura de carpete e área iluminada, com ruído, desfoque, JPEG, tremor e variação de exposição; avaliada em
tempo real (20 quadros/s, OCR em segundo plano). Reproduz o cenário da gravação da equipe.

| Medida | Antes | Agora |
|---|---|---|
| Quadros com detecção falsa (carta "fantasma" na textura) | 130 de 200 | **0 de 200** (longe e perto) |
| Gravação real da equipe (painel limpo, 899 quadros): quadros com detecção falsa | 111 | **0** |
| Nomes errados exibidos | 0 (versões intermediárias desta rodada chegaram a 162 quadros — ver diário) | **0** |
| Carta a ~250 px (perto): quadros com o nome certo | — | Thirst for Meaning 70–89 %; Forgeborn Oreads 30–37 % |
| Carta a ~170 px (longe, como na gravação) | — | instável: Forgeborn Oreads 0–68 %, Thirst for Meaning 0 % (rótulo pede "aproxime a carta") |
| Tempo por quadro (detecção + rastreamento) | 66 ms | **~35–40 ms** (detecção em duas escalas + orientação) |

Faixas de 4 execuções em tempo real: o OCR da carta simulada oscila (ex.: "FOFgeDOrm Oreads" não casa, "Forçeborn
Oreads" casa). A ordem das leituras foi escolhida pelo resultado na **câmera real** (seção 3); na simulada ela
melhorou a Thirst de perto (47 % → ~80 %) e piorou a Forgeborn de perto (78 % → ~33 %) — ver docs/METRICAS.md.

## Exemplos de entrada e saída

| Foto real: 5 cartas sobrepostas, todas identificadas | Carta antiga (1997): título branco lido por segmentação de cor | Carta em PT fora do catálogo: lida, mas não vira outra carta (BAIXA) |
|---|---|---|
| ![](docs/capturas/saida_real_91e1eEo2AoL.jpg) | ![](docs/capturas/saida_real_Bee_Sting_card_from_Portal-354x472_large.jpg) | ![](docs/capturas/saida_real_dfc-1.jpg) |
| **Grade em baixa resolução: cartas detectadas, OCR recusado (cartas com ~95 px)** | **Sintética: reflexo no nome, lê "Armad:...." e acerta (MÉDIA)** | **Sintética: objeto quadrado ignorado (proporção errada)** |
| ![](docs/capturas/saida_real_images_1.jpg) | ![](docs/capturas/saida_limite_06_reflexo_no_nome.jpg) | ![](docs/capturas/saida_negativo_02_objeto_quadrado.jpg) |

## Limitações conhecidas
- **Resolução:** a carta precisa ter pelo menos ~120 px de largura na imagem (nome com ≥ ~6 px de altura). Abaixo
  disso ela é detectada, mas o OCR não é tentado — por isso as 3 fotos de ~450 px pontuam pouco.
- **Nomes fora do catálogo:** o catálogo vem da Scryfall; algumas cartas não têm o nome em português lá (ex.: o
  *Investigador de Segredos*). O nome é lido, mas fica BAIXA.
- **Cartas abertas em leque** com o título encoberto, ou com contorno confundido com a arte (Blightcaster na grade),
  não são identificadas.
- **Carta pequena** (< ~3 % da imagem) ou **perspectiva extrema** (topo 60 % mais estreito que a base) não são detectadas.
- **Desfoque forte** impede o OCR; reflexos sobre o nome degradam a leitura.
- O conjunto real ainda é pequeno (7 imagens); vale acrescentar fotos tiradas pela equipe com a câmera da
  apresentação (`data_samples/imagens/` + `verdade_reais.json`) e rodar `tools/avaliar.py`.
- **Câmera longe:** com a carta abaixo de ~220 px de largura, o nome tem ~10 px e a leitura fica instável — o sistema
  não inventa nome, mas pode não identificar (aviso "aproxime a carta").
- **Carta encostada em objeto claro ou na área iluminada da mesa:** o contorno dela se funde com o objeto e é
  rejeitado junto (Rakdos Charm deitada ao lado da tigela, na câmera simulada).
- O OCR é o gargalo: no modo ao vivo ele roda em segundo plano (2 leituras ao mesmo tempo, em etapas), então com
  muitas cartas novas o nome da última pode levar alguns segundos.
- A câmera real foi testada com **uma** carta física (em português, com sleeve). Vale repetir com várias cartas,
  cartas em inglês e outras mesas/iluminações; uma mudança brusca de luz durante o teste fez a detecção falhar por
  alguns quadros.
- Se o celular bloquear a tela, a câmera 0 passa a enviar a imagem do bloqueio (cadeado) — mantenha a tela ligada.

## Ética e privacidade
- Todo o processamento é **local**: nenhuma imagem é enviada para serviços externos; nenhum VLM ou API paga é usado.
- **Fotos reais** (`data_samples/imagens/`): imagens de cartas e de produto encontradas na internet, usadas só para
  avaliação acadêmica. As cartas e ilustrações são © Wizards of the Coast (e Square Enix nas cartas de Final Fantasy);
  uso não comercial conforme a Fan Content Policy. Não contêm pessoas. As origens estão listadas em *Fontes e créditos*.
- As cenas sintéticas e o vídeo de demonstração são **gerados por código** (`tools/gerar_amostras.py`), sem
  ilustrações protegidas — apenas os nomes das cartas.
- Ao usar a webcam, nenhuma imagem é gravada em disco a menos que o usuário clique em *Salvar resultado* (ou tecle
  S no modo ao vivo); o inventário da sessão grava só os nomes das cartas.
- O resultado é apresentado como **sugestão** com nível de confiança; a interface avisa para conferir a carta física.

## Fontes e créditos
- **Origem do código:** adaptado do módulo `pc-scanner` do projeto JARVIS-MTG (projeto pessoal de Gabriel Rocha Silva). Arquivos
  adaptados — e o que mudou — estão indicados no cabeçalho de cada módulo: `vision.py` → `card_detector.py` (agora
  várias cartas + separação por erosão) e `preprocessing/ocr_prep.py`; `ocr.py` → `models/ocr.py`; `tracker.py`
  → `models/tracker.py` (reduzido de ~1900 para ~120 linhas); `tests/synth.py` → `src/synthetic.py`.
- **Fotos reais de teste** (`data_samples/imagens/`): imagens públicas de cartas Magic: The Gathering obtidas na
  internet (fotos de produto e digitalizações de cartas) — `91e1eEo2AoL.jpg` e `91xdX91Fg6L.jpg` (fotos de anúncio de
  loja), `Bee_Sting_card_from_Portal-354x472_large.jpg` (digitalização da carta *Bee Sting*, Portal 1997),
  `dfc-1.jpg` (carta *Investigador de Segredos*, edição brasileira) e `images*.jpg` (miniaturas de grades e de cartas
  em leque). Cartas e artes © Wizards of the Coast. _Equipe: registrar aqui a URL de origem de cada imagem._
- **Catálogo de cartas:** dados da [Scryfall](https://scryfall.com/docs/api/bulk-data) (Oracle Cards e nomes em
  português), exportados do banco do JARVIS-MTG. Magic: The Gathering, os nomes das cartas e símbolos são
  propriedade da Wizards of the Coast; uso não comercial e educacional, conforme a
  [Fan Content Policy](https://company.wizards.com/en/legal/fancontentpolicy).
- **Bibliotecas:** [OpenCV](https://github.com/opencv/opencv) (Apache-2.0), [NumPy](https://numpy.org) (BSD-3),
  [Pillow](https://python-pillow.org) (MIT-CMU), [pytest](https://pytest.org) (MIT), Tkinter (PSF).
- **OCR:** [Tesseract](https://github.com/tesseract-ocr/tesseract) (Apache-2.0) e modelos
  [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) (Apache-2.0).
- **Referências:** tutoriais de processamento de imagens do OpenCV
  (<https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_table_of_contents_imgproc.html>); Zuiderveld, K.
  *Contrast Limited Adaptive Histogram Equalization* (Graphics Gems IV, 1994); Canny, J. *A Computational Approach
  to Edge Detection* (IEEE PAMI, 1986); Smith, R. *An Overview of the Tesseract OCR Engine* (ICDAR 2007).
- **Fontes tipográficas** das amostras: Georgia Bold (Windows) ou DejaVu Serif, usadas apenas para gerar as imagens.

## Apresentação
[docs/apresentacao/Apresentacao_Scanner_de_Cartas.pptx](docs/apresentacao/Apresentacao_Scanner_de_Cartas.pptx) (também em [PDF](docs/apresentacao/Apresentacao_Scanner_de_Cartas.pdf)): 20 slides com notas do apresentador, cobrindo os 16 itens pedidos no enunciado. Roteiro da demonstração em [docs/ROTEIRO_APRESENTACAO.md](docs/ROTEIRO_APRESENTACAO.md).

## Uso de inteligência artificial
Declarado em [docs/USO_DE_IA.md](docs/USO_DE_IA.md): ferramenta, finalidade, partes afetadas e como os resultados
foram revisados e validados.

## Equipe e contribuições
| Integrante | Responsabilidades | Principais arquivos |
|---|---|---|
| Gabriel Rocha Silva | projeto de origem (JARVIS-MTG), aquisição, validação, interface e modo ao vivo | `src/acquisition/`, `app.py`, `camera.py` |
| João Pedro Meira | pré-processamento, detecção, rastreamento e visualização | `src/preprocessing/`, `src/models/card_detector.py`, `src/models/tracker.py`, `src/visualization/` |
| João Victor Gomes Pereira | OCR, catálogo, identificação, métricas e documentação | `src/models/ocr.py`, `catalog.py`, `identifier.py`, `src/metrics/`, `tools/`, `docs/` |
