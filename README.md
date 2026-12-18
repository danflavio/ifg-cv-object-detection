# IFG — Object Detection com YOLO (Cows2021)

<p align="center">
  <img src="data/00061.jpg" alt="Imagem 00061 do Cows2021: vacas vistas de cima, parcialmente cortadas" width="640">
</p>

<p align="center"><em>Imagem <code>00061.jpg</code> do Cows2021 (1280 × 720): vista de cima, com as vacas parcialmente cortadas.</em></p>

- **Aula:** Object Detection — Inteligência Artificial aplicada (Precision Livestock Farming)
- **Instituição:** Instituto Federal de Goiás (IFG)
- **Docente:** Prof. Dr. Eduardo Noronha
- **Material da aula:** [`data/aula-object-detection.pdf`](data/aula-object-detection.pdf)

> **Resumo do exercício:** baixar a imagem `00061.jpg` do dataset Cows2021, fazer a inferência com YOLO (Ultralytics) e calcular **IoU** e **mAP**.

## Sumário

- [Contexto da aula](#contexto-da-aula)
- [Objetivo do exercício](#objetivo-do-exercício)
- [Fluxo do exercício](#fluxo-do-exercício)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Dataset e ground truth](#dataset-e-ground-truth)
- [Setup do ambiente](#setup-do-ambiente)
- [Trilha do exercício (modo guiado)](#trilha-do-exercício-modo-guiado)
- [Formatos de anotação: COCO vs. YOLO](#formatos-de-anotação-coco-vs-yolo)
- [Métricas de avaliação](#métricas-de-avaliação)
- [Validação e fine-tuning (dever de casa)](#validação-e-fine-tuning-dever-de-casa)
- [Ferramentas e referências](#ferramentas-e-referências)
- [Licença e uso do dataset](#licença-e-uso-do-dataset)

## Contexto da aula

O material [`data/aula-object-detection.pdf`](data/aula-object-detection.pdf) percorre:

- revisão de Deep Learning e o pipeline de aprendizado;
- tarefas de Visão Computacional;
- Object Detection e Instance Segmentation;
- ferramentas de anotação (Label Studio, Segment Anything Model) e de visualização (FiftyOne);
- um desafio prático (*Challenge*) e, ao final, o exercício e o dever de casa.

A aplicação do exercício é **Precision Livestock Farming**: imagens de bovinos capturadas por câmeras (inclusive no teto, com vista de cima).

### Tarefas de Visão Computacional (slides)

| Tarefa | Objetivo | Saída |
|---|---|---|
| **Classificação** | Classificar a imagem inteira em uma das classes predefinidas. | Uma classe e um escore de confiança. |
| **Object Detection** | Identificar a localização e a classe dos objetos em uma imagem ou vídeo. | Caixas delimitadoras (*bounding boxes*) + classe + confiança. |
| **Instance Segmentation** | Identificar cada objeto individual e segmentá-lo do restante da imagem. | Máscaras ou contornos + classe + confiança por objeto. |
| **Pose Estimation** | Localizar pontos específicos (keypoints) em um objeto. | Pontos 2D `[x, y]` ou 3D `[x, y, visível]` + confiança. |
| **OBB** | Localizar objetos inclinados com caixas delimitadoras orientadas. | Caixas rotacionadas + classe + confiança. |
| **Tracking** | Acompanhar objetos ao longo do tempo em vídeos ou sequências. | Objetos associados entre quadros, com identificadores. |

> **Object Detection** é a tarefa do exercício: o modelo recebe a imagem e devolve um conjunto de caixas, cada uma com rótulo de classe e confiança.

### Revisão de Deep Learning (slides)

Pipeline de aprendizado adaptado do curso Stanford CS231n:

1. **Codificar o problema** como `y = f(x)` a partir de um dataset de pares `(x, y)`.
2. **Definir a função de perda** `L(y_pred, y_gt)`.
3. **Definir o grafo computacional** e atualizar os pesos `w` para reduzir a perda.

A aula contrasta **features extraídas manualmente** (histograma de cores, HOG, Bag of Words) com **ConvNets**, que aprendem as features diretamente dos pixels. No exemplo do slide, um classificador linear calcula `f(x, w, b) = Wx + b`.

### Ferramentas citadas na aula

| Ferramenta | Uso |
|---|---|
| [Label Studio](https://labelstud.io/) | Anotação de dados. |
| [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) | Modelo de segmentação. |
| [FiftyOne](https://voxel51.com/fiftyone/) | Visualização e exploração de datasets. |
| [Ultralytics](https://docs.ultralytics.com/) | Biblioteca YOLO usada no exercício. |
| [Google Colab](https://colab.research.google.com/) | Ambiente de execução do notebook. |

## Objetivo do exercício

Reproduzir, em uma imagem real, o fluxo de avaliação de um detector:

1. carregar a imagem e conhecer o *ground truth* (GT);
2. rodar um detector YOLO pré-treinado;
3. comparar predições e GT com IoU;
4. transformar essa comparação em TP, FP, FN, precisão, revocação, AP e mAP.

> **Modo guiado:** o notebook é um esqueleto com lacunas (`______` e `# TODO`). O ciclo é **prever → implementar → rodar → comparar**. Antes de executar cada célula, registre sua previsão.

## Fluxo do exercício

```mermaid
flowchart LR
    A["Setup<br/>Colab + Ultralytics"] --> B["1. Preparar<br/>PIL + GT"]
    B --> C["2. Inferência<br/>YOLO + conf"]
    C --> D["3. IoU<br/>interseção / união"]
    D --> E["4. Associação<br/>TP · FP · FN"]
    E --> F["5. AP e mAP<br/>curva precisão × revocação"]
    F --> G["6. Reflexão<br/>fine-tuning no Cows2021"]
```

## Estrutura do repositório

```text
.
├── data/
│   ├── 00061.jpg                  # imagem do exercício (1280 × 720)
│   └── aula-object-detection.pdf  # slides da aula
├── docs/
│   └── iou.png                    # figura conceitual de IoU
├── exercicio_object_detection.ipynb
├── README.md
└── .gitignore
```

- **`exercicio_object_detection.ipynb`** — trilha guiada em 6 etapas, com células de markdown (enunciado, perguntas e dicas) e de código (lacunas para completar).
- **`data/00061.jpg`** — imagem usada no exercício; também é baixada pela primeira célula do notebook via URL raw do GitHub.
- **`data/aula-object-detection.pdf`** — slides que originaram este README.
- **`docs/iou.png`** — figura conceitual (retângulos genéricos) para apoiar a Etapa 3.
- **`runs/` e `*.pt`** — gerados pelo Ultralytics durante inferência/treino e ignorados pelo Git.

## Dataset e ground truth

- **Fonte:** [Cows2021 — Dataset Ninja](https://datasetninja.com/cows2021)
- **Imagem do exercício:** `00061.jpg` — **1280 px de largura × 720 px de altura**.
- **Sistema de coordenadas:** origem `(0, 0)` no canto **superior esquerdo**; `x` cresce para a direita e `y` cresce para baixo.
- **Formato do GT:** `[x1, y1, x2, y2]` (cantos superior esquerdo e inferior direito).

| Caixa | `x1` | `y1` | `x2` | `y2` |
|---|---:|---:|---:|---:|
| GT 1 | 140 | 192 | 658 | 400 |
| GT 2 | 620 | 0 | 1144 | 202 |

**Características da cena:** câmera instalada no teto (vista de cima) e vacas parcialmente cortadas pelas bordas da imagem. Guarde essas características: elas serão discutidas na Etapa 6.

## Setup do ambiente

### Google Colab (recomendado)

O notebook foi montado para o Google Colab. A primeira célula instala o Ultralytics e baixa a imagem:

```python
!pip -q install ultralytics
!wget -q -nc -O 00061.jpg https://raw.githubusercontent.com/danflavio/ifg-cv-object-detection/main/data/00061.jpg
```

- `!pip -q install ultralytics` instala a biblioteca em modo silencioso.
- `!wget -q -nc -O 00061.jpg <url>` baixa a imagem com o nome `00061.jpg`; `-nc` evita baixar de novo se o arquivo já existir.
- A URL é a **URL raw** do arquivo `data/00061.jpg` na branch `main`. Se o repositório ainda não tiver sido enviado ao GitHub (ou a imagem não estiver publicada), faça upload manual de `data/00061.jpg` para a raiz do Colab antes de rodar as demais células.

Nos slides, o ambiente também usa o Google Drive para acessar arquivos:

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Execução local (opcional)

1. Instale as dependências: `pip install ultralytics jupyter`.
2. Abra o notebook: `jupyter lab` (ou `jupyter notebook`).
3. A primeira célula usa comandos de shell (`!pip` e `!wget`) pensados para o Colab/Linux; no Windows, `!wget` pode não funcionar. A imagem já está em `data/00061.jpg`: para rodar localmente, copie-a para a raiz da pasta do notebook ou ajuste o caminho nas células (o esqueleto usa `Image.open("00061.jpg")`).

## Trilha do exercício (modo guiado)

O [notebook](exercicio_object_detection.ipynb) segue as seis etapas abaixo. Em cada uma: **escreva sua previsão antes de rodar**, complete as lacunas e só depois execute.

### Etapa 1 — Preparar a imagem

- Carregar `00061.jpg` com PIL e conferir `img.size`.
- Desenhar as caixas GT com `ImageDraw.rectangle` (a lacuna está no argumento).
- **Perguntas (responder antes de rodar):**
  - `img.size` retorna `(largura, altura)` ou `(altura, largura)`?
  - **P1:** de cabeça, qual é a largura, a altura e a área da caixa GT 1?
  - **P2:** o YOLO pré-treinado no COCO (classe `cow`, id 19) vai detectar as vacas vistas de cima? Por quê?

### Etapa 2 — Inferência com YOLO

- Usar `YOLO('yolo26n.pt')` (ou `yolov8n.pt` se o primeiro não estiver disponível).
- Testar `conf` baixo (ex.: `0,1` a `0,25`).
- Extrair `result.boxes.xyxy`, `result.boxes.cls` e `result.boxes.conf`.
- Comparar com a previsão da **P2**.
- Explorar o efeito de mudar o `conf` (ex.: `0,1` → `0,25` → `0,5`) e o tamanho do modelo (`n` → `s` → `m`), anotando o que muda nas detecções.

**Atributos de `result.boxes` (Ultralytics):**

| Atributo | Formato | Significado |
|---|---|---|
| `xyxy` | `[x1, y1, x2, y2]` em pixels | Cantos superior esquerdo e inferior direito. |
| `xyxyn` | `[x1, y1, x2, y2]` normalizados (0–1) | Mesma caixa dividida pelas dimensões da imagem. |
| `xywh` | `[cx, cy, w, h]` em pixels | Centro, largura e altura. |
| `xywhn` | `[cx, cy, w, h]` normalizados (0–1) | Mesma caixa normalizada. |
| `cls` | Índice da classe | Com `result.names`, dá o nome da classe. |
| `conf` | 0–1 | Confiança da detecção. |

Exemplo de linha de comando dos slides (com outra imagem):

```python
!yolo predict model=yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
```

### Etapa 3 — IoU

- Implementar `iou(boxA, boxB)` para caixas `[x1, y1, x2, y2]`.
- Primeiro no papel, com dois retângulos simples; depois no código do notebook.
- Interseção: usar `max` para o canto superior esquerdo e `min` para o inferior direito; se a interseção for negativa, tratar como `0`.
- União = área de A + área de B − interseção.
- Testar casos-limite: caixas idênticas (`IoU = 1.0`), disjuntas (`IoU = 0.0`) e uma contida na outra.

![Figura conceitual de IoU: retângulos genéricos A e B, com a interseção destacada](docs/iou.png)

### Etapa 4 — Associação e métricas

- Ordenar as predições por confiança (maior primeiro).
- Cada GT pode ser casado **uma única vez**.
- Considerar TP quando o IoU com o GT for **≥ 0,5**.
- O que sobrar: FP (predição sem GT correspondente) e FN (GT não detectado).
- Calcular **precisão** e **revocação**.

### Etapa 5 — AP e mAP

- Montar a curva **precisão × revocação acumulada** seguindo a ordem de confiança.
- Calcular o **AP** e explicar a interpolação usada.
- Comparar **mAP50** com **mAP50-95** (média dos limiares de IoU de `0,50` a `0,95`, passo `0,05`).
- Discutir: com 1 imagem e 1 classe, por que `mAP = AP`?

### Etapa 6 — Reflexão e ponte para o dever de casa

- **Refletir:** por que o modelo pré-treinado no COCO vai mal nesse cenário?
- **Dever de casa:** fine-tuning no Cows2021 (formato YOLO, `data.yaml`, `model.train`, `model.val`).
- **Tarefa manual:** converter uma caixa GT de `xyxy` para YOLO normalizado. No notebook, a função `xyxy_para_yolo` tem lacunas para completar.
- **Pergunta extra:** qual é o resultado dessa conversão para a GT 1 (`[140, 192, 658, 400]`)?

## Formatos de anotação: COCO vs. YOLO

O material da aula compara dois formatos de dataset:

| | COCO | YOLO |
|---|---|---|
| Organização | Pasta `coco-labels/` com um JSON (ex.: `train.json`) + `images/` | `data.yaml` + `images/` + `labels/` com um `.txt` por imagem |
| Coordenadas | `bbox` em pixels, origem no canto superior esquerdo | Normalizadas entre 0 e 1 |
| Formato da caixa | `[x, y, largura, altura]` | `<classe> <cx> <cy> <w> <h>` |
| Uso típico | Troca entre ferramentas e benchmarks (ex.: COCO) | Treino com Ultralytics/YOLO |

**Estrutura YOLO (dos slides):**

```text
projeto/
├── data.yaml
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── labels/
    ├── image1.txt
    └── image2.txt
```

**Exemplo ilustrativo de `data.yaml` (adaptado do slide, para uma classe):**

```yaml
names:
  0: cow
nc: 1
path: .
train: images
```

**Formato de cada linha de um `.txt` YOLO:**

```text
<classe> <cx> <cy> <w> <h>
```

- `classe`: índice inteiro da classe (definido em `names` no `data.yaml`).
- `cx`, `cy`: centro da caixa normalizado pela largura e pela altura da imagem.
- `w`, `h`: largura e altura da caixa normalizadas.
- Todos os valores de coordenadas ficam entre `0` e `1`.

Exemplo genérico de linha YOLO (de outra imagem, usado nos slides):

```text
2 0.8617 0.7308 0.0359 0.0433
```

## Métricas de avaliação

### IoU — Intersection over Union

Mede o quanto duas caixas se sobrepõem:

$$
\text{IoU} = \frac{\text{área}(A \cap B)}{\text{área}(A \cup B)}
$$

- **Interseção:** região comum às duas caixas.
- **União:** área total coberta por pelo menos uma das caixas.
- **Interpretação:** `0` = sem sobreposição; `1` = caixas idênticas.

![Figura conceitual de IoU](docs/iou.png)

### TP, FP e FN

Com um limiar de IoU (no exercício, `IoU ≥ 0,5`):

- **TP (True Positive):** predição que corresponde a um GT.
- **FP (False Positive):** predição que não corresponde a nenhum GT (ou caixa errada).
- **FN (False Negative):** GT que não foi detectado.

### Precisão e revocação

$$
\text{Precisão} = \frac{TP}{TP + FP}
\qquad
\text{Revocação} = \frac{TP}{TP + FN}
$$

- **Precisão:** entre as detecções feitas, quantas são corretas?
- **Revocação:** entre os objetos reais, quantos foram encontrados?

### AP e mAP

- **AP (Average Precision):** área sob a curva precisão × revocação, seguindo a ordem de confiança das predições. Nos slides: $\text{AP} \approx \int_0^1 p(r)\,dr$.
- **mAP (mean Average Precision):** média do AP. No Ultralytics:
  - **mAP50:** mAP com limiar de IoU igual a `0,50`;
  - **mAP50-95:** média do mAP para os limiares de IoU de `0,50` a `0,95`, em passos de `0,05` — 10 limiares: `0,50`, `0,55`, `0,60`, `0,65`, `0,70`, `0,75`, `0,80`, `0,85`, `0,90`, `0,95`.
- **Para discutir no exercício:** com 1 imagem e 1 classe, por que `mAP = AP`?

## Validação e fine-tuning (dever de casa)

O slide de dever de casa pede:

- identificar vacas no dataset Cows2021 usando YOLO;
- testar e calcular IoU e mAP.

### Fluxo de construção de um modelo (slides)

1. **Coleta de dados** e **anotação**.
2. **Setup e hiperparâmetros**.
3. **Treinamento** e acompanhamento do progresso.
4. **Avaliação** (escore/validação).

### Treino e validação com Ultralytics

Esqueleto ilustrativo — complete os hiperparâmetros de acordo com o seu experimento:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # ou outro peso pré-treinado
model.train(data="caminho/para/data.yaml", epochs=______, imgsz=______)

metrics = model.val()
print(metrics.box.map)     # mAP50-95
print(metrics.box.map50)   # mAP50
print(metrics.box.map75)   # mAP75
print(metrics.box.maps)    # lista de mAP50-95 por categoria
```

Para validar um modelo já treinado salvo em disco, os slides mostram:

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")  # modelo customizado
metrics = model.val()            # reaproveita dataset e configurações do treino
```

## Ferramentas e referências

**Da aula:**

- [Material da aula (PDF)](data/aula-object-detection.pdf)
- [Label Studio](https://labelstud.io/)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
- [FiftyOne](https://voxel51.com/fiftyone/)

**Documentação e datasets:**

- [Cows2021 — Dataset Ninja](https://datasetninja.com/cows2021)
- [Ultralytics Docs](https://docs.ultralytics.com/)
- [Ultralytics — Datasets (formato YOLO)](https://docs.ultralytics.com/datasets/)
- [COCO Dataset](https://cocodataset.org/)
- [Stanford CS231n](https://cs231n.stanford.edu/) — referência do pipeline de aprendizado citada nos slides
- [Google Colab](https://colab.research.google.com/)

## Licença e uso do dataset

- Este repositório não possui um arquivo `LICENSE`; defina uma licença antes de publicá-lo abertamente.
- **Cows2021:** confira a licença do dataset em [datasetninja.com/cows2021](https://datasetninja.com/cows2021) antes de redistribuir a imagem `00061.jpg`, especialmente se o repositório for público.
- **Slides da aula:** `data/aula-object-detection.pdf` é material didático do professor; confirme se pode ser redistribuído publicamente antes do push.
