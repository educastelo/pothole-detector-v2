# Detector de buracos v2

[English](README.md)

Detector de buracos em fotos e vídeos curtos de vias, com uma avaliação feita para ser difícil de
enganar: nenhum lugar aparece no treino e no teste ao mesmo tempo, todo número tem intervalo de
confiança, e os resultados em que o modelo novo falha estão ao lado daqueles em que ele ganha.

![Dez fotos de teste: anotações em verde, detecções em laranja](docs/images/demo.gif)

*Dez fotos sorteadas (semente 0) entre as fotos de teste com buracos. Elas parecem melhores que o
caso médio: no teste inteiro, o modelo encontra 39% dos buracos. Fotos: RDD2022, CC BY-SA 4.0, com
caixas desenhadas.*

## O que a v1 dizia, por que não sustentava, o que mudou

**O que a v1 dizia.** A primeira versão se apresentava como um sistema completo de detecção em tempo
real, sem nenhum resultado de teste no README. O registro do treino marcava mAP50 de 0,868.

**Por que não sustentava.** Esse número vem de 16 arquivos de validação, que são variações de só
10 fotos com 25 buracos. Nos mesmos arquivos:

- o resultado cai de 0,870 para 0,787 quando muda a borda cinza colocada em volta da imagem;
- o intervalo de 95% vai de 0,63 a 1,00;
- as fotos são de perto: o buraco mediano ocupa 6,9% da imagem, contra 0,6% no teste novo. Nas fotos
  de via examinadas, a v1 muitas vezes marcou céu e árvores com alta confiança.

**O que mudou.** Dados públicos, um teste com 3.763 imagens e 937 buracos, divisão por lugar, limiar
de decisão escolhido só na validação e um modelo pequeno o bastante para rodar em CPU.

## Resultados

Mesmas imagens, mesmo código antes e depois da rede, IoU 0,5. Entre colchetes, intervalos de 95%
por bootstrap (1.000 reamostragens de lugares inteiros, não de imagens isoladas).

| Conjunto de teste | Imagens / buracos | mAP50 da v1 | mAP50 da v2 | v2 − v1 (95%) |
|---|---|---|---|---|
| **Teste novo** (Índia, Japão, Tchéquia, EUA) | 3.763 / 937 | 0,007 [0,004; 0,016] | **0,404** [0,366; 0,466] | +0,358 a +0,453 |
| **País nunca visto** (China, moto) | 1.977 / 235 | 0,023 [0,001; 0,105] | 0,035 [0,003; 0,168] | −0,086 a +0,154 |
| **Os 16 arquivos da v1** | 16 / 25 | **0,787** [0,629; 1,000] | 0,313 [0,173; 0,600] | −0,687 a −0,256 |

- **Teste novo:** a v2 ganha com folga. A v1 foi treinada com fotos de perto, então isso mede mais a
  mudança de domínio do que a qualidade do treino dela.
- **País nunca visto:** a v2 falha, e não há evidência de que supere a v1. Os 235 buracos vêm de só 5
  lugares distintos, por isso o intervalo é largo.
- **Arquivos da v1:** a v1 é melhor no tipo de foto de perto para o qual foi treinada.

No limiar de uso (0,308, melhor F1 na validação), no teste novo:

| | v1 | v2 |
|---|---|---|
| Precisão | 0,046 [0,033; 0,060] | 0,523 [0,453; 0,572] |
| Recall | 0,074 [0,047; 0,137] | 0,394 [0,354; 0,480] |
| Imagens sem buraco com alarme falso | 28,8% [26,5; 31,3] | 4,9% [3,8; 5,9] |
| mAP50-95 | 0,003 [0,002; 0,006] | 0,171 [0,153; 0,212] |

Por país, a v2 chega a mAP50 de 0,505 no Japão (335 buracos), 0,375 na Índia (557), 0,383 nos EUA
(20) e 0,071 na Tchéquia (25). Os dois últimos têm buracos de menos para conclusões firmes.

### Onde falha

![Maiores buracos perdidos e falsos positivos mais confiantes](docs/images/errors.jpg)

- **Seis em cada dez buracos passam despercebidos.** O recall é 0,31 acima de 96 px, 0,40 entre 32 e
  96 px e 0,48 abaixo de 32 px. Os maiores perdidos da figura são, em sua maioria, caixas
  desenhadas sobre trechos inteiros de via danificada.
- **Um terço dos 337 falsos positivos encosta em um buraco anotado** (110), com uma caixa que não
  coincide o bastante para contar. Outros, na figura, são uma tampa de bueiro e uma rachadura.
- **Luz:** o recall é parecido em fotos escuras (0,40) e normais (0,40). Fotos claras têm só 15
  buracos.

A leitura da figura é de um assistente de IA, não de um engenheiro de vias. Tabelas:
`results/errors.json`.

### ONNX e velocidade

A exportação não muda nada relevante: no teste novo, o ONNX Runtime em CPU e o PyTorch em GPU dão o
mesmo mAP50 (0,404; diferença entre −0,0002 e +0,0002), a mesma precisão e o mesmo recall.

Tempo por imagem, da foto decodificada às caixas finais, p50 / p95 em milissegundos:

| | PyTorch | ONNX Runtime |
|---|---|---|
| v2, CPU (Ryzen 7 5800X, 4 threads) | 99,0 / 105,1 | **62,2 / 64,0** |
| v2, GPU (RTX 3060) | 8,2 / 8,4 | 8,7 / 9,1 |
| v1, CPU, para referência | 249,4 / 256,6 | 169,8 / 175,7 |

200 repetições após aquecimento, uma imagem por vez, em blocos curtos alternados. A máquina era
dividida com outros trabalhos (carga média perto de 4 em 16 CPUs lógicas), então uma máquina livre
pode ser mais rápida. O ONNX ajuda na CPU, não nesta GPU. Arquivos: `results/latency_*.json`.

## Como rodar

Baixe `pothole-v2.onnx` da página de Releases do repositório para a pasta `release/` e rode:

```bash
docker compose up --build
```

Abra <http://127.0.0.1:8000> para a página de demonstração ou chame a API:

```bash
curl -F file=@via.jpg http://127.0.0.1:8000/v1/image
curl -F file=@via.mp4 "http://127.0.0.1:8000/v1/video?render=true" -o anotado.webm
```

| | Limite |
|---|---|
| Imagem | JPEG ou PNG, 10 MB, 25 megapixels |
| Vídeo | 50 MB, 30 segundos |
| Trabalho | 2 pedidos por vez; os demais esperam até 30 s e então recebem 503 |

O contêiner roda sem root, com disco somente leitura e 1,5 GB de memória. Não há autenticação:
coloque-o atrás de um proxy antes de expor.

## Como funciona

```mermaid
flowchart LR
  A[RDD2022<br>27.823 imagens] --> B[Agrupar fotos do<br>mesmo lugar]
  B --> C[Treino]
  B --> D[Validação]
  B --> E[Teste]
  A --> F[China: fora do treino]
  C --> G[YOLO11s]
  G --> D
  D -->|limiar| H[Avaliação<br>v1 x v2]
  E --> H
  F --> H
  G --> I[ONNX]
  I --> J[FastAPI + página]
  I --> K[Pasta do Space Gradio]
```

**Divisão por lugar.** O RDD2022 tem muitas fotos do mesmo ponto, e a numeração dos arquivos é
embaralhada, então dividir pelo nome não resolve. As fotos são agrupadas pelo conteúdo: vetores de
imagem sugerem candidatas, pontos em comum com geometria coerente confirmam, e um hash perceptual pega
quase cópias. Cada grupo vai inteiro para um lado.

| | Imagens de teste com foto do mesmo lugar no treino |
|---|---|
| Divisão aleatória | 57% |
| Esta divisão | 0% |

O 0% vale para os pares que o método reconhece; fotos muito diferentes de um mesmo lugar podem ter
escapado. Em 21.600 pares de países diferentes, ele não fez nenhuma associação falsa. Um assistente de
IA, não uma pessoa, olhou 24 pares próximos do limite e julgou que todos eram do mesmo lugar.

**Por que YOLO11s.** Tem 9,4 milhões de parâmetros, contra 20 milhões do YOLO11m da v1, e roda 2,7
vezes mais rápido em CPU com ONNX Runtime: 16 imagens por segundo em vez de 6. O YOLO11n seria ainda mais
rápido, mas não foi treinado, então não se sabe a precisão dele aqui.

**Treino.** 100 épocas a 640 px, lote 16, semente 0, a partir dos pesos COCO, com 4.510 imagens
(todas as que têm buracos e outras tantas sem). Roda em blocos retomáveis para dividir a GPU.

## Reproduzir

Os comandos estão em [Reproduce](README.md#reproduce), no README em inglês. A divisão publicada
fica em `results/split.csv`, e as versões das bibliotecas, em `results/environment.txt`. A comparação
com a v1 exige também os pesos dela e seus 16 arquivos, que não são redistribuídos.

## Limitações

- Não use para decisões de segurança: ele perde a maioria dos buracos, e 48% das detecções estão
  erradas.
- Aprendeu com fotos de vias de quatro países. Espere resultados ruins em outros lugares, em fotos de
  perto e em estradas de terra.
- Um único treino: os intervalos cobrem a escolha das imagens de teste, não a semente do treino.
- A anotação do RDD2022 é irregular, o que limita qualquer nota medida nele.
- Ele desenha caixas. Não mede profundidade, tamanho nem gravidade.

## Licenças

- **Código e pesos: AGPL-3.0**, porque se apoiam no Ultralytics YOLO11, que é AGPL-3.0. Quem
  oferecer uma versão modificada pela rede precisa oferecer o código-fonte aos usuários.
- **RDD2022:** as fontes divergem (CC BY 4.0 ou CC BY-SA 4.0). O projeto segue a mais restritiva nas
  figuras e na lista de imagens.
- **Não incluídos:** os dados da v1, marcados como "Private", seus pesos e seu vídeo de exemplo, de
  origem desconhecida.

Detalhes em [docs/SOURCES.md](docs/SOURCES.md) e no [model card](docs/MODEL_CARD.md), em inglês.
Código e documentação foram escritos com a ajuda de um assistente de IA.
