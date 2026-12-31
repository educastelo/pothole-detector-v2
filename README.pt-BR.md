# Detector de buracos v2

[English](README.md)

Detector de buracos em fotos e vídeos curtos de vias, avaliado com cuidado: a repetição de lugares
entre treino e teste foi reduzida e medida, os resultados principais têm intervalo de confiança, e
os casos em que o modelo novo falha estão ao lado daqueles em que ele ganha.

![Dez fotos de teste: anotações em verde, detecções em laranja](docs/images/demo.gif)

*Dez fotos sorteadas (semente 0) entre as fotos de teste com buracos. No teste inteiro, o modelo
encontra 41% dos buracos. Fotos: RDD2022, CC BY-SA 4.0, com caixas desenhadas.*

## O que a v1 dizia, por que não sustentava, o que mudou

**O que a v1 dizia.** A primeira versão se apresentava como um sistema completo de detecção em tempo
real, sem nenhum resultado de teste no README. O registro do treino marcava mAP50 de 0,868.

**Por que não sustentava.** Esse número vem de 16 arquivos de validação, que são variações de só
10 fotos com 25 buracos. Nos mesmos arquivos:

- o resultado cai de 0,870 para 0,787 quando muda a borda cinza colocada em volta da imagem;
- o intervalo de 95% vai de 0,63 a 1,00;
- as fotos são de perto: o buraco mediano ocupa 6,9% da imagem, contra 0,7% no teste novo. Nas fotos
  de via examinadas, a v1 muitas vezes marcou céu e árvores com alta confiança.

**O que mudou.** Dados públicos, um teste com 2.199 imagens e 612 buracos, uma divisão que mantém
juntas as fotos do mesmo lugar até onde dá para reconhecê-las, limiar de decisão escolhido só na
validação e um modelo pequeno o bastante para rodar em CPU.

## Resultados

Mesmas imagens, mesmo código antes e depois da rede, IoU 0,5. Entre colchetes, intervalos de 95%
por bootstrap (1.000 reamostragens de grupos de fotos ligadas, não de imagens isoladas).

| Conjunto de teste | Imagens / buracos | mAP50 da v1 | mAP50 da v2 | v2 − v1 (95%) |
|---|---|---|---|---|
| **Teste novo** (Índia, Japão, Tchéquia, EUA) | 2.199 / 612 | 0,012 [0,007; 0,024] | **0,421** [0,372; 0,490] | +0,362 a +0,471 |
| **País nunca visto** (China, moto) | 1.977 / 235 | 0,023 [0,001; 0,105] | 0,035 [0,003; 0,168] | −0,086 a +0,154 |
| **Os 16 arquivos da v1** | 16 / 25 | **0,787** [0,629; 1,000] | 0,313 [0,173; 0,600] | −0,687 a −0,256 |

- **Teste novo:** a v2 ganha com folga. A v1 foi treinada com fotos de perto, então isso mede mais a
  mudança de domínio do que a qualidade do treino dela.
- **País nunca visto:** a v2 falha, e não há evidência de que supere a v1. Os 235 buracos vêm de só 5
  grupos de fotos, por isso o intervalo é largo.
- **Arquivos da v1:** a v1 é melhor no tipo de foto de perto para o qual foi treinada.

### O teste foi corrigido após uma revisão

A primeira avaliação, anterior à publicação desta página, deu 0,404 em 3.763 imagens e supunha que
nenhum lugar aparecia no treino e no teste. **Isso estava errado.** Uma revisão encontrou lugares
repetidos que o método de comparação usado na divisão não tinha visto.

Um método mais forte comparou então cada foto de teste com as mais parecidas do treino e da
validação, e as suspeitas encontradas saíram: 1.564 imagens (42%), com 325 buracos. A regra foi
registrada em commit antes de qualquer nota ser calculada no teste menor. Ela é rígida de propósito,
então também retira fotos que só se parecem.

**Isso reduz a repetição, não a elimina.** Uma busca independente, por um caminho que a primeira não seguiu, ainda achou
pelo menos 41 fotos de teste (11 com buraco) de um lugar que também está no treino ou na validação
(`results/test_residual_matches.csv`). O resultado principal foi congelado antes disso e as mantém;
uma linha abaixo mostra a nota sem elas.

| Versão do teste | Imagens / buracos | Buracos da Índia / do Japão | mAP50 da v2 |
|---|---|---|---|
| Primeira avaliação | 3.763 / 937 | 59% / 36% | 0,404 [0,366; 0,466] |
| **Sem as suspeitas encontradas (resultado principal)** | 2.199 / 612 | 53% / 43% | 0,421 [0,372; 0,490] |
| Também sem as 41 achadas depois | 2.158 / 593 | 54% / 42% | 0,411 [0,357; 0,477] |
| Sem os grupos inteiros das suspeitas | 1.254 / 252 | 8% / 87% | 0,452 [0,360; 0,543] |

- **As linhas não são diretamente comparáveis.** Cada retirada também muda a mistura de países, e a v2 vai melhor no
  Japão do que na Índia. A última linha é quase só Japão.
- **Outras fotos do grupo de uma suspeita podem restar** no teste principal. Só a última linha as retira.
- **Os lugares repetidos inflaram a nota?** Não vimos inflação no total; na Índia, o resultado é
  inconclusivo.

O modelo não foi retreinado e nada foi escolhido com o teste, mas ele já foi avaliado mais de uma
vez.

### No limiar de uso

Cada modelo usa o limiar de melhor F1 na validação: 0,167 na v1 e 0,308 na v2.

| Teste novo | v1 | v2 |
|---|---|---|
| Precisão | 0,058 [0,040; 0,079] | 0,535 [0,471; 0,586] |
| Recall | 0,090 [0,059; 0,162] | 0,412 [0,361; 0,510] |
| Imagens sem buraco com alarme falso | 30,2% [26,9; 33,5] | 4,8% [3,6; 5,9] |
| mAP50-95 | 0,004 [0,003; 0,010] | 0,178 [0,154; 0,224] |

| v2 por país | Buracos | mAP50 |
|---|---|---|
| Japão | 263 | 0,508 [0,421; 0,595] |
| Índia | 326 | 0,367 [0,219; 0,409] |
| EUA | 9 | 0,348 [0,058; 0,790] |
| Tchéquia | 14 | 0,168 [0,090; 0,409] |

**Os buracos são concentrados.** Um único grupo de fotos ligadas, na Índia, tem 163 dos 612 (27%), e
dois somam 42%. Só 170 dos 1.214 grupos têm buraco. Os intervalos já levam isso em conta. EUA e
Tchéquia têm buracos de menos para qualquer conclusão.

### Onde falha

![Maiores buracos perdidos e falsos positivos mais confiantes](docs/images/errors.jpg)

Estes recortes são contagens simples, sem intervalo.

- **Seis em cada dez buracos passam despercebidos.** O recall é 0,30 acima de 96 px, 0,43 entre 32 e
  96 px e 0,50 abaixo de 32 px. Os maiores perdidos da figura são, em sua maioria, caixas
  desenhadas sobre trechos inteiros de via danificada.
- **Falsos positivos:** de 219, 141 estão longe de qualquer anotação, 71 encostam em um buraco anotado
  com uma caixa frouxa demais e 7 repetem um buraco já encontrado. A figura mostra também uma tampa de
  bueiro e uma rachadura.
- **Luz:** o recall é 0,45 em fotos escuras e 0,41 nas normais. Fotos claras têm só 8 buracos, todos
  perdidos.

A leitura da figura é de um assistente de IA, não de um engenheiro de vias. Tabelas:
`results/errors.json`.

### ONNX e velocidade

A exportação não muda nada relevante: no teste novo, o ONNX Runtime em CPU e o PyTorch em GPU dão o
mesmo mAP50 (0,421; diferença entre −0,0002 e +0,0002), a mesma precisão e o mesmo recall.

Tempo por imagem, da foto decodificada às caixas finais, p50 / p95 em milissegundos:

| | PyTorch | ONNX Runtime |
|---|---|---|
| v2, CPU (Ryzen 7 5800X, 4 threads) | 99,0 / 105,1 | **62,2 / 64,0** |
| v2, GPU (RTX 3060) | 8,2 / 8,4 | 8,7 / 9,1 |
| v1, CPU, para referência | 249,4 / 256,6 | 169,8 / 175,7 |

200 repetições após aquecimento, uma imagem por vez, em blocos curtos alternados; sem
intervalos. A máquina era
dividida com outros trabalhos (carga média perto de 4 em 16 CPUs lógicas), então uma máquina livre
pode ser mais rápida. O ONNX ajuda na CPU, não nesta GPU. Arquivos: `results/latency_*.json`.
A linha da GPU exige `onnxruntime-gpu` no lugar de `onnxruntime`.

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
| Vídeo | MP4, MOV, WebM, MKV ou AVI; 50 MB, 30 segundos, 1.800 quadros, 4K |
| Processamento do vídeo | 60 segundos. Vídeos 4K longos pedem um `stride` maior; o vídeo gerado é reduzido a 1.280 px |
| Envio | 60 segundos; interrompido assim que passa do limite de tamanho |
| Carga | 2 pedidos por vez e mais 2 em espera por até 30 segundos; acima disso, 503. A vaga só é ocupada quando o arquivo chega inteiro |
| Conexões lentas | encerradas após 5 segundos sem dados; até 64 envios e 200 MB em andamento |

O contêiner roda sem root nem privilégios extras, com disco somente leitura e 1,5 GB de memória.
`scripts/stress_api.py` envia a ele arquivos grandes demais e pedidos simultâneos; na última execução ele
continuou no ar, e a verificação de saúde sempre respondeu em menos de um segundo
(`results/stress_api.json`). Não há autenticação nem limite por cliente, então um só cliente ainda pode
encher a fila: coloque-o atrás de um proxy antes de expor. Envios sem `Content-Length` são aceitos e contados
enquanto chegam. O limite de 60 segundos dos vídeos é verificado entre quadros, e o OpenCV pode decodificar um quadro grande demais
antes que ele seja recusado; o limite de memória do contêiner é a última barreira.

## Como funciona

```mermaid
flowchart LR
  A[RDD2022<br>27.823 imagens] --> B[Agrupar fotos do<br>mesmo lugar]
  B --> C[Treino]
  B --> D[Validação]
  B --> L[Retirar fotos parecidas<br>com as do treino]
  L --> E[Teste]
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
quase cópias. Cada grupo vai inteiro para um lado. Pelo mesmo método, uma divisão aleatória deixaria 58%
das imagens de teste com foto do mesmo lugar no treino.

**Segunda conferência.** Esse método deixou escapar pares, então o resultado dele não serve de prova. O
mais forte usa quatro vezes mais pontos e um corte de 14 pontos coerentes, alcançado por 9 de 20.000
pares de países diferentes. Antes da retirada, ele achou 362 imagens de teste (10%) com 25 pontos ou
mais. Entre países, o máximo foi 14; em 20.000 pares sorteados no mesmo país, 37 alcançaram o corte e o
máximo foi 30, e parte deles pode ser o mesmo lugar. **O vazamento foi reduzido e medido, não eliminado:**
uma busca posterior ainda achou pelo menos 41 fotos de teste, listadas acima.

Um assistente de IA, não uma pessoa, olhou 24 dos pares encontrados: 14 mostram claramente o mesmo lugar,
8 são duvidosos e 2 parecem diferentes (`results/pair_review.csv`). A validação não foi limpa em
relação ao treino, então os limiares podem estar um pouco otimistas.

**Por que YOLO11s.** Tem 9,4 milhões de parâmetros, contra 20 milhões do YOLO11m da v1, e roda 2,7
vezes mais rápido em CPU com ONNX Runtime: 16 imagens por segundo em vez de 6. O YOLO11n seria ainda mais
rápido, mas não foi treinado, então não se sabe a precisão dele aqui.

**Treino.** 100 épocas a 640 px, lote 16, semente 0, a partir dos pesos COCO, com 4.510 imagens
(todas as que têm buracos e outras tantas sem). Roda em blocos retomáveis para dividir a GPU.

## Reproduzir

Os comandos estão em [Reproduce](README.md#reproduce), no README em inglês, incluindo
`python -m pothole.evaluate report`, que gera os números. A divisão publicada fica em
`results/split.csv`, as fotos retiradas do teste em `results/test_exclusions.csv` e as versões das
bibliotecas em `results/environment.txt`. Refazer o agrupamento dá uma divisão um pouco
diferente, porque um piso que escondia 29 pares entre o teste e o resto foi corrigido depois
(`results/floor_effect.json`). As linhas sobre a v1 não podem ser refeitas: os pesos dela
e seus 16 arquivos não são redistribuídos.

## Limitações

- Não use para decisões de segurança: ele perde a maioria dos buracos, e 46% das detecções estão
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
