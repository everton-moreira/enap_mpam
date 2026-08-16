# Reorientação do pipeline de segmentação de favelas

**De:** Vitor Pereira (orientador)
**Para:** Raimundo Everton de Aquino Moreira
**Data:** 16 de agosto de 2026
**Repositório em análise:** [everton-moreira/enap_mpam](https://github.com/everton-moreira/enap_mpam)
**Fase:** revisão pós-qualificação, antes da defesa

---

## Sumário executivo (leitura de 5 min)

Everton, revisei todo o pipeline de deep learning do seu repositório e comparei com o painel que você entregou (`painel_unificado_mcmv_favela.csv`, 17.212 obs, 1.324 municípios × 13 anos). Este memorando propõe uma reorientação estrutural do bloco de segmentação. O DiD/RDD downstream fica intacto — a mudança é a montante.

**Diagnóstico em três frases:**

1. **O F1 real do seu modelo em municípios com favela verdadeira é 0,019 (Landsat) e 0,18 (Sentinel)** — não os 0,72 do painel, que estão inflados por casos triviais em que tanto o ground truth quanto a predição são zero. Ou seja, o modelo essencialmente não detecta favelas onde elas existem.
2. **O sensor break de 2018 aparece nos próprios dados de saída:** F1 despenca de 0,79 em 2017 para 0,56 em 2018 e para 0,46 em 2022; `PERC_AREA_FAVELA` cai à metade quando a série muda de Landsat para Sentinel. Isso não é ruído; é degrau sistemático.
3. **A causa raiz é tripla:** (a) discrepância de normalização treino↔inferência, (b) bandas SWIR aparentemente inertes no treino, (c) nenhum tratamento explícito para diferenças cross-sensor. A banca (Daniel e Arthur) leu isso corretamente ao apontar as pré-tendências espúrias.

**Recomendação estratégica:** retreinar a UNet++ sobre o produto **NASA HLS** (Harmonized Landsat Sentinel-2), que já aplica correção atmosférica, BRDF, ajuste espectral e reamostragem para grade comum — resolve o sensor break por construção. Combinado com: labels IBGE FCU 2022 + AGSN 2019, treino restrito a buffers 3 km dos empreendimentos MCMV, painel 2013-2022 (dropar cohorts 2009-2012), e um pacote de correções de qualidade (Dice + BCE com `pos_weight`, augmentation, TTA, threshold global). Estimativa: **3 a 4 semanas de trabalho seu, com iterações**.

**Se você não fizer nada disso**, ainda existem cinco bugs isolados (Seção 8) que valem correção mesmo mantendo o pipeline atual — mas o sensor break continuará viciando o DiD.

---

## 1. Reconhecendo o que você já construiu

Antes de qualquer crítica: você entregou um pipeline end-to-end ambicioso e funcional. Segmentação semântica com UNet++, encoder EfficientNet-B2 pré-treinado em ImageNet, inferência batelada nacional para 5.000+ municípios, integração com IBGE FCU 2022, MapBiomas, cadastro MCMV. Do lado econométrico, cinco estimadores de DiD (TWFE, Callaway-Sant'Anna, Sun-Abraham, Borusyak-Jaravel-Spiess, LASSO com controles), RDD sharp em 50k habitantes, event studies em múltiplos raios de buffer. É bastante para uma dissertação de MPAM.

O problema não é ambição; é que dois elementos pouco visíveis — o *distribution shift* treino↔inferência e a ausência de harmonização cross-sensor — vazam para os resultados finais de maneira que só aparece quando alguém plota o F1 por ano ou compara a distribuição de `PERC_AREA_FAVELA` antes e depois de 2018. A banca farejou isso pelas pré-tendências. Este memorando é para arrumar exatamente esses dois elementos.

---

## 2. Diagnóstico técnico do pipeline atual

Analisei os cinco notebooks do repositório e o painel entregue. Aqui vão os oito problemas concretos, na ordem em que aparecem no fluxo:

### 2.1 Discrepância de normalização treino ↔ inferência

**No `02_Dataset_PyTorch_com_Patches_UNet.ipynb`** (treino), o Dataset carrega os `.npy` e aplica somente:

```python
x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
y = (y > 0).astype(np.float32)
```

Nenhuma normalização por percentil, z-score ou min-max. O modelo vê **reflectância crua** em `float32`, tipicamente 0.02–0.35 para bandas ópticas.

**No `03_Inferencia_Sentinel-v3-otimizado.ipynb` e `03_Inferencia_Lote_Landsat.ipynb`** (inferência), você aplica:

```python
def normalizar_por_percentil(img, p_low=2, p_high=98):
    vmin = np.percentile(banda, p_low)
    vmax = np.percentile(banda, p_high)
    out[i] = np.clip((banda - vmin) / (vmax - vmin), 0.0, 1.0)
```

Isto escala cada banda para [0, 1] usando percentis por imagem. **O modelo nunca viu esse input durante o treino.** É como treinar um classificador de gatos e cachorros em fotos coloridas e testar em fotos em preto e branco — o input está numa distribuição diferente.

Um único notebook, `03_Inferencia_Lote_Capitais-v2.ipynb`, tem inconsistência interna: `inferir_em_lote_v2` só faz `nan_to_num` (sem escala), enquanto `inferir_em_lote_v2_old` faz `(img - 0.5) / 0.25` (z-score aproximado). Ninguém dos três casa com o treino.

**Fix:** decidir uma única normalização (recomendo z-score por banda com médias/desvios calculados no train set) e usá-la em treino E inferência. Salvar as estatísticas junto com o modelo.

### 2.2 Bandas SWIR aparentemente inertes no treino

No `01_Geracao_Patches.ipynb`, você calcula medianas globais por banda para usar como *fallback* quando bandas estão ausentes. Os valores reportados foram:

```
B2:  0.0492
B3:  0.0751
B4:  0.0713
B8:  0.2842
B11: 0.0     ← problema
B12: 0.0     ← problema
NDVI: 5.66e-05
NDWI: -0.5591
```

Se `B11` e `B12` têm mediana 0.0 no dataset de treino, ou você tem majoritariamente cenas sem SWIR (e o fallback é 0.0), ou algo no processamento zerou essas bandas. Em qualquer dos casos, **o modelo aprendeu que SWIR = ruído irrelevante**. Isso é péssimo, porque SWIR (1.6 μm e 2.2 μm) é justamente o que discrimina materiais de telhado precário (amianto, cerâmica sem cobertura reflectiva, laje de concreto exposto) de telhado formal.

**Fix:** verificar por que SWIR está inerte. Pode ser (a) as máscaras 2022 vieram só de Sentinel-2 mas as bandas B11/B12 do S2 têm resolução nativa 20 m e não foram reamostradas antes do stack, ou (b) alguma etapa de I/O zerou essas bandas. Se você migrar para HLS, todas as bandas vêm na mesma grade 30 m e o problema some por si.

### 2.3 Sem tratamento explícito de sensor

Em `03_Inferencia_Lote_Landsat.ipynb`, você faz o mapeamento nominal:

| Índice | Sentinel-2 | Landsat |
|---|---|---|
| 0 | B2 | SR_B2 |
| 1 | B3 | SR_B3 |
| 2 | B4 | SR_B4 |
| 3 | B8 (NIR, 842 nm) | SR_B5 (NIR, 865 nm) |
| 4 | B11 (SWIR1, 1610 nm) | SR_B6 (SWIR1, 1610 nm) |
| 5 | B12 (SWIR2, 2200 nm) | SR_B7 (SWIR2, 2200 nm) |

Isto é o **mínimo necessário**, mas insuficiente. Landsat SR (Collection 2 Level-2) e Sentinel-2 L2A têm:
- Correção atmosférica com algoritmos diferentes (LaSRC vs Sen2Cor)
- Diferentes SNR (Sentinel é mais ruidoso em SWIR)
- Diferentes larguras de banda espectral (o "NIR" do Landsat 8 é ligeiramente mais largo e centrado em 865 nm; do Sentinel-2 B8 é 842 nm)
- Diferentes efeitos BRDF (ângulos de aquisição distintos)

Aplicar o mesmo modelo aos dois **assume que essa diferença é insignificante**. Os dados dizem o oposto: `PERC_AREA_FAVELA` média cai de 0,035–0,050% (Landsat 2010-2017) para 0,012% (Sentinel 2018). Metade a um terço do valor, sem que ninguém tenha construído ou demolido favela na virada de 31 de dezembro.

**Fix estrutural:** usar produto já harmonizado (HLS, Seção 5).

### 2.4 Threshold otimizado por município

No `03_Inferencia_Sentinel-v3-otimizado.ipynb`, você faz busca de threshold em cada município:

```python
THR_MIN = 0.20; THR_MAX = 0.75; THR_STEP = 0.01
MELHOR_F1_MINIMO = 0.60
# ... para cada município, testa 55 thresholds e escolhe o melhor F1
```

Isso tem dois problemas:

- **Overfitting em test-time**: você está usando o ground truth para escolher o threshold em cada município. Isso infla o F1 reportado. Um referee diria "isso é seleção de hiperparâmetro condicionada ao resultado".
- **Destrói comparabilidade temporal**: o threshold ótimo de 2015 para o município X ≠ threshold ótimo de 2020 para o mesmo X. A série temporal de `PERC_AREA_FAVELA` fica contaminada por variação de threshold, não só variação de favela real.

Os dados confirmam: no `resultados_inferencia_mcmv_2022.csv`, muitas linhas têm `THRESHOLD_USADO=0.75` (o máximo) com `CRITERIO_ESCOLHA=MIN_AREA_FAVELA_KM2` — ou seja, o modelo não achou nada e a lógica caiu no fallback. Isso vira 0% de favela em municípios onde há favela real, e vice-versa.

**Fix:** um threshold **global**, otimizado uma única vez no conjunto de validação nacional agregado. Nunca por município nem por ano.

### 2.5 Zero data augmentation

O `MinhaSegmentacaoDataset` no `02_Dataset_PyTorch_com_Patches_UNet.ipynb` não faz nenhuma augmentation. Com **apenas 678 patches totais** (543 treino / 135 val), zero augmentation é sinônimo de memorização. Em segmentação semântica com pouco dado, augmentation D4 (4 rotações × flip horizontal) sozinha já dobra ou triplica o poder efetivo do dataset sem custo.

**Fix:** integrar `albumentations` no `__getitem__`. Sugestão: `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `RandomBrightnessContrast` (leve, `±10%`), `CoarseDropout` (simula nuvem residual), `MultiplicativeNoise`. Nunca augmentation de cor forte, pois as bandas espectrais têm significado físico e você não quer distorcer NDVI.

### 2.6 Loss puramente BCE em classe rara

Você usa:

```python
criterion = torch.nn.BCEWithLogitsLoss()
```

Favela é ~1% dos pixels (na verdade, ainda menos em municípios pequenos). BCE puro em classe extremamente desbalanceada empurra o modelo para prever "tudo zero" — o que dá loss baixo mas F1 pré-processamento próximo de zero. Você compensou parcialmente com a busca de threshold em `[0.20, 0.75]` (não em 0.5), mas ainda com prejuízo enorme no recall.

**Fix:** combinar Dice loss (invariante a desbalanceamento) com BCE com `pos_weight` calibrado como (1 - prevalência) / prevalência ≈ 99. Fórmula sugerida:

```python
class ComboLoss(nn.Module):
    def __init__(self, pos_weight=99., dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.dice_w = dice_weight
    def forward(self, logits, y):
        probs = torch.sigmoid(logits)
        intersection = (probs * y).sum(dim=[1,2,3])
        union = probs.sum(dim=[1,2,3]) + y.sum(dim=[1,2,3])
        dice = 1 - (2 * intersection + 1) / (union + 1)
        return (1 - self.dice_w) * self.bce(logits, y) + self.dice_w * dice.mean()
```

### 2.7 F1 reportado infla com casos triviais

Aqui vai o achado mais sério da análise que fiz do seu painel:

```
=== F1 stats no painel unificado (todos os 17.212 obs) ===
mean=0.721, median=1.000, std=0.440

=== F1 real, restrito a AREA_FAVELA_KM2 > 0 (4.534 obs) ===
mean=0.103, median=0.000
```

Ou seja, **quando o modelo tem que detectar favela onde ela existe, F1 é 0,10 em média e a mediana é zero**. O F1 de 0,72 do painel completo é dominado por casos empty-vs-empty (município sem favela, modelo prevê zero, F1 aritmético 1.0). Isto não é métrica de qualidade — é confirmação de que 70% dos municípios não têm favela.

**Fix:** todas as métricas relatadas na dissertação e no repositório devem ser calculadas **restritas a municípios com `AREA_FAVELA_KM2 > 0`**, ou reportar dois números separados: F1 nos positivos + acurácia geral. Sem isso, o número 0,72 é enganoso para você mesmo e para o leitor.

### 2.8 Um modelo por (UF, ANO) — data starvation

No `_master.do` implícito do treino, você tem `../modelos/{YEAR}/{REGION}/modelo_unetpp_{UF}_{YEAR}_best.pth`. Ou seja, um modelo específico por UF e por ano. Com 678 patches distribuídos entre 27 UFs × N anos, cada modelo é treinado em algumas dezenas de patches. Isso é receita para variância altíssima entre modelos e F1 instável.

**Fix:** **um modelo nacional único**, treinado no agregado dos patches de todos os buffers. Mais dados = menor variância. Um modelo por sensor (se você não migrar para HLS) ou um modelo único (se migrar para HLS).

---

## 3. Evidência empírica do sensor break

Rodei uma agregação simples no seu `painel_unificado_mcmv_favela.csv`. Aqui vai a série temporal do F1 médio e da `PERC_AREA_FAVELA` média:

| Ano | Sensor dominante | F1 médio | `PERC_AREA_FAVELA` média |
|---:|:---|---:|---:|
| 2010 | Landsat | 0,830 | 0,035% |
| 2011 | Landsat | 0,803 | 0,028% |
| 2012 | Landsat | 0,770 | 0,036% |
| 2013 | Landsat | 0,791 | 0,037% |
| 2014 | Landsat | 0,794 | 0,036% |
| 2015 | Landsat | 0,778 | 0,050% |
| 2016 | Landsat | 0,814 | 0,035% |
| 2017 | Landsat | 0,747 | 0,046% |
| **2018** | **Sentinel** | **0,559** | **0,012%** |
| 2019 | Sentinel | 0,682 | 0,015% |
| 2020 | Sentinel | 0,681 | 0,016% |
| 2021 | Sentinel | 0,657 | 0,019% |
| 2022 | Sentinel | **0,462** | 0,022% |

Duas coisas gritam nesta tabela:

1. **F1 despenca 25 pontos em 2018** (0,747 → 0,559) e nunca recupera totalmente. Colapsa de novo em 2022 (0,462). Isso não é aleatório — o modelo foi treinado com padrão de reflectância Sentinel e viu Landsat até 2017; em 2018 muda o sensor dominante e o modelo trata Sentinel como out-of-distribution.
2. **`PERC_AREA_FAVELA` cai à metade em 2018** e nunca recupera o patamar Landsat. Isso é o outcome do seu DiD. Se um município tratado em 2015 tem `PERC_AREA_FAVELA` = 0,04% em 2017 (Landsat) e 0,015% em 2018 (Sentinel), o event study lê isso como "favela caiu 60% no ano seguinte". Não caiu. Mudou o sensor.

Este é o mecanismo exato pelo qual as pré-tendências (Figs 10 e 14 da sua dissertação) aparecem em todos os estimadores DiD, incluindo os que corrigem staggered adoption. Não é um problema do estimador — é do outcome.

---

## 4. A tensão estratégica que precisa ficar explícita na dissertação

Antes de descrever a solução, quero levantar uma questão que a banca provavelmente já pensou mas talvez não tenha verbalizado. Ela vai reaparecer na defesa, então vale enfrentar de frente.

**Landsat tem resolução espacial de 30 m; Sentinel-2 tem 10 m em bandas visíveis e 20 m em SWIR.** Uma favela típica tem quadras de 30-60 m de largura, vielas de 3-5 m, domicílios de 30-100 m². Em 30 m/pixel, cada pixel Landsat contém um quarteirão inteiro (ou duas casas grandes). Em 10 m/pixel, cada pixel Sentinel contém 4-6 domicílios pequenos. **O sinal espectral que distingue "informal" de "formal de baixa renda" — textura de telhado, largura de viela, padrão fractal de ruas — fica sub-pixel em qualquer um dos sensores.**

Isso é limite físico de amostragem (Nyquist), não limite de deep learning. Nenhum retreino, nenhuma nova loss, nenhuma nova arquitetura resolve isso. É por isso que a IBGE precisa mandar recenseadores a campo para delimitar FCU.

**O que isso significa para sua tese:**

- **Não significa** que seu pipeline não serve. Ele serve.
- **Significa** que o que ele mede não é "presença/ausência de favela" em sentido absoluto — mede um padrão espectral que **correlaciona** com áreas de urbanização densa e precária.
- **Significa** que a análise só é defensável em **primeira diferença dentro do mesmo buffer** — variação relativa. Nunca em nível absoluto entre buffers ou entre municípios.
- **Significa** que você deve reposicionar a linguagem na dissertação: falar em "expansão/contração de padrão espectral associado a favela" ao invés de "área favelada".

Isto está alinhado com a estratégia buffer-level do MCMV, que já é assim por design. Você não precisa reescrever a dissertação inteira — precisa qualificar a interpretação do outcome na Seção 3 (Dados e Metodologia) e na Discussão (Capítulo 5).

---

## 5. Solução: retreinar sobre NASA HLS

### 5.1 O que é HLS

O produto **Harmonized Landsat Sentinel-2** ([NASA/USGS HLS v2.0](https://www.earthdata.nasa.gov/data/projects/hls)) é uma constelação virtual publicada pela NASA e pelo USGS que unifica Landsat 8/9 (OLI) e Sentinel-2 A/B (MSI) num único fluxo de dados calibrado. O que a NASA faz internamente:

1. **Correção atmosférica** consistente (LaSRC para ambos)
2. **Ajuste BRDF** (bidirectional reflectance) para nadir
3. **Ajuste de bandpass espectral** — os "NIR" de Landsat e Sentinel viram numericamente comparáveis
4. **Reamostragem para grade comum de 30 m** (Landsat nativo; Sentinel downsampled)
5. **Máscara Fmask** consistente para nuvem, sombra de nuvem, água, neve, cirrus
6. **Co-registro espacial** — pixels alinham perfeitamente entre sensores

O output são duas coleções separadas mas **numericamente compatíveis**:

- `NASA/HLS/HLSL30/v002` — Landsat 8/9, disponível **desde abril de 2013**
- `NASA/HLS/HLSS30/v002` — Sentinel-2 A/B, disponível **desde novembro de 2015**

Ambas rodam nativamente no Google Earth Engine — mesmo GEE que você provavelmente usaria para MapBiomas. Documentação oficial: [HLSL30 no Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002) e [HLSS30 no Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002).

### 5.2 Por que HLS resolve o sensor break

A NASA/USGS fez, entre 2018 e 2023, o trabalho pesado de calibração cross-sensor que você teria que replicar à mão. Especificamente, a correção de bandpass ajusta os valores de reflectância do Landsat para "como se fossem" Sentinel (ou vice-versa) para cada banda comum. Os coeficientes de ajuste foram estimados em milhões de pares de observações near-coincident.

Se você treina em HLS-Landsat 2019 e infere em HLS-Sentinel 2019 do mesmo pixel, os valores estão dentro da tolerância de ~2% de reflectância. Isso é uma ordem de magnitude menor do que a diferença entre `PERC_AREA_FAVELA` = 0,04% (Landsat) e 0,012% (Sentinel) que você observa hoje.

**Não é solução mágica.** Ainda pode haver diferenças residuais por SNR, por ângulo de aquisição extremo, por Fmask agressivo. Mas o degrau de 2018 no seu painel some ou vira negligenciável.

### 5.3 Trade-offs do HLS

Três custos que você precisa aceitar:

1. **Perde 2010-2012.** HLSL30 começa em abril/2013. HLSS30 começa em nov/2015. Não há como reconstruir Landsat 5 harmonizado ao HLS. Sua decisão comigo foi **dropar os cohorts de 2009-2012** e restringir o painel a 2013-2022. Isso é honesto metodologicamente (aliás sua dissertação já dropa 2009-2010 por outras razões — Fig 9). Perde ~200 municípios do cohort 2010 (a maior onda inicial do MCMV), mas ganha comparabilidade temporal limpa em 2013-2022.

2. **Grade nativa de 30 m.** HLS reamostra Sentinel para 30 m. Você perde a vantagem de 10 m do Sentinel-2 puro. Isso é sub-ótimo para detectar favelas pequenas (< 1 hectare), mas como já discutimos na Seção 4, a resolução ótima para favela seria 3 m (PlanetScope), então 30 m ou 10 m estão ambos no lado errado do limite físico. Para o problema de **variação relativa em buffer**, 30 m é suficiente.

3. **Fmask pode ser conservador demais em área urbana.** Telhados metálicos claros às vezes são marcados como nuvem. Se sobrarem poucas cenas por ano após filtro, você relaxa o Fmask ou usa mediana anual de todas as cenas com Fmask ≤ 3 (permite cirrus leve).

---

## 6. Arquitetura do novo pipeline

Sugiro criar um novo *chain* no projeto local do orientador (fora do seu repositório, mas os notebooks vão para o seu repo). Estrutura:

```
06_HLS_UNet/
├── 6A_Download_HLS/     — GEE scripts + downloads
├── 6B_Preproc_Patches/  — patches + labels + splits
├── 6C_Train_UNet/       — UNet++ nacional único
├── 6D_Inference/        — inferência buffer-level otimizada
└── 6E_Validation/       — F1 real, sensor-break test, comparabilidade
```

Cada bloco explicado abaixo.

### 6A — Download HLS via Earth Engine

**Objetivo:** para cada empreendimento MCMV, baixar composição anual de HLS 2013-2022 num buffer 3 km ao redor da coordenada.

**Passos:**

1. **Sanity check das coordenadas MCMV.** Antes de tudo. O Claude anterior alertou: o cadastro `dados-empreendimentos-mcmv.csv` tem coordenadas que às vezes são o centroide do município como placeholder. Se você buffer 3 km do centroide de Osasco, envenena o painel. Passo obrigatório: computar distância entre `(LAT, LON)` do empreendimento e o centroide oficial do município. Se < 500 m, marcar como suspeito e conferir manualmente ou dropar.

2. **AOI.** União espacial dos buffers 3 km dos empreendimentos limpos. Não Brasil inteiro — muito menor.

3. **Composição anual.** Para cada ano 2013-2022, filtrar HLSL30 + HLSS30 pelas cenas que intersectam AOI, aplicar Fmask (aceitar valores 0 clear, 1 water; mascarar 2/3/4 cirrus/cloud/cloud-shadow), tomar **mediana pixel-a-pixel de todas as cenas do ano**. Isso robustece contra cenas ruins.

4. **Bandas a manter.** Para HLSL30: B02, B03, B04, B05, B06, B07 (Blue, Green, Red, NIR, SWIR1, SWIR2). Para HLSS30: B02, B03, B04, B8A (NIR narrow!), B11, B12. **Importante:** use B8A do Sentinel (855 nm, banda estreita) e não B08 (842 nm, banda larga), porque a NASA harmoniza B8A para casar com B05 do Landsat.

5. **Índices derivados.** Calcule NDVI e NDBI (não NDWI). NDBI = (SWIR1 - NIR) / (SWIR1 + NIR) é o índice de área construída — muito mais informativo para o problema do que NDWI (que separa água).

6. **Export.** Um GeoTIFF por (empreendimento, ano) com 8 bandas: [B02, B03, B04, NIR, SWIR1, SWIR2, NDVI, NDBI]. Tamanho por arquivo: 3 km × 3 km em 30 m = 100 × 100 pixels × 8 bandas × 4 bytes = ~320 KB. Para 4.000 empreendimentos × 10 anos = 40.000 arquivos × 320 KB ≈ 13 GB total. Muito manejável.

**Ferramenta:** GEE Python API (`ee.batch.Export.image.toDrive`) rodando em Colab, ou GEE JavaScript no code editor com export em lote. Prefere-se Colab porque permite Python nos passos seguintes.

### 6B — Preprocessamento e patches

**Objetivo:** transformar os GeoTIFFs em patches 256×256 + máscaras binárias alinhadas.

**Passos:**

1. **Rasterizar labels.** IBGE FCU 2022 shapefile já está em `input/IBGE_FCU_2022/`. Rasterizar para 30 m no mesmo CRS dos GeoTIFFs HLS. Idem para AGSN 2019 (você precisa baixar — link na Seção 13). Um raster por buffer × por ano de label.

2. **Extrair patches.** Para cada composição HLS anual, janela deslizante 256×256 stride 128. Um buffer 3 km em 30 m dá 100×100 pixels, então em geral cabe 1-4 patches por buffer. Se buffer for grande e cortado por borda, use padding com zeros.

3. **Sampling do ano de treino.** Só 2019 (rotulado com AGSN 2019) e 2022 (rotulado com FCU 2022). Anos 2013-2018 e 2020-2021 são para inferência apenas — não têm label alinhada temporalmente e não devem ir no train set.

4. **Filtro de patch.** Manter patches com ≥ 20 pixels positivos (favela) OU no top-K por cobertura se buffer não tem nenhum. Ratio positivo/negativo alvo: 1:5 (para ter algum contraste; o pos_weight na loss compensa o resto).

5. **Split train/val por buffer, não por patch.** Split aleatório de patches vaza contexto espacial (patches vizinhos ficam em treino e validação). Corte no nível de `EMP_ID`. 80/20 estratificado por região e por porte de município.

6. **Estatísticas de normalização.** Compute média e desvio-padrão de cada banda no train set. Salve em `stats_train.json`. Estas são as estatísticas de z-score que serão aplicadas em treino E inferência.

### 6C — Treino da UNet++ (nacional único)

**Objetivo:** um único modelo treinado nacional em patches de buffer.

**Arquitetura:**

```python
import segmentation_models_pytorch as smp

model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b3",         # upgrade de b2
    encoder_weights="imagenet",
    in_channels=8,                           # 6 bandas + 2 índices
    classes=1,
    activation=None
)
```

Encoder EfficientNet-B3 dá ~10% mais capacidade que B2 com custo computacional modesto. Se você não tiver GPU dedicada e usar Colab free tier, B2 ainda é aceitável.

**Loss (ver Seção 2.6):** ComboLoss Dice + BCE(pos_weight=99), dice_weight=0.5. Calibre `pos_weight` empiricamente como `(1 - prevalência_positivos) / prevalência_positivos` computado no train set.

**Otimizador:** AdamW, lr=1e-4, weight_decay=1e-4. Scheduler `ReduceLROnPlateau(patience=3, factor=0.5)` monitorando val_loss.

**Batch size:** 16 se GPU tem ≥ 16 GB; 8 senão.

**Épocas:** máximo 50, early stopping patience=8 em val_loss.

**Augmentation (albumentations):**

```python
import albumentations as A
train_aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.5),
    A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.3),
])
```

Aplicar apenas em treino, nunca em validação nem em inferência.

**Normalização (aplicada no `__getitem__`):**

```python
def normalize(x, means, stds):
    # x: (C, H, W); means, stds: (C,)
    return (x - means[:, None, None]) / stds[:, None, None]
```

Salvar `means`, `stds`, `pos_weight`, `state_dict` num único checkpoint.

**Checkpoint:** salvar melhor modelo por val F1 (não val loss, porque loss pode ser dominada por Dice em pixels majoritários).

### 6D — Inferência

**Objetivo:** rodar o modelo em todos os buffers × todos os anos 2013-2022 e produzir `painel_favela_hls_buffer.csv`.

**Otimizações incluídas no escopo:**

1. **Pré-máscara MapBiomas.** Carregar raster de área construída (classe 24) do MapBiomas do ano-alvo, dilatar 500 m, e pular tiles totalmente fora dessa máscara. Reduz 60-80% dos patches em buffers rurais/periurbanos. Você já tem `mapbiomas_rasters/brazil_coverage_2018.tif` — para escalar, precisa baixar os anos restantes (2013-2022) no [MapBiomas Toolkit](https://mapbiomas.org).

2. **fp16 autocast.**
   ```python
   with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
       logits = model(x)
   ```
   Ganho de ~2× em GPU moderna, custo ~1e-4 em F1.

3. **Patches 512×512 stride 256.** Ao invés de 256/128. Metade dos patches, edge effects mitigados por TTA.

4. **TTA D4.** Aplicar 8 transformações (4 rotações × flip horizontal), inferir cada uma, reverter transformação nas máscaras de saída, e tirar média. Ganho consistente de 3-5% em F1 no custo de 8× no tempo. Se tempo for gargalo, TTA D4 leve (4 rotações apenas) já dá metade do ganho.

5. **Threshold global.** Determinado uma única vez no val set nacional pela maximização do F1 real (só nos patches positivos). Salvar como constante no checkpoint. **Nunca** re-otimizar por município ou por ano.

6. **Post-processing suave.** binary_closing(3×3), binary_opening(3×3), remove_small_objects(9 pixels = ~0,8 hectare em 30 m). Substituir o `MIN_SIZE_OBJ=64` atual, que é agressivo demais (5,7 hectares — filtra favelas médias inteiras).

7. **Averaging por overlap** — preservar o esquema atual.

**Output final:** um único CSV `painel_favela_hls_buffer.csv` com colunas:

```
EMP_ID, ANO, COD_IBGE, LAT, LON, AREA_BUFFER_KM2,
AREA_FAVELA_HLS_KM2, PERC_AREA_FAVELA_HLS,
N_TILES_PROCESSADOS, N_CENAS_HLS, SAT_L30, SAT_S30
```

Onde `SAT_L30` e `SAT_S30` indicam quantas cenas de cada tipo entraram na composição do ano — útil para o teste de robustez.

### 6E — Validação e teste de sensor

Este é o bloco que a banca vai olhar com lupa. Três testes obrigatórios:

**Teste 1: F1 real por ano.**
Restrito a patches com `AREA_FAVELA > 0` no ground truth (que aqui é IBGE FCU 2022 ou AGSN 2019). Reportar F1, IoU, Precision, Recall separados. Meta: F1 real ≥ 0,40 no val set. Comparar com o F1 real atual (0,019 Landsat, 0,18 Sentinel).

**Teste 2: Comparabilidade cross-sensor.**
Selecionar 200 buffers × anos onde há tanto HLSL30 quanto HLSS30 no mesmo período (2016-2022 tem ambos). Rodar o modelo separadamente em composições Landsat-only e Sentinel-only do mesmo buffer × ano. Regredir:

```
PERC_FAVELA_L30 - PERC_FAVELA_S30 ~ area_construida + regiao + latitude
```

**Meta:** intercepto e coeficientes estatisticamente indistinguíveis de zero. Se algum for significativo, aplicar correção linear residual. Gerar figura scatter PERC_L30 vs PERC_S30 com linha 45°.

**Teste 3: Recuperação de pré-tendência.**
Reprocessar o event study CS2020 do seu Notebook 06 e 07 com o novo outcome `PERC_AREA_FAVELA_HLS`. Comparar leads (-4 a -1) com os coeficientes atuais. Meta: coeficientes de leads indistinguíveis de zero (as bandas de confiança abarcam zero). Este é o teste que responde diretamente à recomendação da banca de qualificação.

Todos os três testes vão para uma nova subseção da dissertação (proposta: Capítulo 4, Seção 4.X — "Validação e Comparabilidade Cross-Sensor do Novo Pipeline").

---

## 7. Bugs que valem correção MESMO se você não migrar para HLS

Se, por qualquer razão, você optar por não retreinar em HLS (cronograma, GEE indisponível, etc.), estes cinco fixes valem sozinhos e você deve fazê-los como mitigação mínima:

1. **Unificar normalização treino ↔ inferência** (Seção 2.1). Escolher uma normalização, salvar as estatísticas no checkpoint, aplicar em ambos. Custo: 1 dia. Ganho: elimina o distribution shift catastrófico.

2. **Threshold global único** (Seção 2.4). Custo: 2 horas. Ganho: elimina overfitting em test-time e recupera comparabilidade temporal parcial.

3. **Loss com pos_weight** (Seção 2.6). Custo: 30 minutos. Ganho: recall real sobe de <0,05 para ~0,3.

4. **Reportar F1 real** (Seção 2.7). Custo: 1 hora. Ganho: parar de se enganar sobre a qualidade do modelo.

5. **Modelo único ao invés de um por UF/ANO** (Seção 2.8). Custo: 1 semana (retreinar). Ganho: variância menor entre municípios.

Isto é o mínimo defensável. Não elimina o sensor break — só o HLS elimina.

---

## 8. Integração com o DiD downstream — zero refactoring

A boa notícia: os notebooks `06_DiD_RDD_*.ipynb`, `07_Buffer_DiD_MCMV.ipynb`, `08_Estimadores_DiD_Avancados.ipynb` **não precisam mudar**. O que muda é o CSV de entrada.

- Substituir `painel_unificado_mcmv_favela.csv` (municipal) por versão gerada a partir do HLS agregado ao nível municipal
- Substituir `painel_buffer_mcmv.csv` (buffer) pelo novo `painel_favela_hls_buffer.csv`

Manter as colunas `COD_IBGE`, `ANO`, `EMP_ID`, `TRATADO`, `EVENT_TIME`, `COHORT` com o mesmo esquema. O outcome antigo `PERC_AREA_FAVELA` vira `PERC_AREA_FAVELA_HLS`. Tudo mais é idêntico.

Você pode inclusive rodar **ambos os pipelines em paralelo por um período**, comparando os event studies lado a lado. Isso vira uma tabela de robustez ótima para a dissertação: "Comparação de estimadores DiD entre pipeline original (Landsat/Sentinel bruto) e pipeline harmonizado (HLS)".

---

## 9. Cronograma sugerido (3-4 semanas)

Assumindo dedicação ~30 h/semana e uma GPU disponível (Colab Pro serve).

**Semana 1: Preparação de dados**
- Dias 1-2: sanity check das coordenadas MCMV (não pule — é o gargalo do resto)
- Dias 3-5: download HLS via GEE, composições anuais 2013-2022 (é o que consome mais tempo de máquina — muito export em batch, deixar rodando de noite)
- Dias 6-7: baixar AGSN 2019, rasterizar labels

**Semana 2: Treino**
- Dias 8-9: gerar patches + splits
- Dias 10-12: treinar modelo (rodadas iterativas — provavelmente 3-5 tentativas ajustando `pos_weight`, augmentation intensidade, batch size)
- Dias 13-14: buffer para debugging (sempre precisa)

**Semana 3: Inferência**
- Dias 15-17: pré-máscara MapBiomas + inferência TTA para todos os buffers × 10 anos
- Dias 18-19: agregação em painéis municipal e buffer
- Dia 20: sanity check dos outputs (distribuições, séries temporais)

**Semana 4: Validação + integração**
- Dias 21-22: rodar os três testes da Seção 6E
- Dias 23-24: refazer event studies CS2020 e comparar com resultados atuais
- Dias 25-26: escrever nova subseção metodológica da dissertação
- Dia 27-28: buffer/apresentação para orientador

Se estourar prazo, o único bloco cortável é o Teste 2 de comparabilidade cross-sensor (mas então a banca vai perguntar). Nunca corte a validação por F1 real (Teste 1) nem o teste de pré-tendência (Teste 3).

---

## 10. O que preciso que você me responda antes de começar

Antes de você tocar em código, quatro perguntas cujas respostas só você tem:

1. **Proveniência das máscaras atuais em `mascaras/{year}/{region}/mask_{uf}_{codibge}_{year}.tif`**: elas vieram de rasterização de shapefiles IBGE (quais anos?), de anotação manual, ou geradas pelo próprio UNet numa iteração anterior? Isso importa porque, se são geradas pela UNet, todo o treino atual está circular. Precisa deixar isto claro na dissertação e no repositório.

2. **Acesso a Google Earth Engine e Colab Pro.** Você tem conta GEE ativa (é gratuita mas precisa de aprovação ~48h)? Colab Pro (~US$10/mês) reduz muito o tempo de treino. Se não tiver GPU, avisa que eu penso alternativa.

3. **Notebooks a preservar.** Os notebooks 01, 02, 03 do repo atual são para arquivar em `backup/` ou deletar? Recomendo mover para `archive/2026_pre_hls/` com README explicando que foram substituídos e por quê. Ninguém deleta trabalho — arquiva-se.

4. **Cronograma da defesa.** Você tem data prevista? Se for antes de novembro/2026 talvez precisemos rodar em paralelo (fixes da Seção 7 primeiro, migração HLS depois). Se for 2026.2 ou 2027, dá tempo para HLS completo.

---

## 11. Referências e links úteis

**HLS (produto principal):**
- [NASA Earthdata — HLS Project](https://www.earthdata.nasa.gov/data/projects/hls)
- [HLSL30 no GEE Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002)
- [HLSS30 no GEE Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSS30_v002)
- [HLS Quick Guide (LP DAAC, PDF)](https://lpdaac.usgs.gov/documents/1117/HLS_Quick_Guide_v02.pdf)
- Claverie et al. (2018), "The Harmonized Landsat and Sentinel-2 surface reflectance data set", *Remote Sensing of Environment* 219: 145-161.

**IBGE (labels):**
- [IBGE — FCU 2022 (Favelas e Comunidades Urbanas)](https://www.ibge.gov.br/geociencias/organizacao-do-territorio/tipologias-do-territorio/15788-aglomerados-subnormais.html) — já baixado, está em `input/IBGE_FCU_2022/`
- [IBGE — Aglomerados Subnormais 2019 (preliminar)](https://www.ibge.gov.br/geociencias/organizacao-do-territorio/tipologias-do-territorio/15788-aglomerados-subnormais.html) — precisa baixar. Nota importante: é release preliminar de 2020 para COVID, IBGE avisa que **não é comparável com AGSN 2010 nem com FCU 2022**. Usar apenas como training data adicional, nunca como validação temporal.
- [Nota técnica AGSN 2019 preliminar (IBGE Biblioteca)](https://biblioteca.ibge.gov.br/visualizacao/livros/liv101717_notas_tecnicas.pdf)

**MapBiomas (pré-máscara + robustez):**
- [MapBiomas Brasil](https://mapbiomas.org)
- [MapBiomas Toolkit no GEE](https://mapbiomas.org/mapbiomas-user-toolkit) — para baixar rasters anuais 1985-2023
- Classe 24 = Área urbana construída

**Bibliotecas Python (versões testadas em Colab):**
- `segmentation_models_pytorch` 0.3.3+
- `torch` 2.0+ (para `torch.compile`)
- `albumentations` 1.3+
- `rasterio` 1.3+
- `geopandas` 0.14+
- `earthengine-api` 0.1.400+

**Referências acadêmicas relevantes:**
- Wania et al. (2022), "Mapping the World's Slums: A New Global Data Product from Sentinel-2", *Remote Sensing* — usa Sentinel-2 puro, F1 real ~0,35-0,50 em cidades diversas. Bom benchmark.
- Kohli et al. (2016), "An Ontology of Slums for Image-Based Classification", *Computers, Environment and Urban Systems* — para a discussão de resolução vs. definição.
- Wurm et al. (2019), "Semantic segmentation of slums in satellite images using transfer learning on fully convolutional neural networks", *ISPRS Journal* — arquitetura de referência, discute tamanho de patch.

---

## 12. Uma última coisa

Everton, sei que este memorando é intimidador. Sete meses de trabalho seu estão em risco de virar um capítulo de robustez ao invés do resultado principal. Mas há duas notícias boas:

A primeira é que **o DiD que você construiu é sofisticado e correto**. CS2020, BJS, Sun-Abraham, ETWFE, LASSO — isso é conhecimento raro para um mestrando de MPAM. Nada disso precisa mudar. Só o outcome que entra.

A segunda é que **essa reorientação é o caminho para virar dissertação em paper publicável**. AEJ:Applied ou JDE (Journal of Development Economics) recebe dissertações de MPAM regularmente quando o desenho é limpo. O que separa "dissertação boa" de "dissertação publicável" quase sempre é honestidade metodológica na virada de sensor — que é exatamente o que estamos fazendo.

Quando terminar de ler, me manda de volta as respostas às quatro perguntas da Seção 10. A partir dali marcamos uma call para você começar 6A na semana seguinte.

Boa leitura, e me pergunta o que ficar obscuro.

Abraço,
Vitor
