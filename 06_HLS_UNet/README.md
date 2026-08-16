# `06_HLS_UNet/` — Pipeline retrainado sobre NASA HLS

**Proposta de reorientação do pipeline de segmentação de favelas para eliminar o sensor break Landsat↔Sentinel de 2018.**

Este diretório contém os 5 scripts que substituem `01_Geracao_Patches.ipynb`, `02_Dataset_PyTorch_com_Patches_UNet.ipynb` e os três notebooks `03_Inferencia_*.ipynb`. A justificativa técnica completa está em [`docs/2026-08_reorientacao_pipeline_hls.md`](../docs/2026-08_reorientacao_pipeline_hls.md).

## Por que refazer

Três achados empíricos motivaram a reorientação (detalhes no memo):

1. **F1 real do modelo atual é 0,019 (Landsat) / 0,18 (Sentinel)** — não os 0,72 do painel, que inclui casos triviais empty-vs-empty.
2. **Quebra de sensor em 2018 confirmada nos dados** — F1 despenca 0,79→0,56; `PERC_AREA_FAVELA` cai à metade quando muda para Sentinel.
3. **Distribution shift treino↔inferência** — treino usa reflectância crua; inferência usa percentil 2–98. O modelo nunca vê esse input em treino.

## Solução

Retreinar UNet++ EfficientNet-B3 sobre **NASA HLS (Harmonized Landsat Sentinel-2)** — produto oficial que já aplica correção atmosférica, BRDF, bandpass e reamostragem para grade comum de 30 m. Elimina o sensor break por construção.

## Arquitetura dos 5 blocos

```
6A_download_hls.py       → composições anuais HLS por buffer, via Google Earth Engine
6B_generate_patches.py   → rasteriza labels IBGE, gera patches 256×256, split por buffer, calcula stats
6C_train_unet.py         → treina UNet++ com Dice+BCE(pos_weight), augmentation, F1 real como métrica
6D_inference.py          → inferência com TTA D4, fp16, pré-máscara MapBiomas, threshold global
6E_validation.py         → 3 testes: F1 real por ano; comparabilidade cross-sensor; comparação com pipeline antigo
```

## Fluxo de trabalho

```
Semana 1: 6A (download HLS via GEE, roda de noite)
Semana 2: 6B (patches) → 6C (treino, 3-5 tentativas)
Semana 3: 6D (inferência full panel)
Semana 4: 6E (validação) → integração no DiD existente
```

## Como rodar

### Setup

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Autenticar Google Earth Engine (uma única vez, abre browser)
earthengine authenticate

# 3. Preparar CSV de coordenadas limpas dos empreendimentos
#    (EMP_ID, LAT, LON, COD_IBGE, REGIAO)
#    IMPORTANTE: rodar sanity check antes — coordenadas do cadastro MCMV
#    frequentemente têm placeholders (centroide municipal).
```

### 6A — Download HLS

```bash
python 6A_download_hls.py \
    --input-csv data/coords_mcmv_cleaned.csv \
    --drive-folder hls_composites \
    --years 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022
```

Isto submete tasks assíncronas ao GEE — monitore em https://code.earthengine.google.com/tasks. Downloads terminados aparecem no seu Google Drive na pasta `hls_composites/`. Sincronize local antes de rodar 6B.

### 6B — Patches + labels + stats

```bash
python 6B_generate_patches.py \
    --hls-dir hls_composites \
    --fcu-2022 IBGE_FCU_2022/qg_2022_670_fcu_agreg.shp \
    --agsn-2019 agsn_2019/AGSN_2019.shp \
    --coords-csv data/coords_mcmv_cleaned.csv \
    --output-dir patches
```

Gera `patches/{train,val}/*.npz`, `patches/stats_train.json` e `patches/split_manifest.csv`.

### 6C — Treino

```bash
python 6C_train_unet.py \
    --patches-dir patches \
    --output-dir models \
    --epochs 50 \
    --batch-size 16
```

Requer GPU (Colab Pro basta). Salva `models/unetpp_hls_national.pth` (checkpoint com pesos + stats + pos_weight + threshold recomendado embutidos).

### 6D — Inferência

```bash
python 6D_inference.py \
    --checkpoint models/unetpp_hls_national.pth \
    --hls-dir hls_composites \
    --coords-csv data/coords_mcmv_cleaned.csv \
    --output-dir inference \
    --threshold 0.35 \
    --tta \
    --mapbiomas-dir mapbiomas_rasters
```

Gera `inference/painel_favela_hls_buffer.csv` — este é o novo outcome que alimenta os DiDs downstream (substituindo `painel_unificado_mcmv_favela.csv` na parte que se refere ao outcome de favela).

### 6E — Validação

```bash
python 6E_validation.py \
    --new-panel inference/painel_favela_hls_buffer.csv \
    --old-panel data/painel_unificado_mcmv_favela.csv \
    --output-dir validation
```

Produz figuras e tabelas para a nova subseção metodológica da dissertação.

## O que muda no DiD downstream

**Nada** nos scripts `02_did_municipal_mapbiomas.R`, `04_rdd_municipal_mapbiomas.R`, etc. O que muda é o CSV de entrada — o novo `painel_favela_hls_buffer.csv` substitui o outcome anterior.

Recomenda-se **rodar ambos pipelines em paralelo** por algum tempo e apresentar tabela de robustez mostrando estimativas DiD com outcome antigo e novo, lado a lado.

## Requisitos técnicos

- Python 3.9+
- CUDA GPU recomendada (Colab Pro T4/L4 basta)
- ~15 GB no Google Drive para HLS composites
- Conta Google Earth Engine (gratuita, ~48h para aprovação)

## Arquivos auxiliares

- `requirements.txt` — pacotes Python fixados
- `config.example.yaml` — template de configuração (opcional, todos os scripts também aceitam CLI args)

## Autoria e revisão

- **Scripts:** propostos por Vitor Pereira (orientador) em 2026-08-16 a partir da análise do repositório existente. Não testados end-to-end na sua base específica — funcionam como esqueleto tecnicamente sólido, mas o Everton deve validar cada bloco isoladamente antes de rodar em produção.
- **Discussão:** [`docs/2026-08_reorientacao_pipeline_hls.md`](../docs/2026-08_reorientacao_pipeline_hls.md)
- **PR:** aberto contra `main` para discussão. Não fazer merge até validação end-to-end.
