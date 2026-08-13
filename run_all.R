# -----------------------------------------------------------------------------
# run_all.R — Roda todos os scripts R do pipeline (02, 04 a 10) em ordem numerica.
# -----------------------------------------------------------------------------
# Uso:
#   Rscript dados-r-everton/code/run_all.R
# (executar a partir da raiz do projeto, g:/Dissertacao-MPAM)
#
# Ordem numerica = ordem de dependencia: 08 (sintese) le outputs de 02/04/05/07,
# que ja terao rodado antes dele nesta sequencia. 10 e standalone (margem intensiva).
# Cada script roda em sessao R isolada (source(..., local = new.env())) e com
# tryCatch -- uma falha em um script e reportada mas nao interrompe o lote.
#
# 03_robustez_landsat_unet_vs_mapbiomas.R (robustez UNet vs MapBiomas) foi
# descontinuado e movido para historico/ -- o projeto nao usa mais o outcome
# UNet em nenhuma analise ativa. Numeracao 02->04->05... mantida de proposito
# (preserva o mapeamento 1:1 com os Notebooks Python) em vez de renumerar.
# -----------------------------------------------------------------------------

# CODE_DIR fixo (mesma convencao de ROOT hardcoded usada em todos os scripts
# 02-09 deste pipeline). Evita o bug de detectar o caminho via commandArgs()
# --file= -- esse argumento so existe quando o script roda via `Rscript
# arquivo.R` na linha de comando; ao rodar via RStudio (source/Run), ele nao
# existe e o working directory pode ja estar dentro de code/, duplicando o
# caminho (ex.: ".../code/dados-r-everton/code/../resultados").
ROOT     <- "g:/Dissertacao-MPAM"
CODE_DIR <- file.path(ROOT, "dados-r-everton", "code")
RES_DIR  <- file.path(ROOT, "dados-r-everton", "resultados")

SCRIPTS <- c(
  "02_did_municipal_mapbiomas.R",
  "04_rdd_municipal_mapbiomas.R",
  "05_estimadores_avancados_municipal.R",
  "06_balancedness_check_municipal.R",
  "07_robustez_qualidade_dados_municipal.R",
  "08_sintese_resultados_did_rdd.R",
  "09_intensidade_tratamento_municipal.R"
  # 10_intensidade_margem_intensiva.R esta excluido do run_all por design:
  # ele executa dois bootstraps via DIDmultiplegtDYN (C++, 499 replicacoes
  # cada, ~33 min por chamada). Os resultados sao cacheados em:
  #   dados-r-everton/resultados/cache_dch_binario.rds
  #   dados-r-everton/resultados/cache_dch_continuo.rds
  # IMPORTANTE: mantenha esses arquivos .rds entre sessoes. Se forem apagados
  # (ex.: por git clean), o script re-executa os bootstraps (~66 min total).
  # Para rodar o script 10 isoladamente:
  #   source("dados-r-everton/code/10_intensidade_margem_intensiva.R")
  # ou descomente a linha abaixo e rode run_all.R novamente.
  # "10_intensidade_margem_intensiva.R"
)

status <- data.frame(script = SCRIPTS, ok = NA, tempo_s = NA, erro = NA, stringsAsFactors = FALSE)

cat(strrep("=", 80), "\n")
cat("PIPELINE R — dados-r-everton — rodando", length(SCRIPTS), "scripts\n")
cat(strrep("=", 80), "\n\n")

for (i in seq_along(SCRIPTS)) {
  s <- SCRIPTS[i]
  path <- file.path(CODE_DIR, s)
  cat(sprintf("\n[%d/%d] %s\n", i, length(SCRIPTS), s))
  cat(strrep("-", 60), "\n")

  t0 <- Sys.time()
  ok <- tryCatch({
    source(path, local = new.env())
    TRUE
  }, error = function(e) {
    cat(sprintf("ERRO em %s: %s\n", s, conditionMessage(e)))
    FALSE
  })
  t1 <- Sys.time()

  status$ok[i] <- ok
  status$tempo_s[i] <- round(as.numeric(difftime(t1, t0, units = "secs")), 1)
  if (!ok) status$erro[i] <- "ver log acima"
}

cat("\n", strrep("=", 80), "\n", sep = "")
cat("RESUMO DA EXECUCAO\n")
cat(strrep("=", 80), "\n")
for (i in seq_len(nrow(status))) {
  cat(sprintf("  [%s] %-45s %6.1fs\n",
              ifelse(status$ok[i], "OK ", "FAIL"), status$script[i], status$tempo_s[i]))
}

n_fail <- sum(!status$ok)
if (n_fail > 0) {
  cat(sprintf("\n%d script(s) falharam. Revise os logs acima.\n", n_fail))
} else {
  cat("\nTodos os scripts rodaram com sucesso.\n")
}
cat(sprintf("Outputs em: %s\n", RES_DIR))
