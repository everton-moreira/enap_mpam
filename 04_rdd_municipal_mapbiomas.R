# -----------------------------------------------------------------------------
# 04 — RDD Municipal MapBiomas: Corte de 50.000 Habitantes (transcricao R de
#       Notebooks/04_RDD_Municipal_MapBiomas.ipynb)
# -----------------------------------------------------------------------------
# Sharp RDD no corte de 50.000 habitantes (elegibilidade MCMV Faixa 1), outcome
# LOG_AREA_FAVELA (MapBiomas). Running variable: POP_URBANA media 2010-2011.
#
# Diferenca de design: usa o pacote `rdrobust` R nativo (sem o bug de
# incompatibilidade com NumPy>=2.0 que afeta o port Python no caminho `covs=`)
# — a secao de RDD com covariavel roda sem try/except.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, rdrobust, ggplot2)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

CUTOFF        <- 50000
BASELINE_ANOS <- c(2010, 2011)
ANO_VIZ       <- 2010
COR_BELOW <- "steelblue"; COR_ABOVE <- "darkorange"

theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

cat(sprintf("Corte: %s habitantes\n", format(CUTOFF, big.mark = ",")))
cat(sprintf("Baseline running variable: %s\n", paste(BASELINE_ANOS, collapse = ", ")))

## 2. Carregamento do painel municipal MapBiomas ------------------------------------
df <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df[, COD_IBGE := as.integer(COD_IBGE)]
cat(sprintf("%s obs | %d municipios | anos %d-%d\n",
            format(nrow(df), big.mark = ","), uniqueN(df$COD_IBGE), min(df$ANO), max(df$ANO)))

## 3. Running variable: populacao urbana media no baseline ---------------------------
pop_avg <- df[ANO %in% BASELINE_ANOS, .(POP_RUNNING = mean(POP_URBANA, na.rm = TRUE)), by = COD_IBGE]
df_rdd <- merge(df, pop_avg, by = "COD_IBGE", all.x = TRUE)
df_rdd[, RUNNING := POP_RUNNING - CUTOFF]
df_rdd[, ACIMA_CORTE := as.integer(POP_RUNNING >= CUTOFF)]

n_com_pop <- uniqueN(df_rdd[!is.na(POP_RUNNING)]$COD_IBGE)
cat(sprintf("Municipios com POP_RUNNING: %d/%d\n", n_com_pop, uniqueN(df$COD_IBGE)))

df_base <- df_rdd[ANO == ANO_VIZ & !is.na(LOG_AREA_FAVELA) & !is.na(POP_RUNNING)]
cat(sprintf("N (%d): %d | acima 50k: %d | abaixo: %d\n",
            ANO_VIZ, nrow(df_base), sum(df_base$ACIMA_CORTE), sum(1 - df_base$ACIMA_CORTE)))
cat(sprintf("Amplitude POP_RUNNING: %s - %s\n",
            format(min(df_base$POP_RUNNING), big.mark = ","), format(max(df_base$POP_RUNNING), big.mark = ",")))

## 4. Binscatter — visualizacao da descontinuidade ------------------------------------
window <- 100000
df_plot <- df_base[POP_RUNNING >= CUTOFF - window & POP_RUNNING <= CUTOFF + window]

make_bins <- function(d, lado) {
  sub <- d[ACIMA_CORTE == lado]
  if (nrow(sub) < 5) return(NULL)
  nq <- min(20, max(1, nrow(sub) %/% 3))
  sub[, bin := cut(POP_RUNNING, breaks = quantile(POP_RUNNING, probs = seq(0, 1, length.out = nq + 1)),
                    include.lowest = TRUE)]
  sub[, .(x_mid = median(POP_RUNNING), y_mid = mean(LOG_AREA_FAVELA)), by = bin]
}
bin_below <- make_bins(df_plot, 0); bin_above <- make_bins(df_plot, 1)

p_bin <- ggplot() +
  geom_vline(xintercept = CUTOFF, color = "red", linetype = "dashed", linewidth = 1) +
  labs(x = "Populacao urbana (hab.)", y = "LOG_AREA_FAVELA (log km2)",
       title = sprintf("RDD Municipal (MapBiomas) -- Corte de 50.000 Habitantes (ano %d)", ANO_VIZ))
if (!is.null(bin_below)) p_bin <- p_bin +
  geom_point(data = bin_below, aes(x_mid, y_mid), color = COR_BELOW, size = 2.5) +
  geom_smooth(data = bin_below, aes(x_mid, y_mid), method = "lm", se = FALSE, color = COR_BELOW)
if (!is.null(bin_above)) p_bin <- p_bin +
  geom_point(data = bin_above, aes(x_mid, y_mid), color = COR_ABOVE, size = 2.5) +
  geom_smooth(data = bin_above, aes(x_mid, y_mid), method = "lm", se = FALSE, color = COR_ABOVE)
ggsave(file.path(RESULTS, "nb04_rdd_binscatter.png"), p_bin, width = 10, height = 5, dpi = 150)

## 5. Sharp RDD (rdrobust) — ano a ano ------------------------------------------------
ANOS_RDD <- sort(unique(na.omit(df_rdd$ANO)))
resultados_rdd <- list()
for (ano in ANOS_RDD) {
  sub <- df_rdd[ANO == ano & !is.na(LOG_AREA_FAVELA) & !is.na(POP_RUNNING)]
  if (nrow(sub) < 30) next
  r <- tryCatch(
    rdrobust(y = sub$LOG_AREA_FAVELA, x = sub$POP_RUNNING, c = CUTOFF, kernel = "tri", bwselect = "mserd"),
    error = function(e) { cat(sprintf("AVISO -- ano %d sem estimativa RDD: %s\n", ano, conditionMessage(e))); NULL }
  )
  if (is.null(r)) next
  resultados_rdd[[length(resultados_rdd) + 1]] <- data.table(
    ano = as.integer(ano), n_total = nrow(sub), n_esq = r$N[1], n_dir = r$N[2],
    bw_otimo = round(r$bws[1, 1], 0), coef = round(r$coef[1, 1], 4),
    se = round(r$se[3, 1], 4), p_valor = round(r$pv[3, 1], 3),
    ic95_inf = round(r$ci[3, 1], 4), ic95_sup = round(r$ci[3, 2], 4)
  )
}
df_rdd_results <- rbindlist(resultados_rdd)
cat("=== Sharp RDD -- Efeito Local no Corte de 50.000 hab. (outcome: LOG_AREA_FAVELA) ===\n")
print(df_rdd_results)

## 6. RDD com covariavel (LOG_INV) no ano baseline -------------------------------------
sub_ctrl <- df_base[!is.na(LOG_INV)]
rdd_cov_row <- data.table(N = nrow(sub_ctrl), bandwidth = NA_real_,
                           tau = NA_real_, se_robusto = NA_real_, pval = NA_real_)
if (nrow(sub_ctrl) >= 50) {
  r_ctrl <- rdrobust(y = sub_ctrl$LOG_AREA_FAVELA, x = sub_ctrl$POP_RUNNING, c = CUTOFF,
                      covs = sub_ctrl[, .(LOG_INV)], kernel = "tri", bwselect = "mserd")
  cat(sprintf("N total: %d\n", nrow(sub_ctrl)))
  cat(sprintf("Bandwidth otimo: %.0f\n", r_ctrl$bws[1, 1]))
  cat(sprintf("Coeficiente (tau): %.4f\n", r_ctrl$coef[1, 1]))
  cat(sprintf("SE robusto:        %.4f\n", r_ctrl$se[3, 1]))
  cat(sprintf("p-valor:           %.3f\n", r_ctrl$pv[3, 1]))
  rdd_cov_row <- data.table(N = nrow(sub_ctrl), bandwidth = r_ctrl$bws[1, 1],
                             tau = r_ctrl$coef[1, 1], se_robusto = r_ctrl$se[3, 1],
                             pval = r_ctrl$pv[3, 1])
} else {
  cat("Amostra insuficiente com LOG_INV nao-nulo.\n")
}
fwrite(rdd_cov_row, file.path(RESULTS, "nb04_rdd_covariavel.csv"))
cat("RDD com covariavel salvo em nb04_rdd_covariavel.csv\n")

## 7. Teste de densidade no corte --------------------------------------------------------
x_mc <- na.omit(df_base$POP_RUNNING)
df_hist <- data.table(x = x_mc, lado = ifelse(x_mc < CUTOFF, "< 50k", ">= 50k"))
p_dens <- ggplot(df_hist[x >= 0 & x <= 200000], aes(x = x, fill = lado)) +
  geom_histogram(breaks = seq(0, 200000, length.out = 40), color = "white", alpha = 0.8) +
  geom_vline(xintercept = CUTOFF, color = "red", linetype = "dashed", linewidth = 1) +
  scale_fill_manual(values = c("< 50k" = COR_BELOW, ">= 50k" = COR_ABOVE)) +
  labs(x = "Populacao urbana (hab.)", y = "Frequencia",
       title = "Teste de Densidade -- Distribuicao da Running Variable", fill = NULL)
ggsave(file.path(RESULTS, "nb04_rdd_densidade.png"), p_dens, width = 10, height = 4, dpi = 150)

bw_mc <- 10000
n_left  <- sum(x_mc >= CUTOFF - bw_mc & x_mc < CUTOFF)
n_right <- sum(x_mc >= CUTOFF & x_mc < CUTOFF + bw_mc)
cat(sprintf("N na janela [%s - %s): %d\n", format(CUTOFF - bw_mc, big.mark = ","), format(CUTOFF, big.mark = ","), n_left))
cat(sprintf("N na janela [%s - %s]: %d\n", format(CUTOFF, big.mark = ","), format(CUTOFF + bw_mc, big.mark = ","), n_right))
binom_row <- data.table(janela_hab = bw_mc, n_esquerda = n_left,
                        n_direita = n_right, pval = NA_real_, conclusao = NA_character_)
if (n_left + n_right > 0) {
  pval_mc <- binom.test(n_right, n_left + n_right, p = 0.5)$p.value
  cat(sprintf("Teste binomial H0 (50/50 em torno do corte): p = %.3f\n", pval_mc))
  conclusao_mc <- if (pval_mc > 0.1) "Sem evidencia de manipulacao" else "Possivel manipulacao, interpretar com cautela"
  cat(paste0("-> ", conclusao_mc, "\n"))
  binom_row <- data.table(janela_hab = bw_mc, n_esquerda = n_left,
                          n_direita = n_right, pval = pval_mc, conclusao = conclusao_mc)
}
fwrite(binom_row, file.path(RESULTS, "nb04_rdd_binom_manipulacao.csv"))
cat("Teste binomial salvo em nb04_rdd_binom_manipulacao.csv\n")

## 8. Sensibilidade a bandwidth (ano baseline) --------------------------------------------
y_bw <- df_base$LOG_AREA_FAVELA; x_bw <- df_base$POP_RUNNING
bandwidths <- seq(5000, 80000, by = 5000)
bw_rows <- lapply(bandwidths, function(bw) {
  mask <- x_bw >= CUTOFF - bw & x_bw <= CUTOFF + bw
  if (sum(mask) < 10) return(data.table(bw = bw, coef = NA_real_, se = NA_real_))
  r <- tryCatch(rdrobust(y = y_bw[mask], x = x_bw[mask], c = CUTOFF, h = bw, kernel = "tri"),
                error = function(e) NULL)
  if (is.null(r)) return(data.table(bw = bw, coef = NA_real_, se = NA_real_))
  data.table(bw = bw, coef = r$coef[1, 1], se = r$se[3, 1])
})
df_bw <- rbindlist(bw_rows)
df_bw <- df_bw[!is.na(coef)]

p_bw <- ggplot(df_bw, aes(x = bw, y = coef)) +
  geom_ribbon(aes(ymin = coef - 1.96 * se, ymax = coef + 1.96 * se), alpha = 0.2, fill = COR_BELOW) +
  geom_line(color = COR_BELOW) + geom_point(color = COR_BELOW) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  labs(x = "Bandwidth (hab.)", y = "Coeficiente RDD (tau)",
       title = sprintf("Sensibilidade do Estimador RDD ao Bandwidth (Ano %d)", ANO_VIZ))
ggsave(file.path(RESULTS, "nb04_rdd_bandwidth.png"), p_bw, width = 10, height = 4, dpi = 150)

## 9. Exportacao ---------------------------------------------------------------------------
fwrite(df_rdd_results, file.path(RESULTS, "nb04_rdd_resultados.csv"))

tex_lines <- c(
  "\\begin{tabular}{rrrrrrr}", "\\toprule",
  "Ano & $N$ & $N$ (esq.) & $N$ (dir.) & Bandwidth & Coef. ($\\tau$) & SE \\\\", "\\midrule"
)
for (i in seq_len(nrow(df_rdd_results))) {
  r <- df_rdd_results[i]
  tex_lines <- c(tex_lines, sprintf("%d & %d & %d & %d & %.0f & %.4f & %.4f \\\\",
                                     r$ano, r$n_total, r$n_esq, r$n_dir, r$bw_otimo, r$coef, r$se))
}
tex_lines <- c(tex_lines, "\\bottomrule", "\\end{tabular}")
writeLines(tex_lines, file.path(RESULTS, "nb04_rdd_resultados.tex"))

cat("\n04_rdd_municipal_mapbiomas.R concluido.\n")
