# -----------------------------------------------------------------------------
# 06 — Balancedness Check (Municipal MapBiomas) (transcricao R de Notebooks/
#       06_Balancedness_Check_Municipal.ipynb)
# -----------------------------------------------------------------------------
# O painel mapbiomas_consolidado.csv (NB01) e construido via grade completa
# (COD_IBGE x ANO) e o outcome AREA_FAVELA_KM2 nao tem celulas faltantes. O
# foco aqui e o atrito real nos CONTROLES SNIS (POP_URBANA/LOG_POP, INV_MUN/
# LOG_INV), nao no outcome.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, ggplot2)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

COHORTS_EXCL <- c(2009, 2010)
theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 1. Carregar painel e checar completude do outcome ---------------------------------
df <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df[, COD_IBGE := as.integer(COD_IBGE)]
df_ok <- df[!(COHORT %in% COHORTS_EXCL)]

cat(sprintf("Painel bruto:    %s obs | %s municipios | anos %d-%d\n",
            format(nrow(df), big.mark=","), format(uniqueN(df$COD_IBGE), big.mark=","),
            min(df$ANO), max(df$ANO)))
cat(sprintf("Painel filtrado: %s obs | %s municipios (excl. coortes %s)\n",
            format(nrow(df_ok), big.mark=","), format(uniqueN(df_ok$COD_IBGE), big.mark=","),
            paste(COHORTS_EXCL, collapse=",")))

n_anos <- uniqueN(df$ANO)
anos_por_mun <- df[, .(n = uniqueN(ANO)), by = COD_IBGE]
cat(sprintf("Anos no painel: %d\n", n_anos))
cat(sprintf("Municipios presentes em TODOS os anos: %s/%s (%.1f%%)\n",
            format(sum(anos_por_mun$n == n_anos), big.mark=","), format(nrow(anos_por_mun), big.mark=","),
            mean(anos_por_mun$n == n_anos) * 100))

n_missing_outcome <- sum(is.na(df$AREA_FAVELA_KM2))
cat(sprintf("Celulas faltantes em AREA_FAVELA_KM2: %d (esperado: 0)\n", n_missing_outcome))

## 2. Atrito real: controles SNIS -----------------------------------------------------
comp <- df[, .(N_MUNIS = uniqueN(COD_IBGE),
               PCT_MISS_POP = mean(is.na(POP_URBANA)) * 100,
               PCT_MISS_INV = mean(is.na(INV_MUN)) * 100), by = ANO][order(ANO)]
cat("=== % ausente em controles SNIS, por ano ===\n")
print(comp)

n_log_pop_zero_2022 <- sum(df$ANO == 2022 & df$LOG_POP == 0.0, na.rm = TRUE)
n_log_pop_nan_2022  <- sum(df$ANO == 2022 & is.na(df$LOG_POP))
n_2022 <- sum(df$ANO == 2022)

cat("=== Diagnostico: LOG_POP em 2022 ===\n")
cat(sprintf("Municipios em 2022: %d\n", n_2022))
cat(sprintf("  LOG_POP == 0.0 (falso zero): %d\n", n_log_pop_zero_2022))
cat(sprintf("  LOG_POP == NaN (sem registro SNIS): %d\n", n_log_pop_nan_2022))

p_atrito <- ggplot(comp, aes(x = ANO)) +
  geom_line(aes(y = PCT_MISS_POP, color = "POP_URBANA / LOG_POP")) +
  geom_point(aes(y = PCT_MISS_POP, color = "POP_URBANA / LOG_POP")) +
  geom_line(aes(y = PCT_MISS_INV, color = "INV_MUN / LOG_INV")) +
  geom_point(aes(y = PCT_MISS_INV, color = "INV_MUN / LOG_INV")) +
  geom_vline(xintercept = 2021.5, color = "red", linetype = "dashed", alpha = 0.6) +
  labs(x = "Ano", y = "% ausente", color = NULL,
       title = "Atrito nos controles SNIS por ano -- painel municipal MapBiomas")
ggsave(file.path(RESULTS, "nb06_balancedness_controles_snis.png"), p_atrito, width = 10, height = 4, dpi = 150)

## 3. A ausencia de controles e correlacionada com o tratamento? -----------------------
df_pre2022 <- df_ok[ANO != 2022]
df_pre2022[, MISSING_POP := as.integer(is.na(POP_URBANA))]

ct <- table(df_pre2022$MISSING_POP, df_pre2022$TRATADO_EVER)
cat("=== Tabela de contingencia: ausencia de POP_URBANA x tratamento (excl. 2022) ===\n")
print(ct)

p_chi <- NA_real_
if (all(dim(ct) == c(2, 2))) {
  test <- chisq.test(ct)
  p_chi <- test$p.value
  cat(sprintf("Teste chi2: chi2=%.3f, p=%.4f, df=%d\n", test$statistic, p_chi, test$parameter))
  cat(if (p_chi < 0.05) "-> Ausencia correlacionada com tratamento\n" else "-> Sem evidencia de ausencia seletiva\n")
} else {
  cat("Tabela degenerada -- sem variacao suficiente para o teste.\n")
}

## 4. Sintese e exportacao --------------------------------------------------------------
n_mun_total <- uniqueN(df$COD_IBGE)
pct_outcome_completo <- 100 * (1 - mean(is.na(df$AREA_FAVELA_KM2)))
pct_pop_ausente_total <- 100 * mean(is.na(df$POP_URBANA))
pct_pop_ausente_excl2022 <- 100 * mean(is.na(df[ANO != 2022]$POP_URBANA))

df_sintese <- data.table(
  Painel = "Municipal (MapBiomas)", Municipios = n_mun_total,
  Anos = sprintf("%d-%d", min(df$ANO), max(df$ANO)),
  `Outcome completo (%)` = sprintf("%.1f%%", pct_outcome_completo),
  `POP_URBANA ausente, total (%)` = sprintf("%.1f%%", pct_pop_ausente_total),
  `POP_URBANA ausente, excl. 2022 (%)` = sprintf("%.1f%%", pct_pop_ausente_excl2022),
  `Chi2 p-valor (ausencia x tratamento)` = sprintf("%.3f", p_chi)
)
cat("=== Sintese -- Balancedness Municipal MapBiomas ===\n")
print(df_sintese)
fwrite(df_sintese, file.path(RESULTS, "nb06_sintese.csv"))

tex_lines <- c(
  "\\begin{tabular}{lrrrrr}", "\\toprule",
  "Painel & Municipios & Outcome completo & Pop. ausente (total) & Pop. ausente (excl. 2022) & $\\chi^2$ $p$ \\\\",
  "\\midrule",
  sprintf("Municipal (MapBiomas) & %d & %.1f\\%% & %.1f\\%% & %.1f\\%% & %.3f \\\\",
          n_mun_total, pct_outcome_completo, pct_pop_ausente_total, pct_pop_ausente_excl2022, p_chi),
  "\\bottomrule", "\\end{tabular}"
)
writeLines(tex_lines, file.path(RESULTS, "nb06_tab_balancedness.tex"))

cat("\n06_balancedness_check_municipal.R concluido.\n")
