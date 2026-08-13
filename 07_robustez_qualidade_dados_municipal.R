# -----------------------------------------------------------------------------
# 07 — Robustez: Qualidade dos Dados (Municipal MapBiomas) (transcricao R de
#       Notebooks/07_Robustez_Qualidade_Dados_Municipal.ipynb)
# -----------------------------------------------------------------------------
# Testa 4 especificacoes: A (baseline), B (excl. municipio sempre-zero),
# C (excl. 2022), D (controles com mediana pre-2022) -- via fixest::feols.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, fixest, ggplot2, broom, patchwork, MASS)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

COHORTS_EXCL <- c(2009, 2010)
CONTROLES    <- c("LOG_POP", "LOG_INV", "FAV_PRE_MB")
theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 1. Carregar painel e confirmar escala dos problemas --------------------------------
df_raw <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df_raw[, COD_IBGE := as.integer(COD_IBGE)]

cat(sprintf("Painel: %d x %d | %d municipios\n", nrow(df_raw), ncol(df_raw), uniqueN(df_raw$COD_IBGE)))
cat(sprintf("Anos: %s\n", paste(sort(unique(df_raw$ANO)), collapse = ", ")))

max_y_por_mun <- df_raw[, .(maxY = max(AREA_FAVELA_KM2)), by = COD_IBGE]
MUNIS_COM_FAV <- max_y_por_mun[maxY > 0]$COD_IBGE
MUNIS_ZERO    <- max_y_por_mun[maxY == 0]$COD_IBGE

cat(sprintf("Municipios com >=1 deteccao de favela: %d (%.1f%%)\n",
            length(MUNIS_COM_FAV), length(MUNIS_COM_FAV) / nrow(max_y_por_mun) * 100))
cat(sprintf("Municipios sempre-zero:                %d (%.1f%%)\n",
            length(MUNIS_ZERO), length(MUNIS_ZERO) / nrow(max_y_por_mun) * 100))

n_2022 <- sum(df_raw$ANO == 2022)
n_falso_zero_2022 <- sum(df_raw$ANO == 2022 & df_raw$LOG_POP == 0.0, na.rm = TRUE)
cat(sprintf("Municipios em 2022 com LOG_POP==0.0 (falso-zero): %d/%d\n", n_falso_zero_2022, n_2022))

## 2. Preparacao das quatro especificacoes de amostra ----------------------------------
prep_painel <- function(d, excl_zeros = FALSE, excl_2022 = FALSE, fix_2022_controls = FALSE) {
  dd <- d[!(COHORT %in% COHORTS_EXCL)]
  if (excl_zeros) dd <- dd[COD_IBGE %in% MUNIS_COM_FAV]
  if (excl_2022) dd <- dd[ANO != 2022]
  if (fix_2022_controls) {
    for (c_ in c("LOG_POP", "LOG_INV")) {
      med_pre2022 <- median(dd[ANO != 2022][[c_]], na.rm = TRUE)
      mask <- dd$ANO == 2022 & dd[[c_]] == 0.0
      dd[mask, (c_) := med_pre2022]
    }
  }
  for (c_ in CONTROLES) {
    if (c_ %in% names(dd)) dd[is.na(get(c_)), (c_) := median(dd[[c_]], na.rm = TRUE)]
  }
  dd <- dd[!is.na(LOG_AREA_FAVELA)]
  dd
}

SPECS <- list(
  "A - Baseline (igual ao NB02)"            = prep_painel(df_raw),
  "B - Excl. sempre-zero (1 municipio)"     = prep_painel(df_raw, excl_zeros = TRUE),
  "C - Excl. 2022 (sem falso-zero)"         = prep_painel(df_raw, excl_2022 = TRUE),
  "D - Controles corrigidos (mediana pre-2022)" = prep_painel(df_raw, fix_2022_controls = TRUE)
)

cat("Especificacoes de amostra:\n")
for (nm in names(SPECS)) {
  d <- SPECS[[nm]]
  cat(sprintf("  %s: %d obs | %d municipios\n", nm, nrow(d), uniqueN(d$COD_IBGE)))
}

## 3. TWFE (nivel + controles + cluster municipio) para cada especificacao --------------
run_twfe <- function(d) {
  ctrl_disp <- intersect(CONTROLES, names(d))
  fml <- as.formula(paste0("LOG_AREA_FAVELA ~ TRATADO + ", paste(ctrl_disp, collapse = " + "),
                            " | COD_IBGE + ANO"))
  feols(fml, data = d, cluster = ~COD_IBGE)
}

twfe_results <- list()
for (nm in names(SPECS)) {
  twfe_results[[nm]] <- run_twfe(SPECS[[nm]])
  m <- twfe_results[[nm]]
  cat(sprintf("%-45s coef=%+.5f SE=%.5f p=%.3f N=%d\n", nm,
              coef(m)["TRATADO"], se(m)["TRATADO"], fixest::pvalue(m)["TRATADO"], m$nobs))
}

rows <- lapply(names(twfe_results), function(nm) {
  m <- twfe_results[[nm]]
  coef_ <- coef(m)["TRATADO"]; se_ <- se(m)["TRATADO"]; pval <- fixest::pvalue(m)["TRATADO"]
  n_mun <- uniqueN(SPECS[[nm]]$COD_IBGE)
  data.table(Especificacao = nm, `N munic.` = n_mun, `N obs.` = m$nobs,
             `ATT (log)` = round(coef_, 5), SE = round(se_, 5), `p-valor` = round(pval, 3),
             `IC 95% inf` = round(coef_ - 1.96 * se_, 5), `IC 95% sup` = round(coef_ + 1.96 * se_, 5),
             Sig. = fcase(pval < 0.01, "***", pval < 0.05, "**", pval < 0.10, "*", default = "n.s."))
})
df_tab <- rbindlist(rows)
cat("=== Tabela 1 -- Comparacao de Especificacoes TWFE Municipal (LOG_AREA_FAVELA) ===\n")
print(df_tab)
fwrite(df_tab, file.path(RESULTS, "nb07_qualidade_tabela_especs.csv"))

## 4. Event study TWFE para cada especificacao ------------------------------------------
run_event_study <- function(d, lags = c(-7, 7)) {
  dd <- copy(d)
  dd[, EVT := pmin(pmax(EVENT_TIME, lags[1]), lags[2])]
  ctrl_disp <- intersect(CONTROLES, names(dd))
  fml <- as.formula(paste0("LOG_AREA_FAVELA ~ i(EVT, ref = -1) + ", paste(ctrl_disp, collapse = " + "),
                            " | COD_IBGE + ANO"))
  m <- feols(fml, data = dd, cluster = ~COD_IBGE)
  td <- as.data.table(broom::tidy(m, conf.int = TRUE))
  td <- td[grepl("^EVT::", term)]
  td[, et := as.integer(gsub("EVT::", "", term))]
  rbind(data.table(et = -1L, estimate = 0, conf.low = 0, conf.high = 0),
        td[, .(et, estimate, conf.low, conf.high)])[order(et)]
}

es_results <- lapply(SPECS, run_event_study)
names(es_results) <- names(SPECS)
for (nm in names(es_results)) cat(sprintf("%s: OK\n", nm))

colors <- c("#2c3e50", "#27ae60", "#e67e22", "#8e44ad")
plots_es <- lapply(seq_along(es_results), function(i) {
  nm <- names(es_results)[i]; d_es <- es_results[[nm]]; color <- colors[i]
  pre_max <- max(abs(d_es[et < -1]$estimate))
  ggplot(d_es, aes(et, estimate)) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
    geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.6) +
    geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.2, fill = color) +
    geom_line(color = color, linewidth = 1) + geom_point(color = color, size = 1.8) +
    annotate("text", x = -Inf, y = Inf, hjust = -0.05, vjust = 1.5,
             label = sprintf("Max |pre|=%.4f", pre_max), size = 3, color = color) +
    labs(title = nm, x = "Event time (anos)", y = "ATT (log area favelada)") +
    scale_x_continuous(breaks = -7:7)
})
p_es <- patchwork::wrap_plots(plots_es, ncol = 2) +
  patchwork::plot_annotation(title = "Event Study TWFE -- Sensibilidade a Qualidade dos Dados (MapBiomas Municipal)")
ggsave(file.path(RESULTS, "nb07_qualidade_event_study.png"), p_es, width = 13, height = 9, dpi = 150)

## 5. Teste joint de pre-tendencias (chi2) ------------------------------------------------
joint_pretrend_test <- function(d, lags = c(-7, 7)) {
  dd <- copy(d)
  dd[, EVT := pmin(pmax(EVENT_TIME, lags[1]), lags[2])]
  ctrl_disp <- intersect(CONTROLES, names(dd))
  fml <- as.formula(paste0("LOG_AREA_FAVELA ~ i(EVT, ref = -1) + ", paste(ctrl_disp, collapse = " + "),
                            " | COD_IBGE + ANO"))
  m <- feols(fml, data = dd, cluster = ~COD_IBGE)
  pre_names <- grep("^EVT::-[2-9]", names(coef(m)), value = TRUE)
  if (length(pre_names) == 0) return(c(W = NA, k = 0, pval = NA))
  coefs <- coef(m)[pre_names]
  cov <- vcov(m)[pre_names, pre_names]
  W <- as.numeric(t(coefs) %*% MASS::ginv(cov) %*% coefs)
  k <- length(pre_names)
  pval <- 1 - pchisq(W, df = k)
  c(W = round(W, 2), k = k, pval = round(pval, 3))
}

cat("=== Teste Joint de Pre-Tendencias (t = -7 a -2) ===\n")
cat("H0: todos os coeficientes pre-tratamento == 0\n\n")
res_joint_list <- list()
for (nm in names(SPECS)) {
  r <- joint_pretrend_test(SPECS[[nm]])
  sig <- if (!is.na(r["pval"]) && r["pval"] < 0.05) "*** REJEITA H0" else "n.s. (nao rejeita H0)"
  cat(sprintf("%-45s chi2(%d)=%.2f  p=%.3f  %s\n", nm, r["k"], r["W"], r["pval"], sig))
  res_joint_list[[nm]] <- data.table(
    Especificacao = nm,
    chi2          = r["W"],
    df_graus      = r["k"],
    pval          = r["pval"],
    resultado     = sig
  )
}
res_joint_chi2 <- rbindlist(res_joint_list)
fwrite(res_joint_chi2, file.path(RESULTS, "nb07_joint_pretrend_chi2.csv"))
cat("\nTeste joint salvo em nb07_joint_pretrend_chi2.csv\n")

## 6. Interpretacao dos resultados -----------------------------------------------------
cat(strrep("=", 65), "\n")
cat("CONCLUSAO -- Robustez de Qualidade de Dados (Municipal MapBiomas)\n")
cat(strrep("=", 65), "\n\n")
cat("Coeficientes TRATADO (nivel) por especificacao:\n")
for (nm in names(twfe_results)) {
  cat(sprintf("  %-45s %+.5f\n", nm, coef(twfe_results[[nm]])["TRATADO"]))
}

cat("\n07_robustez_qualidade_dados_municipal.R concluido.\n")
