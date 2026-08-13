# -----------------------------------------------------------------------------
# 09 — Intensidade do Tratamento Municipal (Dose-Resposta) (transcricao R de
#       Notebooks/09_Intensidade_Tratamento_Municipal.ipynb)
# -----------------------------------------------------------------------------
# Generaliza TRATADO binario para LOG_INTENSIDADE = log(1 + unidades
# habitacionais MCMV acumuladas por ano). Testa dose-resposta via TWFE
# continuo, comparacao por tercis de dose total, e event study interagido.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, fixest, ggplot2)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

COHORTS_EXCL <- c(2009, 2010)
CONTROLES    <- c("LOG_POP", "LOG_INV", "FAV_PRE_MB")
ET_MIN <- -7; ET_MAX <- 7
theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 1. Carregar painel e construir a dose acumulada -------------------------------------
df <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df[, COD_IBGE := as.integer(COD_IBGE)]
setorder(df, COD_IBGE, ANO)

df[, QT_UN_TOTAL := fifelse(is.na(QT_UN_TOTAL), 0, QT_UN_TOTAL)]
df[, N_EMP_TOTAL := fifelse(is.na(N_EMP_TOTAL), 0, N_EMP_TOTAL)]
df[, QT_UN_ANO := fifelse(is.na(QT_UN_ANO), 0, QT_UN_ANO)]
df[, QT_UN_ACUM := cumsum(QT_UN_ANO), by = COD_IBGE]
df[, LOG_INTENSIDADE := log1p(QT_UN_ACUM)]

df_ok <- df[!(COHORT %in% COHORTS_EXCL)]
cat(sprintf("Painel: %s obs | %d municipios\n", format(nrow(df_ok), big.mark=","), uniqueN(df_ok$COD_IBGE)))

cat("\nDistribuicao de LOG_INTENSIDADE (so TRATADO==1):\n")
print(summary(df_ok[TRATADO == 1]$LOG_INTENSIDADE))

dose_final <- df_ok[ANO == 2022]
dose_final <- unique(dose_final, by = "COD_IBGE")
dose_final <- dose_final[TRATADO_EVER == 1]
cat("\nDistribuicao de QT_UN_TOTAL entre municipios tratados (dose final, 2022):\n")
print(summary(dose_final$QT_UN_TOTAL))

## 2. Tercis de dose total (para comparacao binaria por grupo) ---------------------------
dose_total <- unique(df_ok[, .(COD_IBGE, QT_UN_TOTAL)])
tratados_dose <- dose_total[QT_UN_TOTAL > 0]$QT_UN_TOTAL
tercis <- quantile(tratados_dose, probs = c(1/3, 2/3))
cat(sprintf("\nTercis de QT_UN_TOTAL (so tratados): %.0f | %.0f\n", tercis[1], tercis[2]))

classifica_dose <- function(qt) {
  fcase(qt == 0, "Controle", qt <= tercis[1], "Baixa intensidade",
        qt <= tercis[2], "Media intensidade", default = "Alta intensidade")
}
dose_grupo <- dose_total[, .(COD_IBGE, GRUPO_INTENSIDADE = classifica_dose(QT_UN_TOTAL))]
df_ok <- merge(df_ok, dose_grupo, by = "COD_IBGE")

cat("\nMunicipios por grupo de intensidade:\n")
print(unique(df_ok, by = "COD_IBGE")[, .N, by = GRUPO_INTENSIDADE])

## 3. Modelo A — Dose-resposta continua --------------------------------------------------
run_twfe_intensidade <- function(d, regressor) {
  ctrl_disp <- intersect(CONTROLES, names(d))
  d_fit <- copy(d[!is.na(LOG_AREA_FAVELA)])
  for (c_ in ctrl_disp) d_fit[is.na(get(c_)), (c_) := median(d_fit[[c_]], na.rm = TRUE)]
  fml <- as.formula(paste0("LOG_AREA_FAVELA ~ ", regressor, " + ", paste(ctrl_disp, collapse = " + "),
                            " | COD_IBGE + ANO"))
  feols(fml, data = d_fit, cluster = ~COD_IBGE)
}

mod_binario <- run_twfe_intensidade(df_ok, "TRATADO")
mod_dose    <- run_twfe_intensidade(df_ok, "LOG_INTENSIDADE")

cat("\n=== Comparacao: TRATADO binario vs. LOG_INTENSIDADE continua ===\n\n")
for (lst in list(list("TRATADO (binario)", mod_binario, "TRATADO"),
                  list("LOG_INTENSIDADE (continua)", mod_dose, "LOG_INTENSIDADE"))) {
  nome <- lst[[1]]; m <- lst[[2]]; var <- lst[[3]]
  c_ <- coef(m)[var]; se_ <- se(m)[var]; p_ <- fixest::pvalue(m)[var]
  sig <- fcase(p_ < 0.01, "***", p_ < 0.05, "**", p_ < 0.10, "*", default = "")
  cat(sprintf("%-30s coef=%+.5f SE=%.5f p=%.4f %s\n", nome, c_, se_, p_, sig))
}

dose_dbl <- coef(mod_dose)["LOG_INTENSIDADE"] * log(2)
cat(sprintf("\nInterpretacao do coef. de LOG_INTENSIDADE: aumento de 100%% na dose acumulada\n"))
cat(sprintf("(ex.: dobrar de 500 para 1000) esta associado a uma variacao de %.4f em log area favelada.\n", dose_dbl))

## 4. Modelo B — Comparacao por grupo de intensidade (tercis) -----------------------------
rows_grupo <- list()
for (grupo in c("Baixa intensidade", "Media intensidade", "Alta intensidade")) {
  sub <- df_ok[GRUPO_INTENSIDADE %in% c(grupo, "Controle")]
  mod_g <- run_twfe_intensidade(sub, "TRATADO")
  c_ <- coef(mod_g)["TRATADO"]; se_ <- se(mod_g)["TRATADO"]; p_ <- fixest::pvalue(mod_g)["TRATADO"]
  n_mun <- uniqueN(sub[GRUPO_INTENSIDADE == grupo]$COD_IBGE)
  rows_grupo[[length(rows_grupo) + 1]] <- data.table(Grupo = grupo, `N municipios` = n_mun,
                                                       ATT = c_, SE = se_, p = p_)
  cat(sprintf("%-20s (N=%3d municipios vs. controles): ATT=%+.5f SE=%.5f p=%.4f\n",
              grupo, n_mun, c_, se_, p_))
}
df_grupo <- rbindlist(rows_grupo)
df_grupo[, sig := fcase(p < 0.01, "***", p < 0.05, "**", p < 0.10, "*", default = "")]
fwrite(df_grupo, file.path(RESULTS, "nb09_att_por_grupo_intensidade.csv"))

p_grupo <- ggplot(df_grupo, aes(x = Grupo, y = ATT, fill = Grupo)) +
  geom_col(alpha = 0.85, color = "grey") +
  geom_errorbar(aes(ymin = ATT - 1.96 * SE, ymax = ATT + 1.96 * SE), width = 0.15) +
  geom_hline(yintercept = 0, color = "black", linewidth = 1) +
  geom_text(aes(label = sig, y = ATT + 0.005), color = "darkred", size = 5) +
  scale_fill_manual(values = c("Baixa intensidade" = "#fdae61", "Media intensidade" = "#f46d43",
                                "Alta intensidade" = "#a50026")) +
  labs(y = "ATT (log area favelada)", x = NULL,
       title = "ATT por Grupo de Intensidade (tercis de QT_UN_TOTAL) vs. Controle") +
  guides(fill = "none")
ggsave(file.path(RESULTS, "nb09_att_por_grupo.png"), p_grupo, width = 8, height = 4.5, dpi = 150)

## 5. Modelo C — Event study ponderado pela dose final --------------------------------------
df_ok[, LOG_DOSE_TOTAL := log1p(QT_UN_TOTAL)]
mean_dose_trat <- mean(df_ok[TRATADO_EVER == 1]$LOG_DOSE_TOTAL)
df_ok[, LOG_DOSE_TOTAL_DM := LOG_DOSE_TOTAL - mean_dose_trat]

d_ev <- df_ok[!is.na(LOG_AREA_FAVELA)]
d_ev[, et := pmin(pmax(EVENT_TIME, ET_MIN), ET_MAX)]
event_vals <- setdiff(ET_MIN:ET_MAX, -1)

for (v in event_vals) {
  col <- if (v >= 0) paste0("et_p", v) else paste0("et_m", -v)
  d_ev[[col]] <- as.integer(d_ev$et == v & d_ev$TRATADO_EVER == 1)
  col_dose <- paste0(col, "_dose")
  d_ev[[col_dose]] <- d_ev[[col]] * d_ev$LOG_DOSE_TOTAL_DM
}
et_cols <- sapply(event_vals, function(v) if (v >= 0) paste0("et_p", v) else paste0("et_m", -v))
et_dose_cols <- paste0(et_cols, "_dose")

ctrl_disp <- intersect(CONTROLES, names(d_ev))
for (c_ in ctrl_disp) d_ev[is.na(get(c_)), (c_) := median(d_ev[[c_]], na.rm = TRUE)]

fml <- as.formula(paste0("LOG_AREA_FAVELA ~ ", paste(c(et_cols, et_dose_cols, ctrl_disp), collapse = " + "),
                          " | COD_IBGE + ANO"))
mod_dose_es <- feols(fml, data = d_ev, cluster = ~COD_IBGE)

records <- lapply(ET_MIN:ET_MAX, function(v) {
  col <- if (v >= 0) paste0("et_p", v) else paste0("et_m", -v)
  col_dose <- paste0(col, "_dose")
  base_ <- if (v != -1 && col %in% names(coef(mod_dose_es))) coef(mod_dose_es)[col] else 0
  inter_ <- if (v != -1 && col_dose %in% names(coef(mod_dose_es))) coef(mod_dose_es)[col_dose] else 0
  data.table(et = v, coef_base = base_, coef_dose_interact = inter_)
})
df_dose_es <- rbindlist(records)
cat("\n=== Event study: efeito base (dose media) e interacao com dose (demeaned) ===\n")
print(df_dose_es)
fwrite(df_dose_es, file.path(RESULTS, "nb09_event_study_dose.csv"))

p_dose_es <- ggplot(df_dose_es, aes(x = et)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.6) +
  geom_line(aes(y = coef_base, color = "Efeito na dose media")) +
  geom_point(aes(y = coef_base, color = "Efeito na dose media")) +
  geom_line(aes(y = coef_dose_interact, color = "Interacao com log(dose)"), linetype = "dashed") +
  geom_point(aes(y = coef_dose_interact, color = "Interacao com log(dose)"), shape = 15) +
  scale_color_manual(values = c("Efeito na dose media" = "steelblue", "Interacao com log(dose)" = "darkorange")) +
  scale_x_continuous(breaks = ET_MIN:ET_MAX) +
  labs(x = "Event time (anos)", y = "Coeficiente", color = NULL,
       title = "Event Study: Efeito Base vs. Interacao com Intensidade (dose total)")
ggsave(file.path(RESULTS, "nb09_event_study_dose.png"), p_dose_es, width = 10, height = 5, dpi = 150)

cat("\nSe a interacao for positiva e crescente: municipios de maior intensidade tem efeito\n")
cat("proporcionalmente maior -- dose-resposta positiva.\n")

## 5b. Dose-resposta semiparametrica: spline natural na dose acumulada -----------------
# Alternativa a tercis discretos: ajuste continuo com retornos decrescentes via ns().
# O spline natural (ns, df=4) captura curvatura sem impor forma funcional e reduz
# sensibilidade ao ruido amostral em grupos pequenos.
library(splines)
df_sp <- as.data.frame(df_ok[!is.na(LOG_AREA_FAVELA)])
ns_fit  <- ns(df_sp$QT_UN_ACUM, df = 4)
ns_cols <- paste0("sp_", 1:4)
for (j in 1:4) df_sp[[ns_cols[j]]] <- ns_fit[, j]

fml_sp <- as.formula(paste0(
  "LOG_AREA_FAVELA ~ sp_1 + sp_2 + sp_3 + sp_4 + LOG_POP + LOG_INV + FAV_PRE_MB | COD_IBGE + ANO"
))
mod_spline <- feols(fml_sp, data = df_sp, cluster = ~COD_IBGE)
cat("\n=== Spline dose-resposta (splines::ns, df=4, TWFE) ===\n")
cat(sprintf("N obs: %d\n", nrow(df_sp)))
b_sp <- coef(mod_spline)[ns_cols]
cat("Coeficientes dos termos do spline:\n")
print(round(b_sp, 6))

dose_grid <- data.table(
  QT_UN_ACUM = seq(0, quantile(df_sp$QT_UN_ACUM, 0.99, na.rm = TRUE), length.out = 300)
)
ns_pred <- predict(ns_fit, dose_grid$QT_UN_ACUM)
for (j in 1:4) dose_grid[[ns_cols[j]]] <- ns_pred[, j]
dose_grid[, efeito_parcial := as.numeric(as.matrix(dose_grid[, ..ns_cols]) %*% b_sp)]
fwrite(dose_grid[, .(QT_UN_ACUM, efeito_parcial)], file.path(RESULTS, "nb09_spline_dose_resposta.csv"))

p_spline <- ggplot(dose_grid, aes(QT_UN_ACUM, efeito_parcial)) +
  geom_line(color = "#1a6bb0", linewidth = 1.2) +
  geom_vline(xintercept = tercis, linetype = "dashed", color = "gray50", linewidth = 0.7) +
  annotate("text", x = tercis[1], y = max(dose_grid$efeito_parcial) * 0.95,
           label = "T1|T2", hjust = -0.15, size = 3.5, color = "gray40") +
  annotate("text", x = tercis[2], y = max(dose_grid$efeito_parcial) * 0.95,
           label = "T2|T3", hjust = -0.15, size = 3.5, color = "gray40") +
  labs(x = "Unidades hab. acumuladas (QT_UN_ACUM)",
       y = "Efeito parcial estimado (log area favelada)",
       title = "Dose-Resposta Semiparametrica: Spline Natural (df=4, TWFE)") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank())
ggsave(file.path(RESULTS, "nb09_spline_dose_resposta.png"), p_spline, width = 10, height = 5, dpi = 150)
cat("Curva spline salva em nb09_spline_dose_resposta.{csv,png}\n")

## 5c. Sensibilidade do spline: comparacao entre df=3, df=4, df=5 -----------------------
# Verifica se a regiao marginalmente negativa (100-600 unid.) e artefato da
# escolha de df ou sinal real de nao-monotonicidade.
cat("\n=== Sensibilidade do spline: df = 3, 4, 5 ===\n")
spline_comp_rows <- list()
dose_range <- seq(0, quantile(df_sp$QT_UN_ACUM, 0.99, na.rm = TRUE), length.out = 300)

for (df_sp_deg in c(3L, 4L, 5L)) {
  ns_fit_k  <- ns(df_sp$QT_UN_ACUM, df = df_sp_deg)
  ns_cols_k <- paste0("sp_", seq_len(df_sp_deg))
  df_sp_k   <- df_sp
  for (j in seq_len(df_sp_deg)) df_sp_k[[ns_cols_k[j]]] <- ns_fit_k[, j]

  fml_k     <- as.formula(paste0(
    "LOG_AREA_FAVELA ~ ", paste(ns_cols_k, collapse = " + "),
    " + LOG_POP + LOG_INV + FAV_PRE_MB | COD_IBGE + ANO"
  ))
  mod_k     <- feols(fml_k, data = df_sp_k, cluster = ~COD_IBGE)
  b_k       <- coef(mod_k)[ns_cols_k]

  ns_pred_k <- predict(ns_fit_k, dose_range)
  ef_k      <- as.numeric(as.matrix(as.data.frame(ns_pred_k)) %*% b_k)

  n_neg_k   <- sum(ef_k < 0, na.rm = TRUE)
  min_neg_k <- min(ef_k, na.rm = TRUE)
  max_ef_k  <- max(ef_k, na.rm = TRUE)
  cat(sprintf("  df=%d: pontos negativos=%d  min=%.4f  max=%.4f\n",
              df_sp_deg, n_neg_k, min_neg_k, max_ef_k))

  spline_comp_rows[[as.character(df_sp_deg)]] <- data.table(
    df_graus = df_sp_deg, QT_UN_ACUM = dose_range, efeito_parcial = ef_k
  )
}

df_spline_comp <- rbindlist(spline_comp_rows)
df_spline_comp[, df_graus := factor(df_graus, labels = paste0("df=", c(3,4,5)))]
fwrite(df_spline_comp, file.path(RESULTS, "nb09_spline_sensibilidade.csv"))

p_sens <- ggplot(df_spline_comp, aes(QT_UN_ACUM, efeito_parcial, color = df_graus, linetype = df_graus)) +
  geom_hline(yintercept = 0, color = "gray40", linewidth = 0.5) +
  geom_line(linewidth = 1) +
  geom_vline(xintercept = tercis, linetype = "dotted", color = "gray60", linewidth = 0.6) +
  scale_color_manual(values = c("df=3" = "#e41a1c", "df=4" = "#377eb8", "df=5" = "#4daf4a")) +
  scale_linetype_manual(values = c("df=3" = "dashed", "df=4" = "solid", "df=5" = "dotted")) +
  labs(x = "Unidades hab. acumuladas (QT_UN_ACUM)",
       y = "Efeito parcial (log area favelada)",
       color = "Graus de liberdade", linetype = "Graus de liberdade",
       title = "Sensibilidade do Spline Natural: df = 3, 4 e 5") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")
ggsave(file.path(RESULTS, "nb09_spline_sensibilidade.png"), p_sens, width = 10, height = 5, dpi = 150)
cat("Sensibilidade do spline salva em nb09_spline_sensibilidade.{csv,png}\n")

## 6. Tabela comparativa final ------------------------------------------------------------
rows <- list(
  data.table(Especificacao = "TRATADO binario (NB02)", Coef = coef(mod_binario)["TRATADO"],
             SE = se(mod_binario)["TRATADO"], p = fixest::pvalue(mod_binario)["TRATADO"],
             Interpretacao = "Efeito medio de receber MCMV (qualquer intensidade)"),
  data.table(Especificacao = "LOG_INTENSIDADE continua", Coef = coef(mod_dose)["LOG_INTENSIDADE"],
             SE = se(mod_dose)["LOG_INTENSIDADE"], p = fixest::pvalue(mod_dose)["LOG_INTENSIDADE"],
             Interpretacao = "Elasticidade a dose acumulada (log unidades)")
)
for (i in seq_len(nrow(df_grupo))) {
  r <- df_grupo[i]
  rows[[length(rows) + 1]] <- data.table(
    Especificacao = sprintf("TRATADO, %s", tolower(r$Grupo)), Coef = r$ATT, SE = r$SE, p = r$p,
    Interpretacao = "ATT binario restrito a esse grupo de dose")
}
df_final <- rbindlist(rows)
df_final[, sig := fcase(p < 0.01, "***", p < 0.05, "**", p < 0.10, "*", default = "")]

cat(strrep("=", 90), "\n")
cat("TABELA -- Binario vs. Intensidade: ATT do MCMV sobre LOG_AREA_FAVELA\n")
cat(strrep("=", 90), "\n")
print(df_final)
fwrite(df_final, file.path(RESULTS, "nb09_tabela_intensidade.csv"))

tex_lines <- c("\\begin{tabular}{lccc}", "\\toprule",
               "Especifica\\c{c}\\~ao & Coef. & SE & $p$ \\\\", "\\midrule")
for (i in seq_len(nrow(df_final))) {
  r <- df_final[i]
  nome <- gsub("_", "\\\\_", r$Especificacao)
  tex_lines <- c(tex_lines, sprintf("%s & %.4f%s & (%.4f) & %.3f \\\\", nome, r$Coef, r$sig, r$SE, r$p))
}
tex_lines <- c(tex_lines, "\\bottomrule", "\\end{tabular}")
writeLines(tex_lines, file.path(RESULTS, "nb09_tabela_intensidade.tex"))

cat("\n09_intensidade_tratamento_municipal.R concluido.\n")
