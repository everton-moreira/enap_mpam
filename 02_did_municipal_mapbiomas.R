# -----------------------------------------------------------------------------
# 02 — DiD Municipal MapBiomas (transcrição R de Notebooks/02_DiD_Municipal_
#       MapBiomas_Corrigido.ipynb)
# -----------------------------------------------------------------------------
# Outcome: LOG_AREA_FAVELA = log(1 + area_favela_km2), MapBiomas Collection 9.
# Excluidas coortes 2009-2010 (sem pre-periodo valido). Controle notyettreated.
#
# Diferenca de design em relacao ao notebook Python: TWFE/Sun-Abraham/BJS/
# CS2020/HonestDiD sao computados nativamente em R (pacotes `fixest`, `did`,
# `didimputation`, `HonestDiD`), em vez de ler resultados pre-calculados de
# `dados-professor/` — esses pacotes funcionam sem workaround em R, diferente
# dos equivalentes Python (csdid com bug NumPy>=2.0, sem pacote nativo para
# HonestDiD/ETWFE). Ver quality_reports/plans/2026-06-16_transcricao-notebooks-
# py-para-r.md.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, fixest, did, didimputation, HonestDiD, ggplot2, broom, scales, patchwork)

set.seed(42)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

COR_TWFE <- "#2166ac"; COR_SA <- "#d73027"; COR_BJS <- "#1a9641"
COR_CS   <- "#e69f00"; COR_HD <- "#7b2d8b"

COHORTS_EXCL <- c(2009, 2010)

theme_set(theme_minimal(base_family = "serif") +
            theme(panel.grid.minor = element_blank()))

## 1. Carrega painel corrigido --------------------------------------------------
df <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df[, COD_IBGE := as.integer(COD_IBGE)]

cat(sprintf("Painel bruto: %s obs | %d municipios\n",
            format(nrow(df), big.mark = ","), uniqueN(df$COD_IBGE)))
cat(sprintf("Anos: %d - %d\n", min(df$ANO), max(df$ANO)))

n_mun_antes <- uniqueN(df$COD_IBGE); n_obs_antes <- nrow(df)
df <- df[!(COHORT %in% COHORTS_EXCL)]
cat(sprintf("=== Painel Corrigido (excl. coortes 2009-2010) ===\n"))
cat(sprintf("  Obs:        %s -> %s\n", format(n_obs_antes, big.mark=","), format(nrow(df), big.mark=",")))
cat(sprintf("  Municipios: %d -> %d\n", n_mun_antes, uniqueN(df$COD_IBGE)))
cat(sprintf("  Tratados:   %d\n", uniqueN(df[COHORT != 9999]$COD_IBGE)))
cat(sprintf("  Nunca-trat: %d\n", uniqueN(df[COHORT == 9999]$COD_IBGE)))

## Outcome + controles -----------------------------------------------------------
df[, LOG_Y := log1p(AREA_FAVELA_KM2)]
stopifnot(all(abs(df$LOG_Y - df$LOG_AREA_FAVELA) < 1e-6 | is.na(df$LOG_AREA_FAVELA)))

CONTROLES <- c("LOG_POP", "LOG_INV", "FAV_PRE_MB")
for (c_ in CONTROLES) {
  if (!c_ %in% names(df)) df[[c_]] <- NA_real_
  med <- median(df[[c_]], na.rm = TRUE)
  df[is.na(get(c_)), (c_) := med]
}

df[, GVAR := ifelse(COHORT == 9999, 0L, as.integer(COHORT))]
cat(sprintf("Outcome LOG_Y validado. Media: %.4f | Missing: %d\n",
            mean(df$LOG_Y, na.rm = TRUE), sum(is.na(df$LOG_Y))))

## 2. Estatisticas descritivas ---------------------------------------------------
cohorts_plot <- df[COHORT != 9999, .N, by = .(COD_IBGE, COHORT)][, .N, by = COHORT][order(COHORT)]
p_cohorts <- ggplot(cohorts_plot, aes(x = COHORT, y = N)) +
  geom_col(fill = "steelblue", color = "white") +
  labs(title = NULL, x = "Ano do Primeiro Contrato", y = "N de Municipios")

serie_trat <- df[, .(media = mean(AREA_FAVELA_KM2)), by = .(ANO, TRATADO_EVER)]
serie_trat[, grupo := ifelse(TRATADO_EVER == 1, "Tratados (MCMV)", "Nunca tratados")]
p_serie <- ggplot(serie_trat, aes(x = ANO, y = media, color = grupo)) +
  geom_line() + geom_point() +
  labs(x = "Ano", y = "km2", color = NULL)

p_desc <- patchwork::wrap_plots(p_cohorts, p_serie, ncol = 2)
ggsave(file.path(RESULTS, "nb02_descritivos.png"), p_desc, width = 14, height = 4, dpi = 150)

# Balance 2010
df_base <- df[ANO == 2010]
cols_bal <- c("AREA_FAVELA_KM2", "LOG_Y", "LOG_POP")
bal_rows <- lapply(cols_bal, function(c_) {
  trat <- df_base[TRATADO_EVER == 1][[c_]]
  ctrl <- df_base[TRATADO_EVER == 0][[c_]]
  tt <- t.test(trat, ctrl)
  data.table(variavel = c_, Controle = mean(ctrl, na.rm = TRUE), Tratado = mean(trat, na.rm = TRUE),
             Diferenca = mean(trat, na.rm = TRUE) - mean(ctrl, na.rm = TRUE), p_valor = tt$p.value)
})
bal <- rbindlist(bal_rows)
cat("=== Balance 2010 (painel corrigido) ===\n"); print(bal)
fwrite(bal, file.path(RESULTS, "nb02_balance_2010.csv"))

## 3. TWFE — Event Study ----------------------------------------------------------
df[, EVT := ifelse(GVAR > 0, ANO - GVAR, NA_integer_)]
df[!is.na(EVT) & EVT < -7L, EVT := -7L]
df[!is.na(EVT) & EVT >  7L, EVT :=  7L]

m_twfe <- feols(LOG_Y ~ i(EVT, ref = -1) + LOG_POP + LOG_INV | COD_IBGE + ANO,
                data = df, cluster = ~COD_IBGE)

df_twfe <- as.data.table(broom::tidy(m_twfe, conf.int = TRUE))
df_twfe <- df_twfe[grepl("^EVT::", term)]
df_twfe[, evt := as.integer(gsub("EVT::", "", term))]
setnames(df_twfe, c("estimate", "std.error", "p.value", "conf.low", "conf.high"),
         c("estimate", "std_error", "p_value", "ci_low", "ci_high"))
cat("=== TWFE event study (painel corrigido, excl. 2009-10) ===\n")
print(df_twfe[, .(term, estimate, std_error, p_value)])
fwrite(df_twfe, file.path(RESULTS, "nb02_twfe_coef.csv"))

plot_event_study <- function(d, color, title) {
  ggplot(d, aes(x = evt, y = estimate)) +
    geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
    geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.5) +
    geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.15, fill = color) +
    geom_line(color = color, linewidth = 1) + geom_point(color = color, size = 2) +
    labs(title = title, x = "Tempo relativo ao primeiro contrato MCMV",
         y = "ATT (log area favelada)")
}

p_twfe <- plot_event_study(df_twfe, COR_TWFE,
                            "TWFE Event Study — Log Area Favelada Municipal (MapBiomas)")
ggsave(file.path(RESULTS, "nb02_twfe_event_study.png"), p_twfe, width = 10, height = 4, dpi = 150)

## 4. Sun-Abraham (2021) -----------------------------------------------------------
df[, GVAR_SUNAB := ifelse(GVAR == 0L, 10000L, GVAR)]
m_sa <- feols(LOG_Y ~ sunab(GVAR_SUNAB, ANO) + LOG_POP + LOG_INV | COD_IBGE + ANO,
              data = df, cluster = ~COD_IBGE)
df_sa <- as.data.table(broom::tidy(m_sa, conf.int = TRUE))
df_sa <- df_sa[grepl("::", term)]
df_sa[, evt := as.integer(gsub(".*::", "", term))]
setnames(df_sa, c("estimate", "std.error", "p.value", "conf.low", "conf.high"),
         c("estimate", "std_error", "p_value", "ci_low", "ci_high"))
df_sa <- df_sa[evt >= -7 & evt <= 7]
cat("=== Sun-Abraham (2021) — ATT por event time ===\n")
print(df_sa[, .(evt, estimate, std_error, p_value)])
fwrite(df_sa, file.path(RESULTS, "nb02_sun_abraham.csv"))

## 5. Borusyak-Jaravel-Spiess (2024) — didimputation ------------------------------
df[, FIRST_TREAT := ifelse(GVAR == 0L, NA_integer_, GVAR)]
bjs_raw <- tryCatch(
  did_imputation(data = as.data.frame(df), yname = "LOG_Y", gname = "FIRST_TREAT",
                 tname = "ANO", idname = "COD_IBGE", horizon = TRUE, pretrends = -7L:-1L),
  error = function(e) { cat("BJS erro:", conditionMessage(e), "\n"); NULL }
)
if (!is.null(bjs_raw)) {
  df_bjs <- as.data.table(bjs_raw)
  df_bjs[, evt := as.numeric(term)]
  setnames(df_bjs, c("estimate", "std.error", "conf.low", "conf.high"),
           c("estimate", "std_error", "ci_low", "ci_high"), skip_absent = TRUE)
  df_bjs <- df_bjs[!is.na(evt) & evt >= -7 & evt <= 7]
  cat("=== BJS (2024) — ATT por event time ===\n")
  print(df_bjs[, .(evt, estimate, std_error)])
  fwrite(df_bjs, file.path(RESULTS, "nb02_bjs.csv"))
} else {
  df_bjs <- data.table()
}

## 6. Callaway-Sant'Anna (2021) — did::att_gt, notyettreated -----------------------
df_cs <- df[, .(COD_IBGE, ANO, GVAR, LOG_Y, LOG_POP, LOG_INV)]
df_cs <- df_cs[!is.na(LOG_Y)]
cat(sprintf("Painel CS2020: %s obs | %d municipios\n",
            format(nrow(df_cs), big.mark = ","), uniqueN(df_cs$COD_IBGE)))

cs_att <- att_gt(
  yname = "LOG_Y", tname = "ANO", idname = "COD_IBGE", gname = "GVAR",
  xformla = ~ LOG_POP + LOG_INV, data = as.data.frame(df_cs),
  control_group = "notyettreated", est_method = "dr",
  bstrap = TRUE, biters = 500, clustervars = "COD_IBGE",
  panel = TRUE, allow_unbalanced_panel = TRUE
)
cs_agg <- aggte(cs_att, type = "dynamic", min_e = -7L, max_e = 7L, na.rm = TRUE)

df_cs2020 <- data.table(
  evt = cs_agg$egt, estimate = cs_agg$att.egt, std_error = cs_agg$se.egt
)
df_cs2020[, ci_low := estimate - 1.96 * std_error]
df_cs2020[, ci_high := estimate + 1.96 * std_error]

att_cs2020 <- cs_agg$overall.att
se_cs2020  <- cs_agg$overall.se
p_cs2020   <- 2 * pnorm(-abs(att_cs2020 / se_cs2020))
cat(sprintf("\nCS2020 ATT medio (pos-tratamento): %.4f  SE=%.4f  p=%.4f\n",
            att_cs2020, se_cs2020, p_cs2020))

p_cs <- ggplot(df_cs2020, aes(x = evt, y = estimate)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.5) +
  geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.2, fill = COR_CS) +
  geom_line(color = COR_CS, linewidth = 1) + geom_point(color = COR_CS, size = 2) +
  labs(title = "Callaway & Sant'Anna (2020) — MapBiomas Municipal (notyettreated)",
       x = "Tempo relativo ao primeiro contrato MCMV (anos)", y = "ATT (log area favelada)")
ggsave(file.path(RESULTS, "nb02_cs2020_event_study.png"), p_cs, width = 10, height = 5, dpi = 150)
fwrite(df_cs2020, file.path(RESULTS, "nb02_cs2020_coef.csv"))

## 7. HonestDiD — Rambachan-Roth (2023) --------------------------------------------
betahat <- df_cs2020$estimate
sigma   <- diag(df_cs2020$std_error^2)
n_pre   <- sum(df_cs2020$evt < 0)
n_post  <- sum(df_cs2020$evt >= 0)
cat(sprintf("HonestDiD — pre-periodos: %d | pos-periodos: %d\n", n_pre, n_post))

hd <- HonestDiD::createSensitivityResults_relativeMagnitudes(
  betahat = betahat, sigma = sigma,
  numPrePeriods = n_pre, numPostPeriods = n_post,
  Mbarvec = seq(0, 2, by = 0.25)
)
df_hd <- as.data.table(hd)
fwrite(df_hd, file.path(RESULTS, "nb02_honestdid.csv"))

breakdown <- suppressWarnings(min(df_hd[lb < 0]$Mbar))
cat(sprintf("Breakdown point M_bar ~ %.2f\n", breakdown))
cat(sprintf("  -> Efeito positivo robusto a violacoes de paralelismo de at%% %.0f%% da variacao nos leads\n",
            breakdown * 100))

p_hd <- ggplot(df_hd, aes(x = Mbar)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_ribbon(aes(ymin = lb, ymax = ub), alpha = 0.3, fill = COR_HD) +
  geom_line(aes(y = lb), color = COR_HD, linewidth = 1) +
  geom_line(aes(y = ub), color = COR_HD, linewidth = 1) +
  geom_vline(xintercept = breakdown, color = "red", linetype = "dashed", alpha = 0.7) +
  labs(title = "HonestDiD — ATT Municipal (MapBiomas, excl. 2009-10)",
       x = expression(bar(M) ~ "(tolerancia a violacao de paralelismo)"),
       y = "Intervalo robusto para ATT")
ggsave(file.path(RESULTS, "nb02_honestdid_bounds.png"), p_hd, width = 7, height = 5, dpi = 150)

## 8. Figura consolidada — Event Study todos os estimadores ------------------------
specs_list <- list(
  TWFE = list(d = df_twfe, color = COR_TWFE),
  `Sun-Abraham` = list(d = df_sa, color = COR_SA),
  `Callaway-Sant'Anna` = list(d = df_cs2020, color = COR_CS)
)
if (nrow(df_bjs) > 0) specs_list[["BJS"]] <- list(d = df_bjs, color = COR_BJS)

plots_all <- lapply(names(specs_list), function(nm) {
  sp <- specs_list[[nm]]
  plot_event_study(sp$d, sp$color, nm)
})
p_all <- patchwork::wrap_plots(plots_all, ncol = 2) +
  patchwork::plot_annotation(title = "Event Study — Log Area Favelada Municipal (MapBiomas)")
ggsave(file.path(RESULTS, "nb02_todos_estimadores.png"), p_all, width = 14, height = 9, dpi = 150)

## 9. Tabela de resultados — ATT(t=0,+3,+7) + pre-tendencia --------------------------
get_att <- function(d, t) {
  row <- d[evt == t]
  if (nrow(row) == 0) return(c(NA, NA))
  c(row$estimate[1], row$std_error[1])
}
pretrend_ok <- function(d) {
  pre <- d[evt < 0]
  if (nrow(pre) == 0) return("-")
  any_sig <- any(abs(pre$estimate / pre$std_error) > 1.96, na.rm = TRUE)
  if (any_sig) "violada" else "limpa"
}

tabela <- data.table(
  Estimador = c("TWFE (excl. 2009-10)", "Sun-Abraham", "Callaway-Sant'Anna (NYT)")
)
specs_tab <- list(df_twfe, df_sa, df_cs2020)
if (nrow(df_bjs) > 0) { specs_tab <- c(specs_tab, list(df_bjs)); tabela <- rbind(tabela, data.table(Estimador = "Borusyak-Jaravel-Spiess")) }

tabela[, `ATT(t=0)`  := sapply(specs_tab, function(d) sprintf("%.4f", get_att(d, 0)[1]))]
tabela[, `ATT(t=+3)` := sapply(specs_tab, function(d) sprintf("%.4f", get_att(d, 3)[1]))]
tabela[, `ATT(t=+7)` := sapply(specs_tab, function(d) sprintf("%.4f", get_att(d, 7)[1]))]
tabela[, `Pre-tendencia` := sapply(specs_tab, pretrend_ok)]

cat("=== Tabela 2 (replicada) — ATT Municipal (log area favelada, MapBiomas) ===\n")
print(tabela)
fwrite(tabela, file.path(RESULTS, "nb02_tabela_att_municipal.csv"))

cat("\n02_did_municipal_mapbiomas.R concluido.\n")
