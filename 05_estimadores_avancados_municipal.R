# -----------------------------------------------------------------------------
# 05 — Estimadores Avancados Municipal (MapBiomas) (transcricao R de
#       Notebooks/05_Estimadores_Avancados_Municipal.ipynb)
# -----------------------------------------------------------------------------
# Complementa o 02 com estimadores robustos a heterogeneidade de efeitos por
# coorte: CS2020 (did), Gardner DID2S/BJS (didimputation), Wooldridge ETWFE
# (etwfe), LASSO post-double-selection (glmnet), teste placebo em t=-2.
# Script standalone — recomputa o que precisa em vez de depender do 02.
# -----------------------------------------------------------------------------

pacman::p_load(data.table, fixest, did, didimputation, etwfe, glmnet, ggplot2, scales)

set.seed(42)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)

COHORTS_EXCL <- c(2009, 2010)
ET_MIN <- -8; ET_MAX <- 6

theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 1. Carregar painel municipal MapBiomas --------------------------------------------
df_full <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df_full[, COD_IBGE := as.integer(COD_IBGE)]

df <- df_full[!(COHORT %in% COHORTS_EXCL)]
df[, GVAR := ifelse(COHORT == 9999, 0L, as.integer(COHORT))]

cat(sprintf("Painel completo : %s obs | %d municipios\n",
            format(nrow(df_full), big.mark = ","), uniqueN(df_full$COD_IBGE)))
cat(sprintf("Excl. coortes %s: %s obs | %d municipios\n",
            paste(COHORTS_EXCL, collapse = ","), format(nrow(df), big.mark = ","), uniqueN(df$COD_IBGE)))
cat(sprintf("Coortes (GVAR): %s\n", paste(sort(unique(df$GVAR)), collapse = ", ")))

## 2. Callaway & Sant'Anna (2020) — did::att_gt -------------------------------------
df_cs <- df[, .(COD_IBGE, ANO, GVAR, LOG_AREA_FAVELA)]
df_cs <- df_cs[!is.na(LOG_AREA_FAVELA)]
cat(sprintf("Painel csdid: %s obs | %s municipios\n",
            format(nrow(df_cs), big.mark = ","), format(uniqueN(df_cs$COD_IBGE), big.mark = ",")))

cs_model <- att_gt(
  yname = "LOG_AREA_FAVELA", tname = "ANO", idname = "COD_IBGE", gname = "GVAR",
  data = as.data.frame(df_cs), control_group = "notyettreated", est_method = "dr",
  bstrap = FALSE, panel = TRUE
)
cat(sprintf("\nATT(g,t) estimados: %d\n", length(cs_model$att)))

agg_dyn <- aggte(cs_model, type = "dynamic", na.rm = TRUE)
df_cs2020 <- data.table(event_time = agg_dyn$egt, att_agg = agg_dyn$att.egt, se_agg = agg_dyn$se.egt)
df_cs2020[, ci_low := att_agg - 1.96 * se_agg]
df_cs2020[, ci_high := att_agg + 1.96 * se_agg]

att_cs2020 <- agg_dyn$overall.att
se_cs2020  <- agg_dyn$overall.se
p_cs2020   <- 2 * pnorm(-abs(att_cs2020 / se_cs2020))
cat(sprintf("\nCS2020 ATT medio (pos-tratamento): %.4f  SE=%.4f  p=%.4f\n", att_cs2020, se_cs2020, p_cs2020))

p_cs <- ggplot(df_cs2020, aes(event_time, att_agg)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.5) +
  geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.2, fill = "#e69f00") +
  geom_line(color = "#e69f00", linewidth = 1) + geom_point(color = "#e69f00", size = 2) +
  scale_x_continuous(breaks = scales::breaks_width(1)) +
  labs(x = "Tempo relativo ao primeiro contrato MCMV (anos)", y = "ATT (log area favelada)",
       title = "Callaway & Sant'Anna (2020) -- MapBiomas Municipal (DR, notyettreated)")
ggsave(file.path(RESULTS, "nb05_cs2020_event_study.png"), p_cs, width = 10, height = 5, dpi = 150)
fwrite(df_cs2020, file.path(RESULTS, "nb05_cs2020_att.csv"))

## 3. Gardner DID2S (2022) — didimputation::did_imputation ----------------------------
df[, FIRST_TREAT := ifelse(GVAR == 0L, NA_integer_, GVAR)]
did2s_raw <- did_imputation(
  data = as.data.frame(df[!is.na(LOG_AREA_FAVELA)]), yname = "LOG_AREA_FAVELA",
  gname = "FIRST_TREAT", tname = "ANO", idname = "COD_IBGE",
  horizon = TRUE, pretrends = -7L:-1L
)
df_did2s_raw <- as.data.table(did2s_raw)
df_did2s_raw[, event_time := as.numeric(term)]
df_did2s <- df_did2s_raw[!is.na(event_time) & event_time >= 0 & event_time <= ET_MAX,
                          .(event_time, att_agg = estimate, se_agg = std.error,
                            ci_low = conf.low, ci_high = conf.high)]

att_did2s <- df_did2s[event_time == 0]$att_agg
cat(sprintf("\nGardner DID2S -- ATT (t=0): %+.4f  SE=%.4f\n", att_did2s, df_did2s[event_time==0]$se_agg))
att_did2s_avg <- mean(df_did2s$att_agg)
se_did2s_avg  <- sqrt(mean(df_did2s$se_agg^2)) / sqrt(nrow(df_did2s))
p_did2s_avg   <- 2 * pnorm(-abs(att_did2s_avg / se_did2s_avg))
cat(sprintf("Gardner DID2S -- ATT medio pos-tratamento: %+.4f  SE~=%.4f  p~=%.4f\n",
            att_did2s_avg, se_did2s_avg, p_did2s_avg))
fwrite(df_did2s, file.path(RESULTS, "nb05_did2s_att.csv"))

## 4. Wooldridge ETWFE (2021) — etwfe::etwfe + emfx -------------------------------------
dt_etwfe <- df[!is.na(LOG_AREA_FAVELA) & !is.na(LOG_POP) & !is.na(LOG_INV)]

# Diagnostico de celulas (g,t): identifica celulas esparsas que podem
# causar instabilidade numerica no ETWFE (saturacao por interacao coorte x tempo)
cell_diag <- dt_etwfe[GVAR > 0, .N, by = .(GVAR, ANO)]
setorder(cell_diag, GVAR, ANO)
cell_diag[, event_time := ANO - GVAR]
cell_diag[, tipo := fcase(
  event_time < 0, "Pre-tratamento",
  event_time == 0, "Adocao",
  default = "Pos-tratamento"
)]
cat("\n=== ETWFE Cell Diagnostics ===\n")
cat(sprintf("Coortes distintas (GVAR > 0): %d\n", uniqueN(cell_diag$GVAR)))
cat(sprintf("Total de celulas (coorte x ano): %d\n", nrow(cell_diag)))
cat("Municipios por celula (min / Q1 / mediana / media / Q3 / max):\n")
print(summary(cell_diag$N))
celulas_sparse <- cell_diag[N <= 5]
cat(sprintf("Celulas com <= 5 municipios: %d de %d (%.1f%%)\n",
            nrow(celulas_sparse), nrow(cell_diag), 100 * nrow(celulas_sparse) / nrow(cell_diag)))
if (nrow(celulas_sparse) > 0) {
  cat("Coortes com celulas esparsas:\n")
  print(celulas_sparse[, .(GVAR, ANO, N, event_time, tipo)])
}
fwrite(cell_diag, file.path(RESULTS, "nb05_etwfe_cell_diagnostico.csv"))
cat("Diagnostico de celulas salvo em nb05_etwfe_cell_diagnostico.csv\n\n")

m_etwfe <- etwfe(
  fml = LOG_AREA_FAVELA ~ LOG_POP + LOG_INV, tvar = ANO, gvar = GVAR,
  data = as.data.frame(dt_etwfe), cgroup = "notyet", vcov = ~COD_IBGE
)
etwfe_dyn <- as.data.table(emfx(m_etwfe, type = "event"))
df_etwfe <- etwfe_dyn[, .(event_time = as.numeric(event), att_agg = estimate,
                           se_agg = std.error, ci_low = conf.low, ci_high = conf.high)]
df_etwfe <- df_etwfe[event_time >= ET_MIN & event_time <= ET_MAX]

p_etwfe <- ggplot(df_etwfe, aes(event_time, att_agg)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_vline(xintercept = -0.5, color = "red", linetype = "dashed") +
  geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = 0.2, fill = "green") +
  geom_line(color = "darkgreen", linewidth = 1) + geom_point(color = "darkgreen", size = 2, shape = 17) +
  labs(x = "Tempo relativo (anos)", y = "ATT (log area favelada)",
       title = "Wooldridge ETWFE (2021) -- MapBiomas Municipal")
ggsave(file.path(RESULTS, "nb05_etwfe_event_study.png"), p_etwfe, width = 10, height = 5, dpi = 150)

att_etwfe_post <- mean(df_etwfe[event_time >= 0]$att_agg)
se_etwfe_post  <- sqrt(mean(df_etwfe[event_time >= 0]$se_agg^2)) / sqrt(sum(df_etwfe$event_time >= 0))
p_etwfe_post   <- 2 * pnorm(-abs(att_etwfe_post / se_etwfe_post))
cat(sprintf("ETWFE -- ATT medio pos-tratamento: %+.4f  SE~=%.4f\n", att_etwfe_post, se_etwfe_post))
fwrite(df_etwfe, file.path(RESULTS, "nb05_etwfe_att.csv"))

## 5. Controles via LASSO (Post-Double-Selection) ----------------------------------------
pre_lasso <- df[EVENT_TIME < 0]
fav_pre_lasso <- pre_lasso[, .(fav_pre_mb = mean(AREA_FAVELA_KM2, na.rm = TRUE)), by = COD_IBGE]

mun_chars <- unique(df[, .(COD_IBGE, GVAR)])
mun_chars <- merge(mun_chars, fav_pre_lasso, by = "COD_IBGE", all.x = TRUE)
mun_chars[, log_fav_pre := log1p(fifelse(is.na(fav_pre_mb), 0, fav_pre_mb))]

for (var in c("LOG_POP", "LOG_INV")) {
  pre_mean <- pre_lasso[, .(v = mean(get(var), na.rm = TRUE)), by = COD_IBGE]
  setnames(pre_mean, "v", paste0(var, "_pre"))
  mun_chars <- merge(mun_chars, pre_mean, by = "COD_IBGE", all.x = TRUE)
}

gvars_coorte <- sort(unique(mun_chars$GVAR))
gvars_coorte <- gvars_coorte[gvars_coorte != 0]
gvars_coorte <- head(gvars_coorte, -1)
for (g in gvars_coorte) {
  mun_chars[[paste0("coorte_", g)]] <- as.integer(mun_chars$GVAR == g)
}

ctrl_vars <- setdiff(names(mun_chars), c("COD_IBGE", "GVAR"))
df_ctrl <- merge(df, mun_chars[, c("COD_IBGE", ctrl_vars), with = FALSE], by = "COD_IBGE")
ctrl_no_dummy <- ctrl_vars[!grepl("^coorte_", ctrl_vars)]
df_ctrl <- df_ctrl[complete.cases(df_ctrl[, ..ctrl_no_dummy])]
for (c_ in ctrl_vars) {
  if (grepl("^coorte_", c_)) df_ctrl[is.na(get(c_)), (c_) := 0]
}
cat(sprintf("Controles candidatos: %s\n", paste(ctrl_vars, collapse = ", ")))
cat(sprintf("Obs apos dropna: %s\n", format(nrow(df_ctrl), big.mark = ",")))

within_demean <- function(d, outcome, controls, unit = "COD_IBGE", time = "ANO") {
  cols <- c(outcome, controls)
  dm <- copy(d[, c(unit, time, cols), with = FALSE])
  for (c_ in cols) {
    gm <- mean(dm[[c_]], na.rm = TRUE)
    dm[, `__um__` := mean(get(c_), na.rm = TRUE), by = c(unit)]
    dm[, `__tm__` := mean(get(c_), na.rm = TRUE), by = c(time)]
    dm[[c_]] <- dm[[c_]] - dm[["__um__"]] - dm[["__tm__"]] + gm
    dm[, c("__um__", "__tm__") := NULL]
  }
  dm
}

dm <- within_demean(df_ctrl, "LOG_AREA_FAVELA", ctrl_vars)
X_raw <- as.matrix(dm[, ctrl_vars, with = FALSE])
X_raw[is.na(X_raw)] <- 0
X_sc <- scale(X_raw)
X_sc[is.na(X_sc) | !is.finite(X_sc)] <- 0  # colunas de variancia zero (ex.: dummies absorvidas no demeaning)
y_dm <- dm$LOG_AREA_FAVELA
y_dm[is.na(y_dm)] <- 0
trat_mean <- df_ctrl[, .(m = mean(TRATADO)), by = COD_IBGE]
df_ctrl_m <- merge(df_ctrl, trat_mean, by = "COD_IBGE")
d_dm <- df_ctrl_m$TRATADO - df_ctrl_m$m

# Nota: os controles deste bloco (fav_pre_mb, log_fav_pre, LOG_POP_pre,
# LOG_INV_pre, coorte_*) sao caracteristicas MUNICIPAIS time-invariant
# (1 valor por COD_IBGE). O demeaning by-unit, portanto, os zera
# perfeitamente para cada municipio -- equivalente ao que ocorre no
# notebook Python (sklearn.LassoCV tolera preditores degenerados e
# retorna coef_=0; glmnet recusa o ajuste com erro). Tratado aqui via
# tryCatch para reproduzir o mesmo resultado substantivo: nenhum controle
# selecionado pelo LASSO alem dos forcados.
run_lasso_safe <- function(X, y) {
  tryCatch({
    m <- cv.glmnet(X, y, alpha = 1, nfolds = 5)
    as.matrix(coef(m, s = "lambda.min"))[-1, 1]
  }, error = function(e) {
    cat(sprintf("LASSO nao convergiu (preditores degenerados apos demeaning): %s\n", conditionMessage(e)))
    setNames(rep(0, ncol(X)), colnames(X))
  })
}
coef_y <- run_lasso_safe(X_sc, y_dm)
coef_d <- run_lasso_safe(X_sc, d_dm)
sel_y <- ctrl_vars[coef_y != 0]
sel_d <- ctrl_vars[coef_d != 0]
ctrl_sel <- sort(union(sel_y, sel_d))

ctrl_forcados <- intersect(c("fav_pre_mb", "LOG_POP_pre", "LOG_INV_pre"), ctrl_vars)
ctrl_sel <- sort(union(ctrl_sel, ctrl_forcados))

cat("=== Post-Double-Selection LASSO ===\n")
cat(sprintf("Selecionados via Y: %s\n", paste(sort(sel_y), collapse = ", ")))
cat(sprintf("Selecionados via D: %s\n", paste(sort(sel_d), collapse = ", ")))
cat(sprintf("Forcados: %s\n", paste(ctrl_forcados, collapse = ", ")))
cat(sprintf("Conjunto final: %s\n", paste(ctrl_sel, collapse = ", ")))

fwrite(data.table(controle = ctrl_sel, sel_Y = ctrl_sel %in% sel_y, sel_D = ctrl_sel %in% sel_d),
       file.path(RESULTS, "nb05_lasso_controles.csv"))

att_lasso <- se_lasso <- p_lasso <- NA_real_
if (length(ctrl_sel) > 0) {
  p_aug <- copy(df_ctrl)
  ctrl_dm_names <- character(0)
  for (c_ in ctrl_sel) {
    nm <- paste0(c_, "_dm")
    p_aug[[nm]] <- p_aug[[c_]] - mean(p_aug[[c_]], na.rm = TRUE)
    ctrl_dm_names <- c(ctrl_dm_names, nm)
  }
  fml_int <- as.formula(paste0(
    "LOG_AREA_FAVELA ~ TRATADO + ", paste(sprintf("TRATADO:%s", ctrl_dm_names), collapse = " + "),
    " | COD_IBGE + ANO"
  ))
  mod_ctrl <- feols(fml_int, data = p_aug, cluster = ~COD_IBGE)
  if ("TRATADO" %in% names(coef(mod_ctrl))) {
    att_lasso <- coef(mod_ctrl)["TRATADO"]
    se_lasso  <- se(mod_ctrl)["TRATADO"]
    p_lasso   <- fixest::pvalue(mod_ctrl)["TRATADO"]
    cat(sprintf("ATT na media dos controles (TWFE + LASSO): %+.4f  SE=%.4f  p=%.3f\n",
                att_lasso, se_lasso, p_lasso))
  }
} else {
  cat("Nenhum controle selecionado.\n")
}

## 6. Teste placebo --------------------------------------------------------------------
df_plac <- df[EVENT_TIME < 0]
df_plac[, PLACEBO := as.integer(EVENT_TIME >= -2)]
mod_plac <- feols(LOG_AREA_FAVELA ~ PLACEBO | COD_IBGE + ANO, data = df_plac, cluster = ~COD_IBGE)
att_placebo <- coef(mod_plac)["PLACEBO"]
se_placebo  <- se(mod_plac)["PLACEBO"]
p_placebo   <- fixest::pvalue(mod_plac)["PLACEBO"]

cat("=== Teste Placebo (tratamento ficticio em t=-2) ===\n")
cat(sprintf("Coeficiente placebo: %+.4f  SE=%.4f  p=%.3f\n", att_placebo, se_placebo, p_placebo))
cat(if (p_placebo < 0.05) "AVISO: rejeita H0.\n" else "OK: nao rejeita H0.\n")

## 7. Tabela comparativa de todos os estimadores ----------------------------------------
mod_twfe_ref <- feols(LOG_AREA_FAVELA ~ TRATADO | COD_IBGE + ANO,
                       data = df[!is.na(LOG_AREA_FAVELA)], cluster = ~COD_IBGE)

rows <- list(
  data.table(Estimador = "TWFE (referencia)", ATT = coef(mod_twfe_ref)["TRATADO"],
             SE = se(mod_twfe_ref)["TRATADO"], p = fixest::pvalue(mod_twfe_ref)["TRATADO"]),
  data.table(Estimador = "Callaway & Sant'Anna (2020)", ATT = att_cs2020, SE = se_cs2020, p = p_cs2020),
  data.table(Estimador = "Gardner DID2S (2022)", ATT = att_did2s_avg, SE = se_did2s_avg, p = p_did2s_avg),
  data.table(Estimador = "Wooldridge ETWFE (2021)", ATT = att_etwfe_post, SE = se_etwfe_post, p = p_etwfe_post)
)
if (!is.na(att_lasso)) rows <- c(rows, list(data.table(Estimador = "TWFE + LASSO controls", ATT = att_lasso, SE = se_lasso, p = p_lasso)))
rows <- c(rows, list(data.table(Estimador = "Placebo (t=-2)", ATT = att_placebo, SE = se_placebo, p = p_placebo)))

df_comp <- rbindlist(rows)
df_comp[, sig := fcase(!is.na(p) & p < 0.01, "***", !is.na(p) & p < 0.05, "**",
                        !is.na(p) & p < 0.10, "*", default = "")]

cat(strrep("=", 65), "\n")
cat("TABELA COMPARATIVA -- Estimadores Avancados, MapBiomas Municipal\n")
cat(strrep("=", 65), "\n")
print(df_comp)
fwrite(df_comp, file.path(RESULTS, "nb05_tabela_comparativa.csv"))

tex_lines <- c("\\begin{tabular}{lccc}", "\\toprule", "Estimador & ATT & SE & $p$ \\\\", "\\midrule")
for (i in seq_len(nrow(df_comp))) {
  r <- df_comp[i]
  att_s <- if (!is.na(r$ATT)) sprintf("%.4f", r$ATT) else "--"
  se_s  <- if (!is.na(r$SE)) sprintf("(%.4f)", r$SE) else ""
  p_s   <- if (!is.na(r$p)) sprintf("%.3f", r$p) else ""
  nome_tex <- gsub("&", "\\\\&", r$Estimador)
  tex_lines <- c(tex_lines, sprintf("%s & %s%s & %s & %s \\\\", nome_tex, att_s, r$sig, se_s, p_s))
}
tex_lines <- c(tex_lines, "\\bottomrule", "\\end{tabular}")
writeLines(tex_lines, file.path(RESULTS, "nb05_tabela_comparativa.tex"))

cat("\n05_estimadores_avancados_municipal.R concluido.\n")
