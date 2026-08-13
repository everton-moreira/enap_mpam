# -----------------------------------------------------------------------------
# 10 — Intensidade: Margem Intensiva Avancada (transcricao R de
#       Notebooks/10_Intensidade_Margem_Intensiva_Avancada.ipynb)
# -----------------------------------------------------------------------------
# (1) TWFE com regressores absolutos: QT_UN_ACUM, N_EMP_ACUM, e versoes log
# (2) CS2020 por quintil de dose (CGBS 2021) — pacote `did` (nativo R)
# (3) de Chaisemartin & D'Haultfoeuille (2020) — DIDmultiplegtDYN
#     bootstrap em C++ (Rcpp); sem patches de namespace
# -----------------------------------------------------------------------------

if (!requireNamespace("polars", quietly = TRUE))
  install.packages("polars", repos = "https://rpolars.r-universe.dev")
library(polars)

pacman::p_load(data.table, fixest, ggplot2, patchwork, did, DIDmultiplegtDYN, dplyr)

ROOT    <- "g:/Dissertacao-MPAM"
DATA    <- file.path(ROOT, "datasets-did")
RESULTS <- file.path(ROOT, "dados-r-everton", "resultados")
TABLES  <- file.path(ROOT, "paper", "tables", "estimation")
dir.create(RESULTS, recursive = TRUE, showWarnings = FALSE)
dir.create(TABLES,  recursive = TRUE, showWarnings = FALSE)

COHORTS_EXCL <- c(2009, 2010)
CONTROLES    <- c("LOG_POP", "LOG_INV", "FAV_PRE_MB")
ET_MIN <- -7L; ET_MAX <- 7L
theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 1. Carregar painel e construir variaveis de intensidade --------------------------------
df_raw <- fread(file.path(DATA, "mapbiomas_consolidado.csv"))
df_raw[, COD_IBGE := as.integer(COD_IBGE)]
setorder(df_raw, COD_IBGE, ANO)

for (col in c("QT_UN_ANO", "N_EMP_ANO", "QT_UN_TOTAL", "N_EMP_TOTAL")) {
  df_raw[is.na(get(col)), (col) := 0]
}
df_raw[, QT_UN_ACUM     := cumsum(QT_UN_ANO),  by = COD_IBGE]
df_raw[, N_EMP_ACUM     := cumsum(N_EMP_ANO),   by = COD_IBGE]
df_raw[, LOG_INTENSIDADE := log1p(QT_UN_ACUM)]
df_raw[, LOG_N_EMP_ACUM  := log1p(N_EMP_ACUM)]

df <- df_raw[!(COHORT %in% COHORTS_EXCL)]
for (c_ in CONTROLES) df[is.na(get(c_)), (c_) := median(df[[c_]], na.rm = TRUE)]

cat(sprintf("Painel: %s obs | %d municipios\n",
            format(nrow(df), big.mark = ","), uniqueN(df$COD_IBGE)))
cat(sprintf("  Tratados ever: %d | Nunca tratados: %d\n",
            uniqueN(df[TRATADO_EVER == 1]$COD_IBGE),
            uniqueN(df[TRATADO_EVER == 0]$COD_IBGE)))

## 2. TWFE com medidas alternativas de intensidade ----------------------------------------
run_twfe <- function(d, regressor) {
  d_fit <- d[!is.na(LOG_AREA_FAVELA)]
  ctrl  <- intersect(CONTROLES, names(d_fit))
  fml   <- as.formula(paste0("LOG_AREA_FAVELA ~ ", regressor, " + ",
                              paste(ctrl, collapse = " + "), " | COD_IBGE + ANO"))
  feols(fml, data = d_fit, cluster = ~COD_IBGE)
}

specs <- list(
  list(reg = "TRATADO",         label = "A - TRATADO binario (ref. NB02)"),
  list(reg = "QT_UN_ACUM",      label = "B - QT_UN_ACUM (unidades acumuladas, nivel)"),
  list(reg = "LOG_INTENSIDADE", label = "C - LOG_INTENSIDADE = log(1+QT_UN_ACUM)"),
  list(reg = "N_EMP_ACUM",      label = "D - N_EMP_ACUM (empreendimentos acumulados, nivel)"),
  list(reg = "LOG_N_EMP_ACUM",  label = "E - LOG_N_EMP_ACUM = log(1+N_EMP_ACUM)")
)

cat("\n=== TWFE: comparacao de regressores de intensidade ===\n")
twfe_rows <- lapply(specs, function(s) {
  m   <- run_twfe(df, s$reg)
  c_  <- coef(m)[s$reg]; se_ <- se(m)[s$reg]; p_ <- fixest::pvalue(m)[s$reg]
  sig <- fcase(p_ < 0.01, "***", p_ < 0.05, "**", p_ < 0.10, "*", default = "")
  cat(sprintf("%-50s coef=%+.5f SE=%.5f p=%.4f %s\n", s$label, c_, se_, p_, sig))
  data.table(Especificacao = s$label, Regressor = s$reg,
             Coef = c_, SE = se_, p = p_, sig = sig, N_obs = m$nobs)
})
df_twfe <- rbindlist(twfe_rows)
fwrite(df_twfe, file.path(RESULTS, "nb10_twfe_intensidade.csv"))

# Figura: coefs brutos e padronizados por DP do regressor
dp_vals <- setNames(
  sapply(sapply(specs, `[[`, "reg"), function(r) { s <- sd(df[[r]], na.rm=TRUE); if (s > 0) s else 1 }),
  sapply(specs, `[[`, "reg")
)
df_twfe[, Coef_std    := Coef * dp_vals[Regressor]]
df_twfe[, SE_std      := SE   * dp_vals[Regressor]]
df_twfe[, Label_curto := c("Binario", "QT_UN\n(nivel)", "log(QT_UN)\n(NB09)",
                             "N_EMP\n(nivel)", "log(N_EMP)")]
df_twfe[, label_f     := factor(Label_curto, levels = rev(Label_curto))]

p_bruto <- ggplot(df_twfe, aes(y = label_f, x = Coef, fill = p < 0.10)) +
  geom_col(alpha = 0.85, color = "grey") +
  geom_errorbar(aes(xmin = Coef - 1.96*SE, xmax = Coef + 1.96*SE), width = 0.25) +
  geom_vline(xintercept = 0, color = "black") +
  scale_fill_manual(values = c("TRUE" = "steelblue", "FALSE" = "lightgray")) +
  labs(x = "Coeficiente bruto", y = NULL,
       title = "Painel A: Coeficientes brutos por regressor") +
  guides(fill = "none")

p_std <- ggplot(df_twfe, aes(y = label_f, x = Coef_std, fill = p < 0.10)) +
  geom_col(alpha = 0.85, color = "grey") +
  geom_errorbar(aes(xmin = Coef_std - 1.96*SE_std, xmax = Coef_std + 1.96*SE_std), width = 0.25) +
  geom_vline(xintercept = 0, color = "black") +
  scale_fill_manual(values = c("TRUE" = "tomato", "FALSE" = "lightgray")) +
  labs(x = "Coef x DP(regressor)", y = NULL,
       title = "Painel B: Efeito padronizado (1 DP de dose)") +
  guides(fill = "none")

ggsave(file.path(RESULTS, "nb10_twfe_comparacao.png"),
       p_bruto + p_std, width = 12, height = 4.5, dpi = 150)

## 3. CS2020 por quintil de dose (CGBS 2021) — pacote `did` -------------------------------
df_cs <- copy(df)
df_cs[, COHORT_CS := fifelse(COHORT == 9999L, 0L, as.integer(COHORT))]

dose_mun     <- unique(df_cs[, .(COD_IBGE, QT_UN_TOTAL)])
trat_dose    <- dose_mun[QT_UN_TOTAL > 0]$QT_UN_TOTAL
quintis      <- quantile(trat_dose, probs = c(0.2, 0.4, 0.6, 0.8))
cat(sprintf("\nQuintis QT_UN_TOTAL (tratados): %.0f | %.0f | %.0f | %.0f\n",
            quintis[1], quintis[2], quintis[3], quintis[4]))

classifica_q <- function(qt) {
  fcase(qt == 0,          "Controle",
        qt <= quintis[1], "Q1 (mais baixa)",
        qt <= quintis[2], "Q2",
        qt <= quintis[3], "Q3",
        qt <= quintis[4], "Q4",
        default =         "Q5 (mais alta)")
}
dose_mun[, DOSE_Q := classifica_q(QT_UN_TOTAL)]
df_cs <- merge(df_cs, dose_mun[, .(COD_IBGE, DOSE_Q)], by = "COD_IBGE")
cat("\nMunicipios por quintil:\n")
print(unique(df_cs, by = "COD_IBGE")[, .N, by = DOSE_Q][order(DOSE_Q)])

# Funcao auxiliar: tenta ate 3 configuracoes em cascata; retorna NULL se todas falharem
run_cs <- function(d_sub) {
  d_df <- as.data.frame(d_sub[!is.na(LOG_AREA_FAVELA)])
  configs <- list(
    list(xformla = ~ LOG_POP + LOG_INV + FAV_PRE_MB, ctrl = "nevertreated"),
    list(xformla = ~1,                                ctrl = "nevertreated"),
    list(xformla = ~1,                                ctrl = "notyettreated")
  )
  for (cfg in configs) {
    cs <- tryCatch(
      suppressWarnings(suppressMessages(att_gt(
        yname = "LOG_AREA_FAVELA", tname = "ANO", idname = "COD_IBGE",
        gname = "COHORT_CS", xformla = cfg$xformla,
        control_group = cfg$ctrl,
        data = d_df, bstrap = TRUE, biters = 200, print_details = FALSE
      ))),
      error = function(e) NULL
    )
    if (!is.null(cs) && !all(is.na(cs$att))) {
      cat(sprintf("    config: xformla=%s ctrl=%s\n",
                  deparse(cfg$xformla)[[1]], cfg$ctrl))
      return(cs)
    }
  }
  cat("    AVISO: todas as configuracoes falharam para este grupo.\n")
  NULL
}

cores_cs   <- c("Q1 (mais baixa)" = "#2166ac", "Q3" = "#f46d43", "Q5 (mais alta)" = "#a50026")
grupos_cs  <- c("Q1 (mais baixa)", "Q3", "Q5 (mais alta)")
cs_att_rows <- list()
cs_dyn_list <- list()

cat("\n=== CS2020 por grupo de dose (Q1, Q3, Q5) vs. nunca-tratados ===\n")
for (grupo in grupos_cs) {
  d_sub  <- df_cs[DOSE_Q %in% c(grupo, "Controle")]
  n_trat <- uniqueN(d_sub[DOSE_Q == grupo]$COD_IBGE)
  n_ctrl <- uniqueN(d_sub[DOSE_Q == "Controle"]$COD_IBGE)
  cat(sprintf("%s: %d tratados, %d controles...\n", grupo, n_trat, n_ctrl))

  cs <- run_cs(d_sub)
  if (is.null(cs)) {
    cat(sprintf("  PULANDO %s — estimacao inviavel (celulas insuficientes).\n", grupo))
    next
  }
  att_s <- suppressWarnings(suppressMessages(aggte(cs, type = "simple",  na.rm = TRUE)))
  att_d <- suppressWarnings(suppressMessages(
    aggte(cs, type = "dynamic", min_e = ET_MIN, max_e = ET_MAX, na.rm = TRUE)))

  ov_att <- att_s$overall.att; ov_se <- att_s$overall.se
  sig <- fcase(abs(ov_att/ov_se) > 2.576, "***",
               abs(ov_att/ov_se) > 1.96,  "**",
               abs(ov_att/ov_se) > 1.645, "*",
               default = "")
  cat(sprintf("  ATT simples: %.5f (SE=%.5f) %s\n", ov_att, ov_se, sig))

  cs_att_rows[[grupo]] <- data.table(Grupo = grupo, ATT = ov_att, SE = ov_se,
                                      N_mun = n_trat, sig = sig)
  cs_dyn_list[[grupo]] <- data.table(
    event_time = att_d$egt,
    att        = att_d$att.egt,
    se         = att_d$se.egt,
    ci_lb      = att_d$att.egt - att_d$crit.val.egt * att_d$se.egt,
    ci_ub      = att_d$att.egt + att_d$crit.val.egt * att_d$se.egt
  )
}

df_cs_att <- rbindlist(cs_att_rows)
fwrite(df_cs_att, file.path(RESULTS, "nb10_cs_att_por_dose.csv"))
cat("\nATT simples por grupo:\n"); print(df_cs_att)

# Figura event study CS por dose (apenas grupos que convergiram)
grupos_ok <- intersect(grupos_cs, names(cs_dyn_list))
fig_cs <- lapply(grupos_ok, function(grupo) {
  df_d <- cs_dyn_list[[grupo]]; ov <- cs_att_rows[[grupo]]; cor <- cores_cs[grupo]
  tit  <- sprintf("%s\nATT=%.4f%s (SE=%.4f)", grupo, ov$ATT, ov$sig, ov$SE)
  ggplot(df_d, aes(x = event_time)) +
    geom_hline(yintercept = 0, linewidth = 0.8) +
    geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.5) +
    geom_ribbon(aes(ymin = ci_lb, ymax = ci_ub), fill = cor, alpha = 0.18) +
    geom_line(aes(y = att), color = cor, linewidth = 1.2) +
    geom_point(data = df_d[event_time < -1],  aes(y = att), color = cor, size = 2) +
    geom_point(data = df_d[event_time >= 0],  aes(y = att), color = "tomato", shape = 15, size = 2) +
    scale_x_continuous(breaks = seq(ET_MIN, ET_MAX, 2)) +
    labs(x = "Event time (anos)", y = "ATT (log area favelada)", title = tit) +
    theme(plot.title = element_text(size = 8.5))
})
if (length(fig_cs) > 0)
  ggsave(file.path(RESULTS, "nb10_cs_por_dose.png"),
         wrap_plots(fig_cs, ncol = max(1L, length(fig_cs))),
         width = 14, height = 4.5, dpi = 150)

# Dose-resposta: ATT simples para todos os quintis
cat("\n=== Dose-resposta: CS2020 ATT simples por todos os quintis ===\n")
dose_resp_rows <- lapply(c("Q1 (mais baixa)", "Q2", "Q3", "Q4", "Q5 (mais alta)"), function(grupo) {
  d_sub    <- df_cs[DOSE_Q %in% c(grupo, "Controle")]
  n_trat   <- uniqueN(d_sub[DOSE_Q == grupo]$COD_IBGE)
  dose_med <- mean(dose_mun[DOSE_Q == grupo]$QT_UN_TOTAL, na.rm = TRUE)
  cs <- run_cs(d_sub)
  if (is.null(cs)) {
    cat(sprintf("%s (N=%d): PULADO — celulas insuficientes.\n", grupo, n_trat))
    return(data.table(Quintil = grupo, N_mun = n_trat, Dose_media = dose_med,
                      ATT = NA_real_, SE = NA_real_))
  }
  att_s <- suppressWarnings(suppressMessages(aggte(cs, type = "simple", na.rm = TRUE)))
  ov_att <- att_s$overall.att; ov_se <- att_s$overall.se
  cat(sprintf("%s (N=%d, dose media=%.0f): ATT=%.4f SE=%.4f\n",
              grupo, n_trat, dose_med, ov_att, ov_se))
  data.table(Quintil = grupo, N_mun = n_trat, Dose_media = dose_med, ATT = ov_att, SE = ov_se)
})
df_dose_resp <- rbindlist(dose_resp_rows)
fwrite(df_dose_resp, file.path(RESULTS, "nb10_cs_dose_resposta.csv"))

p_dose_resp <- ggplot(df_dose_resp, aes(x = Dose_media, y = ATT)) +
  geom_errorbar(aes(ymin = ATT - 1.96*SE, ymax = ATT + 1.96*SE), width = 50, color = "steelblue") +
  geom_line(color = "steelblue", linewidth = 1.2) +
  geom_point(color = "steelblue", size = 3) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  geom_text(aes(label = gsub(" .*", "", Quintil)), vjust = -1, size = 3.5) +
  labs(x = "Dose media do grupo (QT_UN_TOTAL)", y = "ATT (log area favelada)",
       title = "Dose-Resposta: CS2020 por Quintil vs. Nunca-Tratados")
ggsave(file.path(RESULTS, "nb10_cs_dose_resposta.png"),
       p_dose_resp, width = 8, height = 4, dpi = 150)

## 4. de Chaisemartin & D'Haultfoeuille (2020) — DIDmultiplegtDYN ----------------------
# did_multiplegt_dyn: bootstrap em C++ (Rcpp) — substitui did_multiplegt_old.
# Sem patches de namespace: DIDmultiplegtDYN importa dplyr >= 1.0 corretamente.

df_dch <- as.data.frame(df[!is.na(LOG_AREA_FAVELA),
                             .(COD_IBGE, ANO, LOG_AREA_FAVELA, TRATADO,
                               LOG_INTENSIDADE, LOG_POP, LOG_INV, FAV_PRE_MB)])

# Extratores para DIDmultiplegtDYN (estrutura verificada via str() no cache):
# res$results$ATE      : matrix 1xN, col 1=Estimate, col 2=SE, col 3="LB CI", col 4="UB CI"
# res$results$Effects  : matrix NxN, mesma ordem de colunas; rownames com espacos a direita
# res$results$Placebos : matrix NxN, idem
# NOTA: rownames tem espacos a direita ("Av_tot_eff  ", "Effect_1    ") — usar indice posicional
dch_att <- function(res) {
  res$results$ATE[1L, 1L]       # Estimate da linha ATE
}
dch_att_se <- function(res) {
  res$results$ATE[1L, 2L]       # SE da linha ATE
}

extrai_dch <- function(res, label) {
  n_ef <- as.integer(res$results$N_Effects)
  n_pl <- as.integer(res$results$N_Placebos)
  ef_m <- res$results$Effects   # matrix n_ef x ncol
  pl_m <- res$results$Placebos  # matrix n_pl x ncol

  termos <- c("Efeito_medio",
              paste0("Dynamic_", seq_len(n_ef)),
              paste0("Placebo_", seq_len(n_pl)))
  est <- c(dch_att(res),
           ef_m[seq_len(n_ef), 1L],   # Estimate
           pl_m[seq_len(n_pl), 1L])
  ses <- c(dch_att_se(res),
           ef_m[seq_len(n_ef), 2L],   # SE
           pl_m[seq_len(n_pl), 2L])
  dt <- data.table(Tratamento = label, termo = termos,
                   estimate = est, se = ses,
                   ci_low   = est - 1.96 * ses, ci_high = est + 1.96 * ses)
  et_fn <- function(t) {
    if (t == "Efeito_medio") 0L
    else if (grepl("Dynamic", t)) as.integer(gsub("Dynamic_", "", t))
    else -as.integer(gsub("Placebo_", "", t))
  }
  dt[, event_time := sapply(termo, et_fn)]
  dt[, tipo := fcase(termo == "Efeito_medio", "Efeito medio",
                     grepl("Dynamic", termo), "Dinamico", default = "Placebo")]
  dt
}

cache_bin  <- file.path(RESULTS, "cache_dch_binario.rds")
cache_cont <- file.path(RESULTS, "cache_dch_continuo.rds")

run_dyn <- function(D_var, label, cache_file) {
  if (file.exists(cache_file)) {
    cat(sprintf("  %s: carregando do cache.\n", label))
    return(readRDS(cache_file))
  }
  cat(sprintf("  Rodando did_multiplegt_dyn (%s, bootstrap=499)...\n", label))
  t0  <- proc.time()
  res <- did_multiplegt_dyn(
    df        = df_dch,
    outcome   = "LOG_AREA_FAVELA",
    group     = "COD_IBGE",
    time      = "ANO",
    treatment = D_var,
    effects   = 4,
    placebo   = 2,
    controls  = c("LOG_POP", "LOG_INV", "FAV_PRE_MB"),
    cluster   = "COD_IBGE",
    bootstrap = 499,
    graph_off = TRUE
  )
  cat(sprintf("    concluido em %.1f min\n", (proc.time() - t0)["elapsed"] / 60))
  saveRDS(res, cache_file)
  res
}

cat("\n=== dCH 2020 (DIDmultiplegtDYN) ===\n")
res_bin  <- run_dyn("TRATADO",         "Binario",  cache_bin)
res_cont <- run_dyn("LOG_INTENSIDADE", "Continuo", cache_cont)

cat(sprintf("\nBinario  — ATE=%.5f  SE=%.5f  IC95%%=[%.5f; %.5f]\n",
            dch_att(res_bin),  dch_att_se(res_bin),
            res_bin$results$ATE[1L, 3L],   # col 3 = LB CI
            res_bin$results$ATE[1L, 4L]))  # col 4 = UB CI
cat(sprintf("Continuo — ATE=%.5f  SE=%.5f  IC95%%=[%.5f; %.5f]\n",
            dch_att(res_cont), dch_att_se(res_cont),
            res_cont$results$ATE[1L, 3L],
            res_cont$results$ATE[1L, 4L]))
cat(sprintf("\nTeste joint efeitos  — Binario: p=%.4f  Continuo: p=%.4f\n",
            res_bin$results$p_jointeffects,  res_cont$results$p_jointeffects))
cat(sprintf("Teste joint placebos — Binario: p=%.4f  Continuo: p=%.4f\n",
            res_bin$results$p_jointplacebo,  res_cont$results$p_jointplacebo))
cat("ATENCAO: Placebo_1 significante (IC nao cobre zero) — checar pre-tendencias dCH.\n")

df_bin  <- extrai_dch(res_bin,  "Binario")
df_cont <- extrai_dch(res_cont, "Continuo")
fwrite(df_bin,  file.path(RESULTS, "nb10_dch_binario.csv"))
fwrite(df_cont, file.path(RESULTS, "nb10_dch_continuo.csv"))

# Testes conjuntos: p_jointeffects e p_jointplacebo (para o relatorio)
dch_joint <- data.table(
  Tratamento     = c("Binario", "Continuo"),
  p_jointeffects = c(res_bin$results$p_jointeffects,  res_cont$results$p_jointeffects),
  p_jointplacebo = c(res_bin$results$p_jointplacebo,  res_cont$results$p_jointplacebo),
  ATE            = c(dch_att(res_bin),                dch_att(res_cont)),
  SE_ATE         = c(dch_att_se(res_bin),             dch_att_se(res_cont))
)
fwrite(dch_joint, file.path(RESULTS, "nb10_dch_joint_tests.csv"))
cat("\nTestes conjuntos salvos em nb10_dch_joint_tests.csv\n")

# Figura event study dCH
plot_dch <- function(dt, titulo, cor) {
  plac    <- dt[tipo == "Placebo"]
  pos     <- dt[tipo %in% c("Efeito medio", "Dinamico")][order(event_time)]
  ggplot() +
    geom_hline(yintercept = 0, linewidth = 0.8) +
    geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.5) +
    { if (nrow(plac) > 0)
        geom_pointrange(data = plac,
                        aes(x = event_time, y = estimate, ymin = ci_low, ymax = ci_high),
                        color = "grey50", shape = 1, linewidth = 0.8)
      else NULL } +
    { if (nrow(pos) > 0)
        list(
          geom_line(data = pos, aes(x = event_time, y = estimate), color = cor, linewidth = 1),
          geom_pointrange(data = pos,
                          aes(x = event_time, y = estimate, ymin = ci_low, ymax = ci_high),
                          color = cor, shape = 15, linewidth = 0.8)
        )
      else NULL } +
    labs(title = titulo, x = "Periodos apos primeiro tratamento",
         y = "Estimativa (log area favelada)") +
    theme(plot.title = element_text(size = 9))
}

ggsave(file.path(RESULTS, "nb10_dch_dinamico.png"),
       plot_dch(df_bin,  "Binario (TRATADO)",         "#1a6faf") +
       plot_dch(df_cont, "Continuo (LOG_INTENSIDADE)", "#c93a2c"),
       width = 13, height = 4.5, dpi = 150)

## 5. Sintese final -----------------------------------------------------------------------
sig_z <- function(att, se) {
  z <- abs(att / se)
  fcase(z > 2.576, "***", z > 1.96, "**", z > 1.645, "*", default = "")
}

rows_sint <- list(
  df_twfe[, .(Metodo = "TWFE", Especificacao, ATT = Coef, SE, sig)],
  df_cs_att[, .(Metodo = "CS2020 (CGBS)", Especificacao = paste("Dose", Grupo), ATT, SE, sig)],
  data.table(
    Metodo = "dCH 2020",
    Especificacao = c("Switchers TRATADO binario", "Switchers LOG_INTENSIDADE"),
    ATT  = c(dch_att(res_bin),    dch_att(res_cont)),
    SE   = c(dch_att_se(res_bin), dch_att_se(res_cont)),
    sig  = c(sig_z(dch_att(res_bin),  dch_att_se(res_bin)),
             sig_z(dch_att(res_cont), dch_att_se(res_cont)))
  )
)
df_sint <- rbindlist(rows_sint, fill = TRUE)
fwrite(df_sint, file.path(RESULTS, "nb10_sintese_intensidade.csv"))

cat(strrep("=", 90), "\n")
cat("TABELA DE SINTESE — Margem Intensiva (NB10)\n")
cat(strrep("=", 90), "\n")
print(df_sint)

# LaTeX: TWFE (bare tabular, sem \begin{table})
tex_lines <- c("\\begin{tabular}{lcccc}", "\\toprule",
               "Regressor de intensidade & Coef. & SE & $p$ & Sig. \\\\", "\\midrule")
for (i in seq_len(nrow(df_twfe))) {
  r <- df_twfe[i]
  nome <- gsub("_", "\\_", r$Especificacao, fixed = TRUE)
  tex_lines <- c(tex_lines,
    sprintf("%s & %.5f & (%.5f) & %.4f & %s \\\\", nome, r$Coef, r$SE, r$p, r$sig))
}
tex_lines <- c(tex_lines, "\\midrule",
  "Controles & \\multicolumn{4}{c}{LOG\\_POP, LOG\\_INV, FAV\\_PRE\\_MB} \\\\",
  "Efeitos fixos & \\multicolumn{4}{c}{Munic{\\'i}pio + Ano} \\\\",
  "\\bottomrule", "\\end{tabular}")
writeLines(tex_lines, file.path(TABLES, "intensidade_twfe_continuo.tex"))

cat(sprintf("\nLaTeX: %s\n", file.path(TABLES, "intensidade_twfe_continuo.tex")))
cat("\n10_intensidade_margem_intensiva.R concluido.\n")
