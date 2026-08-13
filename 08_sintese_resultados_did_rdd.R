# -----------------------------------------------------------------------------
# 08 — Sintese dos Resultados: Impacto do MCMV sobre Favelizacao Municipal
#       (transcricao R de Notebooks/08_Sintese_Resultados_DiD_RDD.ipynb)
# -----------------------------------------------------------------------------
# Unico script do pipeline R que LE outputs de outros scripts deste mesmo
# pipeline (02, 04, 05, 07) -- replica o encadeamento que o NB08 Python ja usa
# ao ler outputs do NB02/04/05/07, mas apontando para dados-r-everton/resultados/.
# Pre-requisito: rodar 02, 04, 05 e 07 antes (run_all.R garante a ordem).
# -----------------------------------------------------------------------------

pacman::p_load(data.table, ggplot2, patchwork)

ROOT <- "g:/Dissertacao-MPAM"
RES  <- file.path(ROOT, "dados-r-everton", "resultados")

theme_set(theme_minimal(base_family = "serif") + theme(panel.grid.minor = element_blank()))

## 0. Carregamento dos resultados salvos -----------------------------------------------
req_files <- c("nb02_twfe_coef.csv", "nb02_tabela_att_municipal.csv",
               "nb05_cs2020_att.csv", "nb05_did2s_att.csv", "nb05_etwfe_att.csv",
               "nb05_tabela_comparativa.csv", "nb04_rdd_resultados.csv",
               "nb07_qualidade_tabela_especs.csv")
missing <- req_files[!file.exists(file.path(RES, req_files))]
if (length(missing) > 0) {
  stop(sprintf("Faltam outputs de scripts anteriores: %s. Rode 02/04/05/07 primeiro.",
               paste(missing, collapse = ", ")))
}

twfe_coef   <- fread(file.path(RES, "nb02_twfe_coef.csv"))
tabela_att  <- fread(file.path(RES, "nb02_tabela_att_municipal.csv"))
cs2020      <- fread(file.path(RES, "nb05_cs2020_att.csv"))
did2s       <- fread(file.path(RES, "nb05_did2s_att.csv"))
etwfe_r     <- fread(file.path(RES, "nb05_etwfe_att.csv"))
comparativa <- fread(file.path(RES, "nb05_tabela_comparativa.csv"))
rdd         <- fread(file.path(RES, "nb04_rdd_resultados.csv"))
qualidade   <- fread(file.path(RES, "nb07_qualidade_tabela_especs.csv"))

cat("Resultados carregados:\n")
cat(sprintf("  TWFE event study (02):    %d x %d\n", nrow(twfe_coef), ncol(twfe_coef)))
cat(sprintf("  Tabela ATT (02):          %d x %d\n", nrow(tabela_att), ncol(tabela_att)))
cat(sprintf("  CS2020 (05):              %d x %d\n", nrow(cs2020), ncol(cs2020)))
cat(sprintf("  DID2S (05):               %d x %d\n", nrow(did2s), ncol(did2s)))
cat(sprintf("  ETWFE (05):               %d x %d\n", nrow(etwfe_r), ncol(etwfe_r)))
cat(sprintf("  Comparativa (05):         %d x %d\n", nrow(comparativa), ncol(comparativa)))
cat(sprintf("  RDD (04):                 %d x %d\n", nrow(rdd), ncol(rdd)))
cat(sprintf("  Qualidade dados (07):     %d x %d\n", nrow(qualidade), ncol(qualidade)))

## 2. Diagnostico de Tendencias Paralelas -----------------------------------------------
plot_es <- function(d, x, y, lo, hi, title, color = "steelblue") {
  d <- copy(d); setnames(d, c(x, y, lo, hi), c("et", "c", "lo", "hi"))
  d[, grupo := ifelse(et < -1, "Pre-tratamento", "Pos-tratamento")]
  ggplot(d, aes(et, c)) +
    geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
    geom_vline(xintercept = -0.5, color = "red", linetype = "dashed", alpha = 0.7) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.18, fill = color) +
    geom_line(color = color, linewidth = 1) +
    geom_point(aes(shape = grupo, color = grupo), size = 3) +
    scale_color_manual(values = c("Pre-tratamento" = color, "Pos-tratamento" = "tomato")) +
    scale_shape_manual(values = c("Pre-tratamento" = 16, "Pos-tratamento" = 15)) +
    labs(title = title, x = "Event time (anos)", y = "ATT (log area favelada)",
         color = NULL, shape = NULL)
}

p1 <- if ("evt" %in% names(twfe_coef) && nrow(twfe_coef) > 0) {
  plot_es(twfe_coef, "evt", "estimate", "ci_low", "ci_high", "(1) TWFE (02)", "steelblue")
} else {
  ggplot() + annotate("text", 0, 0, label = "TWFE event study: ver 02") + theme_void()
}
p2 <- plot_es(cs2020, "event_time", "att_agg", "ci_low", "ci_high", "(2) Callaway & Sant'Anna 2020 (05)", "#e69f00")
p3 <- plot_es(did2s, "event_time", "att_agg", "ci_low", "ci_high", "(3) Gardner DID2S 2022 (05)", "#1a9641")

p_pretrends <- (p1 / p2 / p3) +
  patchwork::plot_annotation(title = "Diagnostico de Tendencias Paralelas -- Event Studies (02 + 05)")
ggsave(file.path(RES, "nb08_pretrends.png"), p_pretrends, width = 10, height = 13, dpi = 150)

## 3. Resultados DiD Municipal — Tabela Comparativa de Estimadores ----------------------
cat(strrep("=", 78), "\n")
cat("TABELA 1 -- Comparacao de Estimadores DiD (ATT, LOG_AREA_FAVELA, MapBiomas Municipal)\n")
cat(strrep("=", 78), "\n")
print(comparativa)

df_plot <- comparativa[!is.na(ATT)]
df_plot[, cor_ := ifelse(ATT < 0, "tomato", "steelblue")]
p_comp <- ggplot(df_plot, aes(x = ATT, y = reorder(Estimador, ATT), fill = cor_)) +
  geom_col(alpha = 0.85, color = "grey", width = 0.5) +
  geom_vline(xintercept = 0, color = "black", linewidth = 1) +
  scale_fill_identity() +
  labs(x = "ATT estimado (log area favelada)", y = NULL,
       title = "Comparacao de Estimadores -- DiD Municipal MapBiomas")
ggsave(file.path(RES, "nb08_comparacao_estimadores.png"), p_comp, width = 9, height = 4.5, dpi = 150)

## 4. RDD — Descontinuidade no Corte de 50.000 Habitantes (04) ---------------------------
cat(strrep("=", 72), "\n")
cat("TABELA 2 -- RDD Sharp: Descontinuidade em 50.000 hab. sobre LOG_AREA_FAVELA\n")
cat(strrep("=", 72), "\n")
print(rdd[, .(ano, n_total, n_esq, n_dir, bw_otimo, coef, se, p_valor)])

p_rdd <- ggplot(rdd, aes(x = ano, y = coef)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.8) +
  geom_ribbon(aes(ymin = coef - 1.96 * se, ymax = coef + 1.96 * se), alpha = 0.2, fill = "steelblue") +
  geom_line(color = "steelblue", linewidth = 1.2) + geom_point(color = "steelblue", size = 3, shape = 15) +
  scale_x_continuous(breaks = rdd$ano) +
  labs(title = "RDD -- Coeficiente tau no Corte de 50.000 hab. (todos os anos, n.s.)",
       x = "Ano", y = "tau estimado (log area favelada)")
ggsave(file.path(RES, "nb08_rdd.png"), p_rdd, width = 9, height = 4, dpi = 150)

## 5. Robustez: Qualidade de Dados (06 + 07) ----------------------------------------------
cat(strrep("=", 72), "\n")
cat("TABELA 3 -- Robustez do TWFE a Problemas de Qualidade de Dados (07)\n")
cat(strrep("=", 72), "\n")
print(qualidade)
att_col <- "ATT (log)"
cat(sprintf("\nFaixa de variacao do ATT entre as 4 especificacoes: %.5f a %.5f\n",
            min(qualidade[[att_col]]), max(qualidade[[att_col]])))

## 6. Sintese quantitativa final -----------------------------------------------------------
cat(strrep("=", 90), "\n")
cat("TABELA 4 -- Sintese de Resultados: Impacto do MCMV sobre Favelizacao Municipal (MapBiomas)\n")
cat(strrep("=", 90), "\n")
df_sintese <- comparativa[, .(Analise = "DiD", Estimador, ATT, SE, p, sig)]
df_sintese_rdd <- data.table(Analise = "RDD", Estimador = "Sharp, corte 50k hab. (todos os anos)",
                              ATT = NA_real_, SE = NA_real_, p = NA_real_, sig = "n.s.")
df_sintese_final <- rbind(df_sintese, df_sintese_rdd, fill = TRUE)
print(df_sintese_final)
fwrite(df_sintese_final, file.path(RES, "nb08_sintese_final.csv"))

cat("\nLegenda: *** p<0.01  ** p<0.05  * p<0.10  n.s. nao significativo\n")
cat("ATT em log(1 + area favelada km2)\n")

cat("\n08_sintese_resultados_did_rdd.R concluido.\n")
