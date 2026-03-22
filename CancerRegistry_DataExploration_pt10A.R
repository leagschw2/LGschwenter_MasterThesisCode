
###############################
#
# Purpose: Running MICE Imputation
# Name: Lea Gschwenter
#
###############################


# ----------------------- MICE IMPUTATION  ----------------------- #

# Number of Imputed Datasets: 5
# Maximum iterations: 20

# Reproducibility + Time to run MICE
set.seed(123)
start_time <- Sys.time()


methods["pt"] <- "rf"
methods["pn"] <- "rf"
methods["pathsize"] <- "rf"

# Run MICE
imp <- mice(
  data = df_for_mice,
  m = 5,                          # 5 imputed datasets
  method = methods,               # Specified Methods
  predictorMatrix = pred_matrix,  # Predictor matrix
  maxit = 20,                     # 20 iterations
  seed = 123,                     # Reproducibility
  printFlag = TRUE                # Progress Printed
)

# Record end time
end_time <- Sys.time()
time_taken <- difftime(end_time, start_time, units = "mins")


## Checking Convergence ##
plot(imp, main = "MICE Convergence Diagnostic")



# ----------------------- QUALITY OF IMPUTATION  ----------------------- #

stripplot(imp)
bwplot(imp)
densityplot(imp)

vars_to_check <- c("pathsize", "pt", "pn", "lymph", "ven")


check_categorical <- function(imp_obj, var_name) {
  
  if (!(var_name %in% names(imp_obj$imp)) || length(imp_obj$imp[[var_name]]) == 0) {
    cat("No imputations for", var_name, "\n")
    return(NULL)
  }
  
  # Get observed data
  obs_data <- imp_obj$data[[var_name]][!is.na(imp_obj$data[[var_name]])]
  obs_table <- table(obs_data) / length(obs_data)
  
  # Get imputed data from all m datasets
  imp_data <- do.call(c, lapply(1:imp_obj$m, function(i) {
    imp_obj$imp[[var_name]][, i]
  }))
  imp_table <- table(imp_data) / length(imp_data)
  
  # Combine for comparison
  comparison <- data.frame(
    Category = names(obs_table),
    Observed = as.numeric(obs_table),
    Imputed = as.numeric(imp_table[names(obs_table)])
  )
  
  print(comparison)
  
  # Visual comparison
  comparison_long <- tidyr::pivot_longer(comparison, 
                                         cols = c(Observed, Imputed),
                                         names_to = "Type",
                                         values_to = "Proportion")
  
  p <- ggplot(comparison_long, aes(x = Category, y = Proportion, fill = Type)) +
    geom_bar(stat = "identity", position = "dodge") +
    theme_minimal() +
    labs(title = paste("Distribution Comparison:", var_name),
         x = var_name, y = "Proportion") +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  
  print(p)
  return(comparison)
}

# Check categorical variables
check_categorical(imp, "pt")
check_categorical(imp, "pn")
check_categorical(imp, "grd")
check_categorical(imp, "tt1")
check_categorical(imp, "her2rec")
check_categorical(imp, "lymph")
check_categorical(imp, "ven")




check_numerical <- function(imp_obj, var_name) {
  # 0) sanity
  if (!var_name %in% names(imp_obj$data)) {
    cat("Variable not found in imp$data:", var_name, "\n"); return(NULL)
  }
  has_imps <- var_name %in% names(imp_obj$imp) && nrow(imp_obj$imp[[var_name]]) > 0
  if (!has_imps) {
    cat("No imputations for", var_name, "\n"); return(NULL)
  }
  
  # 1) observed / imputed vectors
  obs_full <- imp_obj$data[[var_name]]
  obs_vals <- obs_full[!is.na(obs_full)]
  
  imp_vals <- unlist(lapply(seq_len(imp_obj$m), function(i) imp_obj$imp[[var_name]][, i]))
  
  # 2) numeric vs categorical
  if (is.numeric(obs_full)) {
    # ---- numeric: density plot ----
    df_plot <- tibble(
      value = c(obs_vals, imp_vals),
      group = factor(c(rep("Observed", length(obs_vals)),
                       rep("Imputed",  length(imp_vals))),
                     levels = c("Imputed","Observed")) # fixes colors
    )
    
    med_obs <- if (length(obs_vals)) median(obs_vals) else NA_real_
    med_imp <- if (length(imp_vals)) median(imp_vals) else NA_real_
    
    p <- ggplot(df_plot, aes(x = value, fill = group, color = group)) +
      geom_density(alpha = 0.3, na.rm = TRUE) +
      { if (!is.na(med_obs)) geom_vline(xintercept = med_obs, linetype = "dashed",
                                        linewidth = 0.7, color = "#1F78B4") } +
      { if (!is.na(med_imp)) geom_vline(xintercept = med_imp, linetype = "dotted",
                                        linewidth = 0.7, color = "#E74C3C") } +
      scale_fill_manual(values = c(Imputed="#E74C3C", Observed="#1F78B4")) +
      scale_color_manual(values = c(Imputed="#E74C3C", Observed="#1F78B4")) +
      labs(title = paste("Distribution of", var_name),
           subtitle = "Observed (dashed) vs Imputed (dotted)",
           x = var_name, y = "Density") +
      theme_minimal() + theme(legend.position = "bottom")
    print(p)
    
    # tiny summary table
    out <- tibble(stat = c("n_observed","n_imputed","median_observed","median_imputed"),
                  value = c(length(obs_vals), length(imp_vals), med_obs, med_imp))
    return(invisible(out))
    
  } else {
    # ---- categorical: proportion bar plot ----
    # align levels (union)
    obs_fac <- if (is.factor(obs_full)) factor(obs_vals, levels = levels(obs_full))
    else factor(obs_vals)
    imp_fac <- if (is.factor(obs_full)) factor(imp_vals, levels = levels(obs_full))
    else factor(imp_vals)
    
    cats <- union(levels(obs_fac), levels(imp_fac))
    obs_tab <- prop.table(table(factor(obs_fac, levels = cats)))
    imp_tab <- prop.table(table(factor(imp_fac, levels = cats)))
    
    comparison <- tibble(
      Category = cats,
      Observed = as.numeric(obs_tab),
      Imputed  = as.numeric(imp_tab)
    )
    
    comp_long <- pivot_longer(comparison, c(Observed, Imputed),
                              names_to = "Type", values_to = "Proportion")
    
    p <- ggplot(comp_long, aes(x = Category, y = Proportion, fill = Type)) +
      geom_bar(stat = "identity", position = "dodge") +
      scale_fill_manual(values = c(Imputed="#E74C3C", Observed="#1F78B4")) +
      labs(title = paste("Distribution Comparison:", var_name),
           x = var_name, y = "Proportion") +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "bottom")
    print(p)
    
    return(invisible(comparison))
  }
}

check_numerical(imp, "pathsize")
check_numerical(imp, "pr_pct")
check_numerical(imp, "er_pct")
check_numerical(imp, "time_dx_to_tx")


##### Creating Final Dataset #####
df_imputed_final <- train_imputed #dim = 5913

cols_to_add <- setdiff(names(train_df), names(df_imputed_final))
df_imputed_final <- cbind(df_imputed_final, train_df[, cols_to_add, drop = FALSE])
df_imputed_final <- df_imputed_final[, c("patid", "tumid", setdiff(names(df_imputed_final), c("patid", "tumid")))]

write.csv(df_imputed_final,
          file = "~/Desktop/df_imputed_final.csv",
          row.names = FALSE)
