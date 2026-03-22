###############################
#
# Purpose: Missingness Pattern Analysis (pre-imputation)
# Name: Lea Gschwenter
#
###############################

library(dplyr)
library(ggplot2)

# Variables to exclude from analysis
exclude_vars <- c("stg_from_cm", "relapse_age", "relapse_year", "patid", "tumid",
                  "mph_org", "tt1_org", "tt2_org", 'tt1_code_chr', "tt1_group_label",
                  "tt2_code_chr", "tt2_group_label", "mph_code", "mph_group_label",
                  "outcome")
analysis_vars <- setdiff(names(df_patient), exclude_vars)
df_analysis <- df_patient[, analysis_vars, drop = FALSE]
names(df_analysis)

# ----------------------------- Missingness vs Outcome -------------------------------- #

# Investigating whether missingness itself is related to outcome relapse
# Helps to understand if data is MAR
# Creates a dataframe where for each variable:
# (1) How much data is missing (n and %), (2) Relapse rate when data is missing vs. observed
# (3) The difference between these rates, (4) Whether this difference is statistically significant

# Convert outcome to numeric 0/1
outcome_numeric <- as.numeric(as.character(df_analysis$outcome5))

outcome_results <- list()

for (var in analysis_vars) {
  if (var == "outcome") next
  
  x <- df_analysis[[var]]
  
  # Skip if no missing values
  if (all(!is.na(x))) next
  
  # Create missing indicator
  is_missing <- is.na(x)
  
  # Calculate mean outcome for missing vs observed
  outcome_rate_missing <- mean(outcome_numeric[is_missing], na.rm = TRUE)
  outcome_rate_observed <- mean(outcome_numeric[!is_missing], na.rm = TRUE)
  
  # Chi-square test for statistical significance
test_result <- tryCatch({
  chisq.test(table(is_missing, outcome_numeric))
}, error = function(e) NULL, warning = function(w) NULL)

p_value <- if (!is.null(test_result)) test_result$p.value else NA
  
  outcome_results[[var]] <- data.frame(
    variable = var,
    n_missing = sum(is_missing),
    pct_missing = 100 * mean(is_missing),
    outcome_rate_missing = outcome_rate_missing,
    outcome_rate_observed = outcome_rate_observed,
    outcome_diff = outcome_rate_missing - outcome_rate_observed,
    p_value = p_value,
    significant = ifelse(!is.na(p_value), ifelse(p_value < 0.05, "Yes", "No"), NA),
    stringsAsFactors = FALSE
  )
}

# Combine results
outcome_df <- bind_rows(outcome_results) %>%
  arrange(desc(abs(outcome_diff)))

View(outcome_df)


# Plot
outcome_df %>%
  filter(pct_missing > 5) %>%
  ggplot(aes(x = reorder(variable, outcome_diff))) +
  geom_point(aes(y = outcome_rate_missing), color = "red", size = 3) +
  geom_point(aes(y = outcome_rate_observed), color = "blue", size = 3) +
  geom_segment(aes(xend = variable, y = outcome_rate_observed, yend = outcome_rate_missing), 
               color = "gray") +
  labs(title = "Outcome Rate: Missing (red) vs Observed (blue)", 
       x = "Variable", y = "Outcome Rate (proportion with relapse)") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))


# ============================================================================ #
#                 Missingness vs. Other Observed Variables Analysis           #
# ============================================================================ #

# Whether missingness in each variable is associated with the values of other observed variables.
# Answers: What predicts missingness?

# ----------------------------- Helper Functions ----------------------------- #

# Safe statistical functions
safe_mean <- function(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
safe_median <- function(x) if (all(is.na(x))) NA_real_ else median(x, na.rm = TRUE)
safe_sd <- function(x) if (all(is.na(x))) NA_real_ else sd(x, na.rm = TRUE)

# Safe t-test wrapper
# Compares continuous variable values between two groups: "missing" vs. "observed"
# ie. Does age differ between patients who have missing er vs. those who don't?
t_test_safe <- function(x, group) {
  # Remove NAs
  valid_idx <- !is.na(x) & !is.na(group)
  x_valid <- x[valid_idx]
  group_valid <- group[valid_idx]
  
  # Check if we have enough data in both groups
  if (length(unique(group_valid)) < 2) {
    return(list(statistic = NA, p.value = NA, 
                mean_group1 = NA, mean_group2 = NA,
                warning = "Less than 2 groups"))
  }
  
  # Check sample sizes
  n_per_group <- table(group_valid)
  if (any(n_per_group < 2)) {
    return(list(statistic = NA, p.value = NA,
                mean_group1 = NA, mean_group2 = NA,
                warning = "Insufficient sample size"))
  }
  
  tryCatch({
    result <- t.test(x_valid ~ group_valid)
    groups <- unique(group_valid)
    list(
      statistic = result$statistic,
      p.value = result$p.value,
      mean_group1 = mean(x_valid[group_valid == groups[1]], na.rm = TRUE),
      mean_group2 = mean(x_valid[group_valid == groups[2]], na.rm = TRUE),
      warning = NULL
    )
  }, error = function(e) {
    list(statistic = NA, p.value = NA,
         mean_group1 = NA, mean_group2 = NA,
         warning = e$message)
  })
}

# Safe Fisher's exact test wrapper
# Tests association between categorical variables and missingness
fisher_test_safe <- function(x, y) {
  tab <- table(x, y, useNA = "no")
  
  # Check table validity
  if (any(dim(tab) == 0) || any(dim(tab) < 2)) {
    return(list(p.value = NA, warning = "Invalid table dimensions"))
  }
  
  # Check if any row/column is all zeros
  if (any(rowSums(tab) == 0) || any(colSums(tab) == 0)) {
    return(list(p.value = NA, warning = "Empty row or column"))
  }
  
  tryCatch({
    result <- fisher.test(tab)
    list(p.value = result$p.value, warning = NULL)
  }, error = function(e) {
    # Fisher's can fail with large tables, try chi-square
    tryCatch({
      chisq_result <- chisq.test(tab)
      list(p.value = chisq_result$p.value, 
           warning = "Used chi-square (Fisher's failed)")
    }, error = function(e2) {
      list(p.value = NA, warning = paste("Both tests failed:", e$message))
    })
  })
}

# ----------------------------- Main Analysis -------------------------------- #

# 1) Creates a missingness indicator (TRUE/FALSE)
# 2) Tests this indicator against every other variable in the dataset
#
# Also calcualtes effect size (Cohen's d (cont) + Cramér's V (cat))

analyze_missingness_vs_observed <- function(df, 
                                            vars_with_missing,
                                            continuous_vars,
                                            categorical_vars,
                                            p_threshold = 0.05,
                                            effect_size_threshold = 0.1) {
  
  # Combine all variables to test against
  all_vars_to_compare <- c(continuous_vars, categorical_vars)
  
  message(paste("Analyzing", length(vars_with_missing), "variables with missing data"))
  message(paste("  -", length(continuous_vars), "continuous variables"))
  message(paste("  -", length(categorical_vars), "categorical variables"))
  message(paste("Against", length(all_vars_to_compare), "total variables"))
  
  # Store all results
  all_results <- list()
  result_counter <- 1
  
  # For each variable with missing data
  for (var_missing in vars_with_missing) {
    
    # Create missingness indicator
    missing_indicator <- is.na(df[[var_missing]])
    n_missing <- sum(missing_indicator)
    pct_missing <- 100 * mean(missing_indicator)
    
    message(paste("\nAnalyzing missingness in:", var_missing, 
                  sprintf("(%d missing, %.1f%%)", n_missing, pct_missing)))
    
    # Compare against all other variables
    for (var_observed in all_vars_to_compare) {
      
      # Skip if same variable or if observed variable is all missing
      if (var_missing == var_observed || all(is.na(df[[var_observed]]))) {
        next
      }
      
      # Determine variable type based on provided lists
      if (var_observed %in% continuous_vars) {
        # CONTINUOUS VARIABLE: Use t-test
        test_result <- t_test_safe(df[[var_observed]], missing_indicator)
        
        # Calculate effect size (Cohen's d approximation)
        if (!is.na(test_result$mean_group1) && !is.na(test_result$mean_group2)) {
          pooled_sd <- sd(df[[var_observed]], na.rm = TRUE)
          if (!is.na(pooled_sd) && pooled_sd > 0) {
            effect_size <- abs(test_result$mean_group1 - test_result$mean_group2) / pooled_sd
          } else {
            effect_size <- NA
          }
        } else {
          effect_size <- NA
        }
        
        all_results[[result_counter]] <- data.frame(
          var_with_missing = var_missing,
          var_observed = var_observed,
          var_observed_type = "continuous",
          n_missing = n_missing,
          pct_missing = pct_missing,
          mean_when_missing = test_result$mean_group1,
          mean_when_observed = test_result$mean_group2,
          difference = test_result$mean_group1 - test_result$mean_group2,
          test_statistic = test_result$statistic,
          p_value = test_result$p.value,
          effect_size = effect_size,
          warning = ifelse(is.null(test_result$warning), "", test_result$warning),
          stringsAsFactors = FALSE
        )
        
      } else if (var_observed %in% categorical_vars) {
        # CATEGORICAL VARIABLE: Use Fisher's exact test
        test_result <- fisher_test_safe(df[[var_observed]], missing_indicator)
        
        # Calculate Cramér's V as effect size
        if (!is.na(test_result$p.value)) {
          tab <- table(df[[var_observed]], missing_indicator, useNA = "no")
          if (nrow(tab) > 0 && ncol(tab) > 0) {
            chi_sq <- suppressWarnings(chisq.test(tab, correct = FALSE)$statistic)
            n <- sum(tab)
            cramers_v <- sqrt(chi_sq / (n * (min(dim(tab)) - 1)))
          } else {
            cramers_v <- NA
          }
        } else {
          cramers_v <- NA
        }
        
        all_results[[result_counter]] <- data.frame(
          var_with_missing = var_missing,
          var_observed = var_observed,
          var_observed_type = "categorical",
          n_missing = n_missing,
          pct_missing = pct_missing,
          mean_when_missing = NA,  # Not applicable
          mean_when_observed = NA,  # Not applicable
          difference = NA,  # Not applicable
          test_statistic = NA,
          p_value = test_result$p.value,
          effect_size = cramers_v,
          warning = ifelse(is.null(test_result$warning), "", test_result$warning),
          stringsAsFactors = FALSE
        )
      }
      
      result_counter <- result_counter + 1
    }
  }
  
  # Combine all results
  results_df <- bind_rows(all_results)
  
  # Add significance flags
  results_df <- results_df %>%
    mutate(
      significant = ifelse(is.na(p_value), NA, p_value < p_threshold),
      large_effect = ifelse(is.na(effect_size), NA, effect_size > effect_size_threshold)
    ) %>%
    arrange(p_value, desc(abs(effect_size)))
  
  return(results_df)
}

# ----------------------------- Visualization -------------------------------- #

plot_significant_associations <- function(results_df, top_n = 20) {
  
  # Filter to significant results and top N
  sig_results <- results_df %>%
    filter(!is.na(p_value) & p_value < 0.05) %>%
    arrange(p_value) %>%
    head(top_n)
  
  if (nrow(sig_results) == 0) {
    message("No significant associations found to plot")
    return(NULL)
  }
  
  # Create interaction variable for plotting
  sig_results <- sig_results %>%
    mutate(
      association = paste(var_with_missing, "→", var_observed),
      neg_log_p = -log10(p_value)
    )
  
  # Plot
  p <- ggplot(sig_results, aes(x = reorder(association, neg_log_p), 
                               y = neg_log_p,
                               fill = var_observed_type)) +
    geom_col() +
    geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "red") +
    coord_flip() +
    labs(
      title = "Significant Associations: Missingness vs. Observed Variables",
      subtitle = sprintf("Top %d associations (p < 0.05)", min(top_n, nrow(sig_results))),
      x = "Variable Association",
      y = "-log10(p-value)",
      fill = "Observed Variable Type"
    ) +
    theme_minimal() +
    theme(
      axis.text.y = element_text(size = 8),
      legend.position = "bottom"
    )
  
  return(p)
}

# Create heatmap of missingness patterns
plot_missingness_heatmap <- function(results_df, p_threshold = 0.05) {
  
  # Create matrix of p-values
  heatmap_data <- results_df %>%
    filter(!is.na(p_value)) %>%
    mutate(
      neg_log_p = -log10(p_value),
      neg_log_p = ifelse(neg_log_p > 5, 5, neg_log_p)  # Cap at 5 for visualization
    ) %>%
    select(var_with_missing, var_observed, neg_log_p)
  
  if (nrow(heatmap_data) == 0) {
    message("No data to plot in heatmap")
    return(NULL)
  }
  
  p <- ggplot(heatmap_data, aes(x = var_observed, y = var_with_missing, 
                                fill = neg_log_p)) +
    geom_tile(color = "white") +
    scale_fill_gradient2(
      low = "white", 
      mid = "yellow", 
      high = "red",
      midpoint = -log10(p_threshold),
      name = "-log10(p)"
    ) +
    labs(
      title = "Missingness Association Heatmap",
      subtitle = "Darker colors = stronger association",
      x = "Observed Variable",
      y = "Variable with Missing Data"
    ) +
    theme_minimal() +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
      axis.text.y = element_text(size = 8)
    )
  
  return(p)
}

# ----------------------------- Summary Report ------------------------------- #

create_summary_report <- function(results_df) {
  
  cat("\n")
  cat(paste(rep("=", 70), collapse = ""), "\n")
  cat("                   MISSINGNESS ANALYSIS SUMMARY\n")
  cat(paste(rep("=", 70), collapse = ""), "\n\n")
  
  # Overall statistics
  cat("OVERALL STATISTICS:\n")
  cat(sprintf("  Total associations tested: %d\n", nrow(results_df)))
  cat(sprintf("  Valid tests completed: %d\n", sum(!is.na(results_df$p_value))))
  cat(sprintf("  Significant associations (p < 0.05): %d\n", 
              sum(results_df$p_value < 0.05, na.rm = TRUE)))
  cat(sprintf("  Large effect sizes (>0.1): %d\n\n", 
              sum(results_df$effect_size > 0.1, na.rm = TRUE)))
  
  # Top significant associations
  cat("TOP 10 SIGNIFICANT ASSOCIATIONS:\n")
  cat(paste(rep("-", 70), collapse = ""), "\n")
  
  top_assoc <- results_df %>%
    filter(!is.na(p_value) & p_value < 0.05) %>%
    arrange(p_value) %>%
    head(10)
  
  if (nrow(top_assoc) > 0) {
    for (i in 1:nrow(top_assoc)) {
      row <- top_assoc[i, ]
      cat(sprintf("%d. %s (missing) ↔ %s (%s)\n", 
                  i, row$var_with_missing, row$var_observed, row$var_observed_type))
      cat(sprintf("   p-value: %.4f | Effect size: %.3f\n", 
                  row$p_value, row$effect_size))
      if (row$var_observed_type == "continuous") {
        cat(sprintf("   Mean when missing: %.3f | Mean when observed: %.3f\n", 
                    row$mean_when_missing, row$mean_when_observed))
      }
      cat("\n")
    }
  } else {
    cat("  No significant associations found.\n\n")
  }
  
  # Variables with most associations
  cat("VARIABLES WITH MOST SIGNIFICANT ASSOCIATIONS:\n")
  cat(paste(rep("-", 70), collapse = ""), "\n")
  
  var_counts <- results_df %>%
    filter(!is.na(p_value) & p_value < 0.05) %>%
    count(var_with_missing) %>%
    arrange(desc(n)) %>%
    head(10)
  
  if (nrow(var_counts) > 0) {
    for (i in 1:nrow(var_counts)) {
      cat(sprintf("  %s: %d significant associations\n", 
                  var_counts$var_with_missing[i], var_counts$n[i]))
    }
  } else {
    cat("  No variables with multiple significant associations.\n")
  }
  
  cat("\n")
}

# ========================== USAGE WITH DATA =========================== #

# Define your variables (as you have them)
test_vars <- c("birth_year", "index_age", "index_year", "exit_age", "exit_year", 
               "follow_up_age", "follow_up_year", "time_days", "time_years", "treatm_age", 
               "time_dx_to_tx", "cant", "nat", "lat", "topo", "mph", "civ", "m_detec", 
               "pathsize", "cm", "pt", "pn", "grd", "tt1", "tt2", "sfu", "er", "pr", 
               "her2rec", "lymph", "ven", "stg_filled")

# Filter to only variables with missing values
test_vars <- test_vars[sapply(test_vars, function(v) any(is.na(df_analysis[[v]])))]

# Assuming you have num_vars and cat_vars defined from previous script
# Split into continuous and categorical
continuous_vars <- intersect(test_vars, num_vars)
categorical_vars <- intersect(test_vars, cat_vars)

message(sprintf("Variables with missing data: %d", length(test_vars)))
message(sprintf("  Continuous: %d", length(continuous_vars)))
message(sprintf("  Categorical: %d", length(categorical_vars)))

# Run the analysis
results <- analyze_missingness_vs_observed(
  df = df_analysis,
  vars_with_missing = test_vars,
  continuous_vars = continuous_vars,
  categorical_vars = categorical_vars,
  p_threshold = 0.05,
  effect_size_threshold = 0.1
)

# View results
#View(results)

# Create summary report
create_summary_report(results)

# Heatmap
p2 <- plot_missingness_heatmap(results)
if (!is.null(p2)) print(p2)


