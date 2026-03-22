# ============================================================================ #
#            Temporal and Grouping Analysis of Missingness Patterns           #
# ============================================================================ #

library(dplyr)
library(ggplot2)
library(tidyr)
library(scales)

# ----------------------------- Helper Functions ----------------------------- #

# Calculate missingness rate for each variable in a group
calculate_missingness_by_group <- function(df, group_var, vars_to_check) {
  
  results <- df %>%
    group_by(!!sym(group_var)) %>%
    summarise(
      n_patients = n(),
      across(
        all_of(vars_to_check),
        list(
          n_missing = ~sum(is.na(.)),
          pct_missing = ~100 * mean(is.na(.))
        ),
        .names = "{.col}_{.fn}"
      ),
      .groups = "drop"
    )
  
  return(results)
}

# Reshape for plotting
reshape_for_plotting <- function(missingness_df, group_var) {
  
  # Get column names for pct_missing
  pct_cols <- grep("_pct_missing$", names(missingness_df), value = TRUE)
  
  # Reshape to long format
  long_df <- missingness_df %>%
    select(!!sym(group_var), n_patients, all_of(pct_cols)) %>%
    pivot_longer(
      cols = all_of(pct_cols),
      names_to = "variable",
      values_to = "pct_missing"
    ) %>%
    mutate(
      variable = gsub("_pct_missing$", "", variable)
    )
  
  return(long_df)
}

# ----------------------------- Main Analysis -------------------------------- #

analyze_missingness_temporal <- function(df, 
                                         time_var = "index_year",
                                         vars_to_analyze,
                                         min_patients_per_group = 10) {
  
  # Check if time variable exists
  if (!time_var %in% names(df)) {
    stop(paste("Variable", time_var, "not found in dataset"))
  }
  
  # Remove groups with too few patients
  group_counts <- df %>%
    count(!!sym(time_var)) %>%
    filter(n >= min_patients_per_group)
  
  df_filtered <- df %>%
    filter(!!sym(time_var) %in% group_counts[[time_var]])
  
  message(sprintf("Analyzing missingness by %s", time_var))
  message(sprintf("Number of groups: %d", nrow(group_counts)))
  message(sprintf("Total patients: %d", nrow(df_filtered)))
  
  # Calculate missingness rates
  missingness_by_time <- calculate_missingness_by_group(
    df_filtered, 
    time_var, 
    vars_to_analyze
  )
  
  return(missingness_by_time)
}

# ----------------------------- Visualizations ------------------------------- #

# Plot 1: Line plot showing missingness trends over time for all variables
plot_missingness_trends_all <- function(missingness_df, 
                                        time_var = "index_year",
                                        title = "Missingness Rates Over Time") {
  
  # Reshape data
  plot_data <- reshape_for_plotting(missingness_df, time_var)
  
  p <- ggplot(plot_data, aes(x = !!sym(time_var), y = pct_missing, 
                             group = variable, color = variable)) +
    geom_line(alpha = 0.6, linewidth = 0.8) +
    geom_point(alpha = 0.4, size = 1) +
    labs(
      title = title,
      subtitle = sprintf("All variables tracked over time (n=%d variables)", 
                         length(unique(plot_data$variable))),
      x = time_var,
      y = "% Missing",
      color = "Variable"
    ) +
    scale_y_continuous(labels = percent_format(scale = 1)) +
    theme_minimal() +
    theme(
      legend.position = "none",  # Too many variables for legend
      plot.title = element_text(face = "bold", size = 14),
      axis.text = element_text(size = 10)
    )
  
  return(p)
}

# Plot 2: Focus on high-missingness variables with legend
plot_missingness_trends_top <- function(missingness_df, 
                                        time_var = "index_year",
                                        top_n = 10) {
  
  # Reshape data
  plot_data <- reshape_for_plotting(missingness_df, time_var)
  
  # Identify top variables by average missingness
  top_vars <- plot_data %>%
    group_by(variable) %>%
    summarise(avg_missing = mean(pct_missing, na.rm = TRUE)) %>%
    arrange(desc(avg_missing)) %>%
    head(top_n) %>%
    pull(variable)
  
  plot_data_top <- plot_data %>%
    filter(variable %in% top_vars)
  
  p <- ggplot(plot_data_top, aes(x = !!sym(time_var), y = pct_missing, 
                                 group = variable, color = variable)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    labs(
      title = sprintf("Top %d Variables with Highest Missingness", top_n),
      subtitle = "Tracking changes over time",
      x = time_var,
      y = "% Missing",
      color = "Variable"
    ) +
    scale_y_continuous(labels = percent_format(scale = 1)) +
    theme_minimal() +
    theme(
      legend.position = "right",
      plot.title = element_text(face = "bold", size = 14)
    )
  
  return(p)
}

# Plot 3: Heatmap of missingness over time
plot_missingness_heatmap_time <- function(missingness_df, 
                                          time_var = "index_year") {
  
  # Reshape data
  plot_data <- reshape_for_plotting(missingness_df, time_var)
  
  # Order variables by average missingness
  var_order <- plot_data %>%
    group_by(variable) %>%
    summarise(avg_missing = mean(pct_missing, na.rm = TRUE)) %>%
    arrange(desc(avg_missing)) %>%
    pull(variable)
  
  plot_data$variable <- factor(plot_data$variable, levels = var_order)
  
  p <- ggplot(plot_data, aes(x = !!sym(time_var), y = variable, fill = pct_missing)) +
    geom_tile(color = "white", linewidth = 0.5) +
    scale_fill_gradient2(
      low = "white",
      mid = "orange", 
      high = "darkred",
      midpoint = 50,
      name = "% Missing",
      labels = percent_format(scale = 1)
    ) +
    labs(
      title = "Missingness Heatmap Over Time",
      subtitle = "Variables ordered by average missingness (highest at top)",
      x = time_var,
      y = "Variable"
    ) +
    theme_minimal() +
    theme(
      axis.text.y = element_text(size = 8),
      plot.title = element_text(face = "bold", size = 14)
    )
  
  return(p)
}

# Plot 4: Sample size over time (to contextualize missingness)
plot_sample_size_over_time <- function(missingness_df, time_var = "index_year") {
  
  p <- ggplot(missingness_df, aes(x = !!sym(time_var), y = n_patients)) +
    geom_col(fill = "steelblue", alpha = 0.7) +
    geom_text(aes(label = n_patients), vjust = -0.5, size = 3) +
    labs(
      title = "Number of Patients by Year",
      subtitle = "Context for interpreting missingness trends",
      x = time_var,
      y = "Number of Patients"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14)
    )
  
  return(p)
}

# ----------------------------- Summary Statistics --------------------------- #

create_temporal_summary <- function(missingness_df, 
                                    time_var = "index_year") {
  
  cat("\n")
  cat(paste(rep("=", 70), collapse = ""), "\n")
  cat("           TEMPORAL MISSINGNESS ANALYSIS SUMMARY\n")
  cat(paste(rep("=", 70), collapse = ""), "\n\n")
  
  # Overall statistics
  years <- missingness_df[[time_var]]
  cat(sprintf("Time period: %d to %d\n", min(years), max(years)))
  cat(sprintf("Total patients: %d\n\n", sum(missingness_df$n_patients)))
  
  # Get all pct_missing columns
  pct_cols <- grep("_pct_missing$", names(missingness_df), value = TRUE)
  
  # Calculate overall average missingness
  overall_avg <- missingness_df[, pct_cols] %>%
    summarise(across(everything(), ~mean(., na.rm = TRUE))) %>%
    unlist() %>%
    mean()
  
  cat(sprintf("Average missingness across all variables and time: %.1f%%\n\n", overall_avg))
  
  # Variables with highest average missingness
  cat("VARIABLES WITH HIGHEST AVERAGE MISSINGNESS:\n")
  cat(paste(rep("-", 70), collapse = ""), "\n")
  
  avg_missingness <- data.frame(
    variable = gsub("_pct_missing$", "", pct_cols),
    avg_missing = colMeans(missingness_df[, pct_cols], na.rm = TRUE)
  ) %>%
    arrange(desc(avg_missing)) %>%
    head(10)
  
  for (i in 1:nrow(avg_missingness)) {
    cat(sprintf("%2d. %s: %.1f%%\n",
                i, avg_missingness$variable[i], avg_missingness$avg_missing[i]))
  }
  
  # Variables with lowest missingness
  cat("\nVARIABLES WITH LOWEST AVERAGE MISSINGNESS:\n")
  cat(paste(rep("-", 70), collapse = ""), "\n")
  
  low_missingness <- data.frame(
    variable = gsub("_pct_missing$", "", pct_cols),
    avg_missing = colMeans(missingness_df[, pct_cols], na.rm = TRUE)
  ) %>%
    arrange(avg_missing) %>%
    head(10)
  
  for (i in 1:nrow(low_missingness)) {
    cat(sprintf("%2d. %s: %.1f%%\n",
                i, low_missingness$variable[i], low_missingness$avg_missing[i]))
  }
  
  cat("\n")
}


# ========================== USAGE EXAMPLE ================================== #

# Define variables to analyze
test_vars <- c("treatm_age", "time_dx_to_tx", "cant", "nat", "lat", "topo", 
               "mph", "civ", "m_detec", "pathsize", "cm", "pt", "pn", "grd", 
               "tt1", "tt2", "sfu", "er_pct", "pr_pct", "her2rec", "lymph", "ven", 
               "stg_filled", "y_ptnm")

# 1. ANALYZE BY INDEX_YEAR (most important)
missingness_by_year <- analyze_missingness_temporal(
  df = df_analysis,
  time_var = "index_year",
  vars_to_analyze = test_vars,
  min_patients_per_group = 10
)

# View the data
View(missingness_by_year)

# Create summary
create_temporal_summary(missingness_by_year, time_var = "index_year")

# Create all plots
p1 <- plot_missingness_trends_all(missingness_by_year, time_var = "index_year")
print(p1)

p2 <- plot_missingness_trends_top(missingness_by_year, 
                                  time_var = "index_year",
                                  top_n = 10)
print(p2)

p3 <- plot_missingness_heatmap_time(missingness_by_year, time_var = "index_year")
print(p3)

p4 <- plot_sample_size_over_time(missingness_by_year, time_var = "index_year")
print(p4)


# 2. ANALYZE BY BIRTH_YEAR
missingness_by_birth <- analyze_missingness_temporal(
  df = df_analysis,
  time_var = "birth_year",
  vars_to_analyze = test_vars,
  min_patients_per_group = 50  # Higher threshold for birth year
)

p_birth <- plot_missingness_trends_top(missingness_by_birth, 
                                       time_var = "birth_year",
                                       top_n = 10)
print(p_birth)


############################

# Create era variable
df_analysis <- df_analysis %>%
  mutate(era = case_when(
    index_year < 2012 ~ "Pre-2012",
    index_year >= 2012 & index_year < 2015 ~ "Transition",
    index_year >= 2015 ~ "Modern"
  ))

# ----- Test 1: Continuous Variables -----
# For observed cases only, check if distributions differ by era

num_vars <- c("birth_year", "index_age", "index_year", "exit_age",
              "exit_year", "follow_up_age", "follow_up_year", "time_days",
              "time_years", "treatm_age", "time_dx_to_tx", "pathsize",
              "er_pct", "pr_pct")

for (var in num_vars) {
  # Only look at observed (non-missing) cases
  observed_data <- df_analysis %>%
    filter(!is.na(!!sym(var)))
  
  # Summary by era
  summary_by_era <- observed_data %>%
    group_by(era) %>%
    summarise(
      n = n(),
      mean = mean(!!sym(var), na.rm = TRUE),
      median = median(!!sym(var), na.rm = TRUE),
      sd = sd(!!sym(var), na.rm = TRUE)
    )
  
  print(paste("\n===", var, "==="))
  print(summary_by_era)
  
  # Statistical test (ANOVA)
  if (nrow(observed_data) > 0 && length(unique(observed_data$era)) > 1) {
    anova_result <- aov(as.formula(paste(var, "~ era")), data = observed_data)
    print(summary(anova_result))
  }
  
  # Visualization
  p <- ggplot(observed_data, aes(x = era, y = !!sym(var), fill = era)) +
    geom_boxplot() +
    labs(title = paste(var, "distribution by era (observed cases only)"),
         subtitle = "Testing if underlying distribution is stable") +
    theme_minimal()
  print(p)
}

# ----- Test 2: Categorical Variables -----
categorical_vars <- c("ven", "lymph", "grd", "pt", "pn")

for (var in categorical_vars) {
  observed_data <- df_analysis %>%
    filter(!is.na(!!sym(var)))
  
  # Proportion table
  prop_table <- observed_data %>%
    group_by(era, !!sym(var)) %>%
    summarise(n = n(), .groups = "drop") %>%
    group_by(era) %>%
    mutate(pct = 100 * n / sum(n))
  
  print(paste("\n===", var, "==="))
  print(prop_table)
  
  # Chi-square test
  if (nrow(observed_data) > 0) {
    chisq_result <- chisq.test(table(observed_data$era, observed_data[[var]]))
    print(chisq_result)
  }
  
  # Visualization
  p <- ggplot(prop_table, aes(x = era, y = pct, fill = !!sym(var))) +
    geom_col(position = "fill") +
    scale_y_continuous(labels = scales::percent_format(scale = 1)) +
    labs(title = paste(var, "distribution by era (observed cases only)"),
         subtitle = "Testing if underlying proportions are stable") +
    theme_minimal()
  print(p)
}

# ----- Test 3: Outcome Rate by Era -----
# Critical: is relapse rate stable over time?
outcome_by_era <- df_analysis %>%
  group_by(era) %>%
  summarise(
    n = n(),
    relapse_rate = mean(outcome5, na.rm = TRUE),
    .groups = "drop"
  )

print("\n=== OUTCOME (RELAPSE) RATE BY ERA ===")
print(outcome_by_era)

# Chi-square test
chisq.test(table(df_analysis$era, df_analysis$outcome5))

####################

test_vars <- c("treatm_age", "time_dx_to_tx", "nat", "lat", "topo", 
               "mph", "civ", "m_detec", "pathsize", "cm", "pt", "pn", "grd", 
               "tt1", "tt2", "sfu", "er_pct", "pr_pct", "her2rec", "lymph", "ven", 
               "stg_filled", "y_ptnm")

# 3. ANALYZE BY CANT (Canton)
missingness_by_cant <- calculate_missingness_by_group(
  df = df_analysis,
  group_var = "cant",
  vars_to_check = test_vars
)

# Reshape for visualization
cant_long <- reshape_for_plotting(missingness_by_cant, "cant")

# Plot: Heatmap by canton
p_cant <- ggplot(cant_long, aes(x = cant, y = variable, fill = pct_missing)) +
  geom_tile(color = "white") +
  scale_fill_gradient2(
    low = "white",
    mid = "orange",
    high = "darkred",
    midpoint = 25,
    name = "% Missing"
  ) +
  labs(
    title = "Missingness Rates by Canton",
    subtitle = "Identifying regional differences in data completeness",
    x = "Canton",
    y = "Variable"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text.y = element_text(size = 8)
  )
print(p_cant)

