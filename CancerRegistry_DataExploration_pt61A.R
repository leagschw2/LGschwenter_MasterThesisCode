

###############################
#
# Purpose: Naive Exploration pt.5.1!
# Name: Lea Gschwenter
# Naive Model, Logistic with observed data
#
###############################

# DF of patients before limiting the time-window to 5 years
df_patient_original <- df_patient

# Predictors
numeric_vars <- c(
  "pathsize", "time_dx_to_tx", "index_age", "pr_pct", "er_pct"
)

nominal_vars <- c(
  "lat","topo","mph",
  "tt1","tt2", "lymph","ven", "her2rec", 
  "sfu", "m_detec", "cm"
)

ordinal_vars <- c("pt","pn","stg_filled","grd")

all_predictors <- c(numeric_vars, nominal_vars, ordinal_vars)

str(df_patient[,all_predictors])

## Checking Variables ##
table(df_patient$lat)
table(df_patient$her2rec)
hist(df_patient$follow_up_age)
hist(df_patient$time_dx_to_tx)
summary(df_patient$time_dx_to_tx)
table(df_patient$cant)
table(df_patient$cant[df_patient$outcome == 1])
#View(rel_pairs) # Dataframe of Relapse Patients + when relapse occured
hist(rel_pairs$time_years)

df_patient <- df_patient %>%
  mutate(
    m_detec = as.character(m_detec),
    m_detec = case_when(
      m_detec %in% c("3", "4") ~ "3",   # merge 3 + 4 → 3
      TRUE ~ m_detec
    ),
    m_detec = factor(m_detec)          # re-factor
  )

# ----------------------------- NA RELAPSE_YEAR INVESTIGATION -------------------------------- #

# 1. Investigating Patients where relapse_year = NA
missing_relapse_patids <- rel_pairs %>% # 8 patients
  filter(is.na(relapse_year)) %>%
  pull(patid)

patients_to_investigate <- df_patient %>%
  filter(patid %in% missing_relapse_patids)

#View(patients_to_investigate[,c(1,3,6,8,10,12,14,32)]) # Follow-up year ≠ Relapse year, so best to exclude patients

####### ######### ?????
# NEED TO REMOVE THESE PATIENTS?
##### ##### ???????????

# 2. Choosing Time Window for Relapse
rel_pairs_complete <- rel_pairs %>% # Only patients where relapse_year ≠ NA
  filter(!is.na(relapse_year))

time_windows <- c(1,2,3,5,7,10,12,15)
capture_analysis <- data.frame(
  time_window = time_windows,
  n_relapses = sapply(time_windows, function(t) {
    sum(rel_pairs_complete$time_years <= t)
  }),
  proportion = sapply(time_windows, function(t) {
    sum(rel_pairs_complete$time_years <= t) / nrow(rel_pairs_complete)
  })
)

capture_analysis$excluded <- nrow(rel_pairs_complete) - capture_analysis$n_relapses
print(capture_analysis)

# Visualize Distribtuion
ggplot(rel_pairs_complete, aes(x = time_years)) +
  geom_histogram(binwidth = 1, fill = "steelblue", color = "black", alpha = 0.7) +
  geom_vline(xintercept = 14, color = "red", linetype = "dashed", linewidth = 1) +
  annotate("text", x = 14, y = Inf, label = "14 years", 
           vjust = 2, hjust = -0.1, color = "red") +
  labs(title = "Distribution of Time to Relapse",
       subtitle = paste0("Red line shows proposed 14-year cutoff (n = ", 
                         nrow(rel_pairs_complete), " patients)"),
       x = "Time to Relapse (years)",
       y = "Number of Patients") +
  theme_minimal()


# Focus on a fixed 5-year follow-up window
# Only include Women diagnosed between 2010 and 2022 who:
#       - Have at least 5 years of follow-up
#       - Relapsed within 5 years
#       - Exclude patients lost to follow-up or lacking complete 5-year data


# Diagnosis between 2010 and 2022
# Event = 1 (relapse within 5 years)       relapse == 1 AND time_years <= 5
# Event = 0 (no relapse within 5 years)    relapse == 0 AND time_years >= 5
# Exclude                                  relapse == 0 & time_years < 5 (censored before 5 years)

five_year_days <- 5 * 365.25

df_5y <- df_patient %>%
  filter(!is.na(time_days)) %>%   # must have follow-up time
  mutate(
    outcome5 = case_when(
      # Relapse within 5 years
      outcome == 1 & time_days <= five_year_days ~ 1L,
      
      # No relapse and at least 5 years of follow-up
      outcome == 0 & time_days >= five_year_days ~ 0L,
      
      # Everyone else: censored <5y or relapse after 5y
      TRUE ~ NA_integer_
    )
  ) %>%
  # Keep only clearly defined 5-year outcomes
  filter(!is.na(outcome5))

# Label = 1, Relapse = 1 and follow-up ≤ 5 years
# Label = 0, Relapse = 0 and follow-up ≥ 5 years
# Label = NA, Everyone Else, (less than 5 years of follow-up without relapse, relapsed after 5 years)

dim(df_5y) # 8413   49, with relapse = 177
dim(df_patient) # 13573    48, with relapse = 326
str(df_5y)

# Convert Outcome5 to Factor
df_5y$outcome5 <- factor(df_5y$outcome5, levels = c(0,1))
str(df_5y)
table(df_5y$outcome5)

### Missingness per Variable ###
na_summary <- data.frame(
  Variable = names(df_5y),
  NA_Count = colSums(is.na(df_5y)),
  NA_Percent = round(colMeans(is.na(df_5y)) * 100, 2)
)

na_summary %>%
  dplyr::filter(NA_Count > 0) %>%
  dplyr::arrange(desc(NA_Count))

df_patient <- df_5y

# Only Keep Kanton Zurich
df_patient <- df_patient %>%
  filter(cant == 1)

table(df_patient$outcome5)
# ----------------------------- SPLITTING TRAIN-VAL-TEST DATA, NAIVE ANALYSIS -------------------------------- #
# Stratify the split on outcome5
# Stratify the split on categories; For each categorical variable, ensure at least 1 observation of each level goes to training

library(rsample)

# Keep only complete cases (patients with no NAs)
df_complete <- df_patient[, c("outcome5", all_predictors)]
df_complete <- df_complete[complete.cases(df_complete), ] # dim = 2192   24, where 86 have relapsed

# Drop Empty Levels
for (var in c(nominal_vars, ordinal_vars)) {
  df_complete[[var]] <- droplevels(df_complete[[var]])
}

str(df_complete)

# Reserving observations for training
# Critical Variables to stratify on: mph, tt1, tt2, pt, pn. Need at least 1 observation per level in training

set.seed(42)
train_prop <- 0.70
val_prop   <- 0.15
test_prop  <- 0.15


df <- df_complete %>% mutate(.row_id = dplyr::row_number())
vars_to_reserve <- c("mph", "tt1", "tt2", "pt", "pn", "stg_filled")
n_levels_to_reserve <- sum(sapply(vars_to_reserve, function(var) nlevels(df_complete[[var]]))) # 126

# helper: sample one row per non-NA level of a variable
sample_one_per_level <- function(dat, var) {
  v <- rlang::sym(var)
  dat %>%
    filter(!is.na(!!v)) %>%
    group_by(level = !!v) %>%
    slice_sample(n = 1) %>%
    ungroup() %>%
    select(.row_id)
}

# 1) Reserve ≤ one observation per level across mph/tt1/tt2 (dedup if same patient covers multiple)
reserved_ids <- vars_to_reserve %>%
  lapply(function(v) sample_one_per_level(df, v)) %>%
  bind_rows() %>%
  distinct(.row_id) %>%
  pull(.row_id)

reserved_df <- df %>% filter(.row_id %in% reserved_ids)
pool_df     <- df %>% filter(!.row_id %in% reserved_ids)

# 2) Stratified split on remaining pool (by outcome5)
trainval_prop <- train_prop + val_prop
split_1 <- initial_split(pool_df, prop = trainval_prop, strata = "outcome5")
pool_trainval <- training(split_1)
pool_test     <- testing(split_1)

p_train_within_trainval <- train_prop / (train_prop + val_prop)
split_2 <- initial_split(pool_trainval, prop = p_train_within_trainval, strata = "outcome5")
pool_train <- training(split_2)
pool_val   <- testing(split_2)

# 3) Add reserved rows into train (keep unique)
train_df <- bind_rows(pool_train, reserved_df) %>% distinct(.row_id, .keep_all = TRUE)
val_df   <- pool_val
test_df  <- pool_test



# Function to summarize split
summarize_split <- function(split_df, split_name, total_n) {
  n_total <- nrow(split_df)
  n_relapse <- sum(split_df$outcome5 == 1)
  n_no_relapse <- sum(split_df$outcome5 == 0)
  pct_total <- n_total / total_n * 100
  pct_relapse <- n_relapse / n_total * 100
  
  cat(sprintf("\n%s Set:\n", split_name))
  cat(sprintf("  Total: %d (%.1f%% of full dataset)\n", n_total, pct_total))
  cat(sprintf("  Outcome12 = 1: %d (%.1f%% of this set)\n", n_relapse, pct_relapse))
  cat(sprintf("  Outcome12 = 0: %d (%.1f%% of this set)\n", n_no_relapse, 100 - pct_relapse))
  cat(sprintf("  Imbalance ratio: 1:%.1f\n", n_no_relapse / n_relapse))
}

total_n <- nrow(df_complete)
summarize_split(train_df, "Train", total_n) # Imbalance ratio: 1:21.6, n = 1556, where relapse = 69
summarize_split(val_df, "Validation", total_n) # Imbalance ratio: 1:34.3, n = 318, where relapse = 9
summarize_split(test_df, "Test", total_n) # Imbalance ratio: 1:38.8, n = 318, where relapse = 8


# ----------------------------- FIT NAIVE MODEL ON TRAINING DATA -------------------------------- #


formula_str <- paste("outcome5 ~", paste(all_predictors, collapse = " + "))
model_formula <- as.formula(formula_str)

# Training Model
naive_model <- glm(model_formula, 
                   data = train_df, 
                   family = binomial(link = "logit"))

coef_summary <- summary(naive_model)$coefficients

# Predictions
val_pred_probs <- predict(naive_model, 
                          newdata = val_df, 
                          type = "response")


# ----------------------------- MODEL METRICS -------------------------------- #

# Converting predicted probabilities to class predictions
threshold <- 0.5
val_pred_class <- ifelse(val_pred_probs > threshold, 1, 0)

# Confusion Matrix
val_conf_matrix <- table(Predicted = val_pred_class, 
                         Actual = val_df$outcome5)

TN <- val_conf_matrix[1, 1]  # True Negatives
FP <- val_conf_matrix[2, 1]  # False Positives
FN <- val_conf_matrix[1, 2]  # False Negatives
TP <- val_conf_matrix[2, 2]  # True Positives

# Calculate metrics
val_accuracy <- (TP + TN) / (TP + TN + FP + FN) # Accuracy = 0.9684211
val_sensitivity <- TP / (TP + FN)  # Recall, True Positive Rate = 0
val_specificity <- TN / (TN + FP)  # True Negative Rate = 0.996904
val_precision <- TP / (TP + FP)    # Positive Predictive Value = 0
val_f1 <- 2 * (val_precision * val_sensitivity) / (val_precision + val_sensitivity)

