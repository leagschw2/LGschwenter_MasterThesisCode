
###############################
#
# Purpose: Splitting the Data into Train, Val, Test + Random Forest Imputation
# Name: Lea Gschwenter
#
###############################

library(magrittr)
library(missForestPredict)

df <- df_patient %>% mutate(.row_id = dplyr::row_number())
df <- df %>%
  mutate(
    m_detec = if_else(is.na(m_detec), "Unknown", as.character(m_detec)),# 50% Missing
    civ     = if_else(is.na(civ),     "Unknown", as.character(civ)), # 18.4% Missing
    sfu     = if_else(is.na(sfu),     "Unknown", as.character(sfu)), # 1.3% Missing
    y_ptnm  = if_else(is.na(y_ptnm),  "Unknown", as.character(y_ptnm)), # 82.9% Missing
    tt2     = if_else(is.na(tt2),     "Unknown", as.character(tt2)) # 8.8% Missing
  )


##### -------------------------- SPLITTING DATA ------------------------------------ #####
## 1) Drop unused levels
nominal_vars <- c("civ","lat","topo","mph","tt1","tt2","lymph","ven",
                  "outcome5","her2rec","sfu","m_detec","cm", "y_ptnm")
ordinal_vars <- c("pt","pn","stg_filled","grd")

for (var in intersect(c(nominal_vars, ordinal_vars), names(df))) {
  if (is.factor(df[[var]])) df[[var]] <- droplevels(df[[var]])
}

## 2) Reserve ≥1 observation per *non-NA* level for key variables into TRAIN
vars_to_reserve <- c("mph", "tt1", "tt2", "pt", "pn")

sample_one_per_level <- function(dat, var) {
  v <- sym(var)
  dat %>%
    filter(!is.na(!!v)) %>%
    group_by(level = !!v) %>%
    slice_sample(n = 1) %>%
    ungroup() %>%
    select(.row_id)
}

reserved_ids <- vars_to_reserve %>%
  lapply(\(v) sample_one_per_level(df, v)) %>%
  bind_rows() %>%
  distinct(.row_id) %>%
  pull(.row_id)

reserved_df <- df %>% filter(.row_id %in% reserved_ids)
pool_df     <- df %>% filter(!.row_id %in% reserved_ids)

## 3) Stratified split by outcome5 on the remaining pool
set.seed(42)
train_prop <- 0.70
val_prop   <- 0.15
test_prop  <- 0.15

trainval_prop <- train_prop + val_prop

# First: (train + val) vs test
split_1 <- initial_split(pool_df, prop = trainval_prop, strata = "outcome5")
pool_trainval <- training(split_1)
pool_test     <- testing(split_1)

# Then: train vs val within (train + val)
p_train_within_trainval <- train_prop / (train_prop + val_prop)
split_2 <- initial_split(pool_trainval, prop = p_train_within_trainval, strata = "outcome5")
pool_train <- training(split_2)
pool_val   <- testing(split_2)

## 4) Put the reserved rows into TRAIN (dedup by .row_id)
train_df <- bind_rows(pool_train, reserved_df) %>% distinct(.row_id, .keep_all = TRUE)
val_df   <- pool_val
test_df  <- pool_test

# Save to Desktop
write.csv(val_df,
          file = "~/Desktop/val_df.csv",
          row.names = FALSE)

write.csv(test_df,
          file = "~/Desktop/test_df.csv",
          row.names = FALSE)

write.csv(train_df,
          file = "~/Desktop/train_df.csv",
          row.names = FALSE)

## 6) Summaries
summarize_split <- function(split_df, split_name, total_n) {
  n_total <- nrow(split_df)
  n_relapse <- sum(split_df$outcome5 == 1, na.rm = TRUE)
  n_no_relapse <- sum(split_df$outcome5 == 0, na.rm = TRUE)
  pct_total <- n_total / total_n * 100
  pct_relapse <- ifelse(n_total > 0, n_relapse / n_total * 100, NA_real_)
  
  cat(sprintf("\n%s Set:\n", split_name))
  cat(sprintf("  Total: %d (%.1f%% of full dataset)\n", n_total, pct_total))
  cat(sprintf("  Outcome5 = 1: %d (%.1f%% of this set)\n", n_relapse, pct_relapse))
  cat(sprintf("  Outcome5 = 0: %d (%.1f%% of this set)\n", n_no_relapse, 100 - pct_relapse))
  if (n_relapse > 0) cat(sprintf("  Imbalance ratio: 1:%.1f\n", n_no_relapse / n_relapse))
}

total_n <- nrow(df)
summarize_split(train_df, "Train", total_n) # Imbalance ratio: 1:50.2, n = 5475, relapse = 107
summarize_split(val_df,   "Validation", total_n) # Imbalance ratio: 1:51.6, n = 1135, relapse = 22
summarize_split(test_df,  "Test", total_n) # Imbalance ratio: 1:40.3, n = 1129, relapse = 28


###### ------------------------- NEW MISSFOREST IMPUTATION -----------------------------######
library(magrittr)
library(missForestPredict)

df_imputeRF <- train_df

## 1) Variable type sets (same as before, but REMOVE outcome5 from nominals)
nominal_vars <- c(
  "civ","lat","topo","mph","tt1","tt2","lymph","ven",
  "her2rec","sfu","m_detec","cm","y_ptnm"
)

ordinal_vars <- c("pt","pn","stg_filled","grd")

numeric_vars <- c(
  "pathsize","time_dx_to_tx","time_days","time_years","follow_up_year",
  "follow_up_age","exit_year","index_age",
  "birth_year","pr_pct","er_pct"
)

## 2) Define which variables should NEVER be in the imputation model
##    (IDs, outcome, time vars, helper labels, etc.)
exclude_vars <- c(
  "outcome", "outcome5", "patid", "tumid", "index_year",
  "relapse_age", "relapse_year", "exit_age", "exit_year",
  "follow_up_year", "follow_up_age", "time_days", "time_years",
  "treatm_age", "icd", ".row_id",
  "mph_group_label", "mph_code",
  "tt2_group_label", "tt1_group_label", "tt2_code_chr",
  "tt1_code_chr", "tt1_org", "tt2_org", "mph_org", "nat",
  "cant"
)

## Keep only actually-present vars in exclude list
exclude_vars <- intersect(exclude_vars, names(train_df))

## All variables that WILL be imputed / used as predictors in missForest
impute_vars  <- setdiff(names(train_df), exclude_vars)

## 3) Ordinal level specification (same as you had)
pt_levels  <- c("0","1","1mi","1a","1b","1c", "2","3","4","4a","4b","4c","4d")
pn_levels  <- c(
  "0",
  "1","1mi","1a","1b","1c",
  "2","2a","2b",
  "3","3a","3b","3c"
)
stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")
grd_levels <- c("1","2","3")

ord_spec <- list(
  pt          = pt_levels,
  pn          = pn_levels, 
  stg_filled  = stg_levels, 
  grd         = grd_levels
)

## 4) Helper: prepare a dataframe for missForest (types, encoding)
prep_for_missforest <- function(dat) {
  dat2 <- dat
  
  ## numeric vars
  for (v in intersect(numeric_vars, names(dat2))) {
    dat2[[v]] <- as.numeric(dat2[[v]])
  }
  
  ## nominal + ordinal → factors
  cat_vars <- union(nominal_vars, ordinal_vars)
  
  for (v in intersect(cat_vars, names(dat2))) {
    if (v %in% names(ord_spec)) {
      # enforce allowed levels for pt/pn/grd/stg_filled
      dat2[[v]] <- factor(dat2[[v]], levels = ord_spec[[v]])
    } else {
      dat2[[v]] <- factor(dat2[[v]])
    }
  }
  
  dat2
}

## 5) Build the TRAIN, VAL, TEST matrices that go into missForest / missForestPredict
train_imp <- prep_for_missforest(train_df[, impute_vars, drop = FALSE])
val_imp   <- prep_for_missforest(val_df[,   impute_vars, drop = FALSE])
test_imp  <- prep_for_missforest(test_df[,  impute_vars, drop = FALSE])

## 6) Fit missForest ON TRAIN ONLY and save the models
set.seed(123)
mf_train <- missForestPredict::missForest(
  xmis        = train_imp,
  save_models = TRUE,
  maxiter     = 10,
  verbose     = TRUE
)


## Completed training data (only the imputed part)
train_imp_completed <- mf_train$ximp

## 7) Impute VALIDATION and TEST using the learned imputation models
val_imp_completed   <- missForestPredict(mf_train, newdata = val_imp)
test_imp_completed  <- missForestPredict(mf_train, newdata = test_imp)

## 8) Re-attach the excluded variables (including outcome5) so you get full dataframes again

# sanity: impute_vars + exclude_vars should be all columns
stopifnot(setequal(c(impute_vars, exclude_vars), names(train_df)))

train_imputed <- cbind(
  train_df[, exclude_vars, drop = FALSE],
  train_imp_completed[, impute_vars, drop = FALSE]
)

val_imputed <- cbind(
  val_df[, exclude_vars, drop = FALSE],
  val_imp_completed[, impute_vars, drop = FALSE]
)

test_imputed <- cbind(
  test_df[, exclude_vars, drop = FALSE],
  test_imp_completed[, impute_vars, drop = FALSE]
)

## 9) (Optional) Restore original column order
orig_order <- names(train_df)

train_imputed <- train_imputed[, orig_order]
val_imputed   <- val_imputed[,   orig_order]
test_imputed  <- test_imputed[,  orig_order]

## 10) Save to disk if you like
write.csv(train_imputed, "~/Desktop/train_imputed_missForest.csv", row.names = FALSE)
write.csv(val_imputed,   "~/Desktop/val_imputed_missForest.csv",   row.names = FALSE)
write.csv(test_imputed,  "~/Desktop/test_imputed_missForest.csv",  row.names = FALSE)



# ###### ------------------------- MISSFOREST IMPUTATION (OLD) -----------------------------######
# 
# library(magrittr)
# library(missForest)
# 
# df_imputeRF <- train_df
# 
# # Variable Types
# nominal_vars <- c(
#   "cant","nat","civ","lat","topo","mph","tt1","tt2","lymph","ven","outcome5",
#   "her2rec","sfu","m_detec", "cm", "y_ptnm"
# )
# ordinal_vars <- c("pt","pn","stg_filled","grd")
# 
# numeric_vars <- c(
#   "pathsize","time_dx_to_tx","time_days","time_years","follow_up_year",
#   "follow_up_age","exit_year","exit_age","index_age","index_year",
#   "birth_year","pr_pct","er_pct"
# )
# 
# # 1. Converting Numeric Variables
# for (v in intersect(numeric_vars, names(df_imputeRF))) {
#   df_imputeRF[[v]] <- as.numeric(df_imputeRF[[v]])
# }
# 
# # 2. Converting Nominal Variables
# for (v in intersect(nominal_vars, names(df_imputeRF))) {
#   df_imputeRF[[v]] <- factor(df_imputeRF[[v]])
# }
# 
# # 3. Encode ordinals to integers for missForest
# pt_levels  <- c("0","1","1mi","1a","1b","1c", "2","3","4","4a","4b","4c","4d")
# 
# pn_levels  <- c(
#   "0",
#   "1", "1mi", "1a", "1b","1c",
#   "2", "2a", "2b",
#   "3", "3a", "3b", "3c"
# )
# 
# stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")
# 
# grd_levels <- c("1","2","3")
# 
# # List of the orders
# ord_spec <- list(
#   pt = pt_levels,
#   pn = pn_levels, 
#   stg_filled = stg_levels, 
#   grd = grd_levels
# )
# 
# # Apply ordering and encode numerically
# for (v in intersect(ordinal_vars, names(df_imputeRF))) {
#   df_imputeRF[[v]] <- factor(df_imputeRF[[v]], 
#                            levels = ord_spec[[v]], 
#                            ordered = TRUE)
#   
#   n_levels <- length(levels(df_imputeRF[[v]]))
#   cat(sprintf("  %s: %d ordered levels\n", v, n_levels))
# }
# 
# # Keep mappings for later to convert back
# ordinal_mappings <- lapply(ordinal_vars, function(v) {
#   if (v %in% names(df_imputeRF)) {
#     list(
#       levels = ord_spec[[v]],
#       original_class = class(df_imputeRF[[v]])
#     )
#   }
# })
# names(ordinal_mappings) <- ordinal_vars
# 
# ord_map <- function(f) if (is.factor(f) && is.ordered(f)) as.integer(f) else f
# 
# for (v in intersect(ordinal_vars, names(df_imputeRF))) {
#   df_imputeRF[[v]] <- ord_map(df_imputeRF[[v]])
# }
# 
# # Fitting missForest
# exclude_vars <- c("outcome", "patid", "tumid", "index_year",
#                   "relapse_age", "relapse_year", "exit_age",
#                   "exit_year", "follow_up_year", "follow_up_age",
#                   "time_days", "time_years","treatm_age", "icd",
#                   ".row_id", "mph_group_label", "mph_code",
#                   "tt2_group_label", "tt1_group_label", "tt2_code_chr",
#                   "tt1_code_chr", "tt1_org", "tt2_org", "mph_org")
# 
# mf_data <- df_imputeRF[, setdiff(names(df_imputeRF), exclude_vars), drop = FALSE]
# 
# mf_fit <- missForest(
#   xmis   = mf_data,
#   maxiter = 10,
#   ntree   = 300,
#   variablewise = TRUE,   
#   verbose = TRUE
# )
# 
# ximp <- mf_fit$ximp # Imputed Dataset
# 
# mf_fit$OOBerror # per-variable normalized RMSE (numeric) and PFC (categorical)
# # Lower = better; interpret roughly:
# #   NRMSE < 0.1 excellent, 0.1–0.3 good, >0.5 poor
# #   PFC  < 0.1 excellent, 0.1–0.3 moderate, >0.5 poor
# 
# # Decode Ordinal Variables
# decode_ordinal_safe <- function(x, level_vec) {
#   K  <- length(level_vec)
#   xi <- suppressWarnings(as.numeric(x))
#   xi <- round(xi)                  # make integer
#   xi <- pmax(1, pmin(K, xi))       # clamp to [1, K]
#   factor(xi, levels = 1:K, labels = level_vec, ordered = TRUE)
# }
# 
# if ("pt" %in% names(ximp))         ximp$pt         <- decode_ordinal_safe(ximp$pt,         pt_levels)
# if ("pn" %in% names(ximp))         ximp$pn         <- decode_ordinal_safe(ximp$pn,         pn_levels)
# if ("stg_filled" %in% names(ximp)) ximp$stg_filled <- decode_ordinal_safe(ximp$stg_filled, stg_levels)
# if ("grd" %in% names(ximp))        ximp$grd        <- decode_ordinal_safe(ximp$grd,        grd_levels)
# 
# 

########## ---------------------- CHECKING IMPUTATION --------------------------------- #############

# --- Visualize observed vs imputed vs all using train_imputed (MissForest output)
check_imputation <- function(var) {
  if (!var %in% names(train_imputed)) {
    cat("Variable not found in train_imputed:", var, "\n")
    return(NULL)
  }
  
  # Observed and imputed masks come from the original (pre-impute) train_df
  obs_mask <- !is.na(train_df[[var]])
  imp_mask <-  is.na(train_df[[var]])
  
  observed <- train_imputed[[var]][obs_mask]   # observed values (same as before imputation)
  imputed  <- train_imputed[[var]][imp_mask]   # values MissForest filled in
  all_vals <- train_imputed[[var]]             # full completed vector
  
  # ----- Numeric / Continuous -----
  if (is.numeric(all_vals)) {
    df_plot <- data.frame(
      value = c(observed, imputed),
      group = rep(c("Observed", "Imputed"),
                  times = c(length(observed), length(imputed)))
    )
    
    ggplot(df_plot, aes(x = value, fill = group, color = group)) +
      geom_density(alpha = 0.3, na.rm = TRUE) +
      geom_vline(aes(xintercept = median(observed, na.rm = TRUE), color = "Observed"),
                 linetype = "dashed", linewidth = 0.7) +
      geom_vline(aes(xintercept = median(imputed, na.rm = TRUE), color = "Imputed"),
                 linetype = "dotted", linewidth = 0.7) +
      labs(
        title = paste("Distribution of", var),
        subtitle = "Observed (dashed) vs Imputed (dotted)",
        x = var, y = "Density"
      ) +
      theme_minimal() +
      theme(legend.position = "bottom")
    
    # ----- Categorical / Ordinal -----
  } else {
    obs_tab <- prop.table(table(observed))
    imp_tab <- prop.table(table(imputed))
    all_tab <- prop.table(table(all_vals))
    
    df_plot <- bind_rows(
      data.frame(level = names(obs_tab), prop = as.numeric(obs_tab), group = "Observed"),
      data.frame(level = names(imp_tab), prop = as.numeric(imp_tab), group = "Imputed"),
    )
    
    ggplot(df_plot, aes(x = level, y = prop, fill = group)) +
      geom_col(position = "dodge", na.rm = TRUE) +
      labs(
        title = paste("Distribution of", var),
        subtitle = "Observed vs Imputed vs All",
        x = var, y = "Proportion"
      ) +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "bottom")
  }
}

# Continuous variables
check_imputation("pathsize")
check_imputation("er_pct")
check_imputation("pr_pct")
check_imputation("time_dx_to_tx")

# Ordinal / categorical variables
check_imputation("pt")
check_imputation("pn")
check_imputation("grd")
check_imputation("lymph")
check_imputation("ven")
check_imputation("tt1")
check_imputation("her2rec")

