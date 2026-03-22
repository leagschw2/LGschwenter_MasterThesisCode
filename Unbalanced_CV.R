
###############################
# No Balancing – 5-Fold Cross Validation
# Uses the SAME fold_map as SMOTE/ADASYN/MWMOTE
###############################

library(dplyr)

############################################################
# 1. Load Data
############################################################

train <- read.csv("~/Desktop/train_imputed_missForest.csv",
                  header = TRUE,
                  stringsAsFactors = FALSE)

train$outcome5 <- factor(train$outcome5, levels = c(0, 1))

drop_vars <- c(
  "outcome", "index_year",
  "relapse_age", "relapse_year", "exit_age", "exit_year",
  "follow_up_age", "follow_up_year", "time_days", "time_years",
  "treatm_age", "icd",
  "mph_org", "tt1_org", "tt2_org",
  "tt1_code_chr", "tt1_group_label", "tt2_code_chr",
  "tt2_group_label", "mph_code", "mph_group_label",
  ".row_id", "nat", "cant", "civ"
)

train <- train |>
  dplyr::select(-dplyr::any_of(drop_vars))

nominal_vars <- c("lat","topo","mph","tt1","tt2","lymph","ven",
                  "her2rec","sfu","m_detec","cm", "y_ptnm")
ordinal_vars <- c("pt","pn","stg_filled","grd")
numeric_vars <- c("birth_year", "index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct")

# 1. Numeric
for (v in intersect(numeric_vars, names(train))) {
  train[[v]] <- as.numeric(train[[v]])
}

# 2. Nominal
for (v in intersect(nominal_vars, names(train))) {
  train[[v]] <- factor(train[[v]])
}

# 3. Ordinal
pt_levels  <- c("0","1","1mi","1a","1b","1c","2","3","4","4a","4b","4c","4d")
pn_levels  <- c("0","1","1mi","1a","1b","1c","2","2a","2b","3","3a","3b","3c")
stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")
grd_levels <- c("1","2","3")

ord_spec <- list(
  pt         = pt_levels,
  pn         = pn_levels,
  stg_filled = stg_levels,
  grd        = grd_levels
)

for (v in intersect(ordinal_vars, names(train))) {
  train[[v]] <- factor(train[[v]],
                       levels = ord_spec[[v]],
                       ordered = TRUE)
}

# Create row_id if missing
if (!"row_id" %in% names(train)) {
  train$row_id <- seq_len(nrow(train))
}

############################################################
# 2. Load the EXISTING fold map (same one as SMOTE/ADASYN/MWMOTE!)
############################################################

fold_map <- read.csv("~/Desktop/fold_map_train.csv")

df <- left_join(train, fold_map, by = "row_id")

# Sanity check: class balance per fold
check_df <- df %>% dplyr::select(row_id, outcome5, fold)
cat("Class distribution per fold:\n")
print(table(check_df$fold, check_df$outcome5))

############################################################
# 3. CV Loop – No Balancing Applied
############################################################

out_dir <- "~/Desktop/CV_UNBALANCED"
dir.create(out_dir, showWarnings = FALSE)

for (k in 1:5) {
  
  message("Processing fold ", k)
  
  train_fold <- df %>%
    dplyr::filter(fold != k) %>%
    dplyr::select(-fold)
  
  val_fold <- df %>%
    dplyr::filter(fold == k) %>%
    dplyr::select(-fold)
  
  # No balancing — write training fold as-is
  write.csv(
    train_fold,
    file.path(out_dir, paste0("train_fold", k, "_UNBALANCED.csv")),
    row.names = FALSE
  )
  
  # Validation fold is identical to the other methods
  write.csv(
    val_fold,
    file.path(out_dir, paste0("val_fold", k, "_unbalanced.csv")),
    row.names = FALSE
  )
}

message("Done! Files saved to ~/Desktop/CV_UNBALANCED/")
