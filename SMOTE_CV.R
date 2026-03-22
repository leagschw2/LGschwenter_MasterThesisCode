
###############################
# SMOTE Inside 5-Fold Cross Validation 
###############################

library(dplyr)
library(cluster)

############################################################
# 1. Helper: kNN among minority samples (Gower distance)
############################################################

# dist_mat: full Gower distance matrix (all samples)
# minority_idx: integer vector of row indices where y == 1
# k: number of nearest minority neighbors (excluding self)

# # get_nn_minority: takes the full Gower distance matrix and returns, for each minority sample, 
# the k nearest other minority samples.
get_nn_minority <- function(dist_mat, minority_idx, k) {
  
  dist_sub <- dist_mat[minority_idx, minority_idx, drop = FALSE]
  
  apply(dist_sub, 1, function(row) {
    order(row)[2:(k + 1)]  # first is self (distance 0), so skip it
  })
}

############################################################
# 2. Core SMOTE-NC generator
############################################################

# X: data.frame of predictors (no IDs, no outcome)
# y: factor outcome (0/1)
# minority_idx: integer indices of rows where y == 1 (in X/y)
# nn_minority: kNN index matrix (columns correspond to minority points, entries = positions in minority_idx)
# n_new: how many synthetic minority samples to generate
# num_cols: numeric variable names
# ord_cols: ordered-factor variable names
# cat_cols: nominal factor variable names

smote_nc_core <- function(X, y,
                          minority_idx,
                          nn_minority,
                          n_new,
                          num_cols,
                          ord_cols,
                          cat_cols) {
  
  if (n_new <= 0) return(list(X = X, y = y))
  
  n_min <- length(minority_idx)
  synth_list <- vector("list", n_new)
  
  # Main Loop
  for (i in seq_len(n_new)) {
    
    # 1) Pick random minority sample
    seed_pos <- sample(seq_len(n_min), 1) # position within minority set
    seed_idx <- minority_idx[seed_pos] # row index in full X
    
    # 2) Choose one of its k nearest minority neighbors
    neigh_pos <- sample(nn_minority[, seed_pos], 1)
    neigh_idx <- minority_idx[neigh_pos]
          # → Create a synthetic sample between these two
    
    # 3) Extract rows from X
    x_seed  <- X[seed_idx, , drop = FALSE]
    x_neigh <- X[neigh_idx, , drop = FALSE]
    
    # Initialize synthetic sample as a copy of seed
    x_new <- x_seed
    
    # ---- numeric interpolation ----
    if (length(num_cols) > 0) {
      lambda <- runif(1)
      x_new[, num_cols] <- x_seed[, num_cols] +
        lambda * (x_neigh[, num_cols] - x_seed[, num_cols])
    }
    
    # ---- categorical + ordinal (sampling) ----
    cat_like <- intersect(c(cat_cols, ord_cols), colnames(X))
    
    for (col in cat_like) {
      x_new[[col]] <- sample(
        c(as.character(x_seed[[col]]),
          as.character(x_neigh[[col]])),
        size = 1
      )
    }
    
    synth_list[[i]] <- x_new
  }
  
  X_syn <- bind_rows(synth_list)
  
  # restore factor structure
  for (col in cat_cols) {
    X_syn[[col]] <- factor(X_syn[[col]], levels = levels(X[[col]]))
  }
  for (col in ord_cols) {
    X_syn[[col]] <- factor(
      X_syn[[col]],
      levels = levels(X[[col]]),
      ordered = TRUE
    )
  }
  
  # Labels for synthetic samples: all minority (class 1)
  y_syn <- factor(rep(1, nrow(X_syn)), levels = levels(y))
  
  # Combine original + synthetic
  list(
    X = bind_rows(X, X_syn),
    y = factor(c(as.character(y), as.character(y_syn)),
               levels = levels(y))
  )
}


############################################################
# 3. Apply SMOTE-NC to a TRAINING FOLD ONLY
############################################################

# df: imputed training dataframe
# outcome_var: name of target column ("outcome5")
# id_vars: ID columns to keep but NOT use in distance/model
# target_ratio: desired minority proportion in the final data
# k_nn: number of nearest minority neighbors for SMOTE-NC

apply_smote_nc <- function(df,
                           outcome_var,
                           id_vars,
                           target_ratio,
                           k_nn,
                           cat_vars,
                           ord_vars) {
  
  # --- 1. Separate target and predictors --- #
  y <- factor(df[[outcome_var]], levels = c(0,1))
  
    # Remove IDs + outcome from predictors
  X <- df %>%
    dplyr::select(-dplyr::all_of(c(id_vars, outcome_var)))
  
  # --- 2. Variable types --- #
  num_cols <- names(X)[sapply(X, is.numeric)]
  ord_cols <- intersect(ord_vars, names(X))
  cat_cols <- setdiff(intersect(cat_vars, names(X)), ord_cols)
  
  message("Detected: ", length(num_cols), " numeric, ",
          length(cat_cols), " categorical, ",
          length(ord_cols), " ordinal predictors.")
  
  # --- 3. Gower distance on TRAINING FOLD --- #
  gower_mat <- as.matrix(daisy(X, metric = "gower"))
  
  # --- 4. Class indices & minority kNN --- #
  minority_idx <- which(y == 1)
  nn_minority <- get_nn_minority(gower_mat, minority_idx, k_nn)
  
  # --- 5. Compute how many synthetic samples needed --- #
  n_min <- length(minority_idx)
  n_tot <- length(y)
  target_min <- ceiling(target_ratio * n_tot / (1 - target_ratio))
  n_new <- max(0, target_min - n_min)
  
  message("Current minority: ", length(minority_idx),
          " of ", length(y),
          " (", round(length(minority_idx) / length(y) * 100, 2), "%).")
  message("Target minority count: ", ceiling(target_min),
          " → generating ", n_new, " synthetic samples.")
  
  # --- 6. Call core SMOTE-NC --- #
  smote_res <- smote_nc_core(
    X            = X,
    y            = y,
    minority_idx = minority_idx,
    nn_minority  = nn_minority,
    n_new        = n_new,
    num_cols     = num_cols,
    ord_cols     = ord_cols,
    cat_cols     = cat_cols
  )
  
  # --- 7. Rebuild output dataframe with IDs + outcome --- #
  n_new_rows <- nrow(smote_res$X) - nrow(X)
  
  ids_orig <- df[, id_vars, drop = FALSE]
  ids_syn  <- as.data.frame(lapply(ids_orig, function(x) rep(NA, n_new_rows)))
  
  out <- bind_cols(
    bind_rows(ids_orig, ids_syn),
    smote_res$X
  )
  
  out[[outcome_var]] <- smote_res$y
  out
}



############################################################
# CREATE CV FOLD MAP (RUN ONCE)
############################################################

set.seed(42)
# load your unbalanced training data
train <- read.csv("~/Desktop/train_imputed_missForest.csv",
                  header = TRUE,
                  stringsAsFactors = FALSE)

# ensure outcome is factor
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
names(train)

nominal_vars <- c("lat","topo","mph","tt1","tt2","lymph","ven",
                  "her2rec","sfu","m_detec","cm", "y_ptnm")
ordinal_vars <- c("pt","pn","stg_filled","grd")
numeric_vars <- c("birth_year", "index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct")

# 1. Converting Numeric Variables
for (v in intersect(numeric_vars, names(train))) {
  train[[v]] <- as.numeric(train[[v]])
}

# 2. Converting Nominal Variables
for (v in intersect(nominal_vars, names(train))) {
  train[[v]] <- factor(train[[v]])
}

# 3. Encode ordinals to integers for missForest
pt_levels  <- c("0","1","1mi","1a","1b","1c", "2","3","4","4a","4b","4c","4d")

pn_levels  <- c(
  "0",
  "1", "1mi", "1a", "1b","1c",
  "2", "2a", "2b",
  "3", "3a", "3b", "3c"
)

stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")

grd_levels <- c("1","2","3")

# List of the orders
ord_spec <- list(
  pt = pt_levels,
  pn = pn_levels, 
  stg_filled = stg_levels, 
  grd = grd_levels
)

for (v in intersect(ordinal_vars, names(train))) {
  train[[v]] <- factor(train[[v]], 
                                  levels = ord_spec[[v]], 
                                  ordered = TRUE)
  
  n_levels <- length(levels(train[[v]]))
  cat(sprintf("  %s: %d ordered levels\n", v, n_levels))
}

# create row_id if it does not exist
if (!"row_id" %in% names(train)) {
  train$row_id <- seq_len(nrow(train))
}

k <- 5
fold <- rep(NA_integer_, nrow(train))

# stratified split
pos_idx <- which(train$outcome5 == 1)
neg_idx <- which(train$outcome5 == 0)

fold[pos_idx] <- sample(rep(1:k, length.out = length(pos_idx)))
fold[neg_idx] <- sample(rep(1:k, length.out = length(neg_idx)))

fold_map <- data.frame(
  row_id = train$row_id,
  fold   = fold
)

# save to Desktop
write.csv(fold_map,
          "~/Desktop/fold_map_train.csv",
          row.names = FALSE)

############################################################
# RUN SMOTE-NC FOR ALL CV FOLDS (USING EXISTING train OBJECT)
############################################################

df <- train

# read fold map
fold_map <- read.csv("~/Desktop/fold_map_train.csv")

# merge fold info
df <- left_join(df, fold_map, by = "row_id")

# Checking Number of Relapse in Each Fold, should be roughly equal
check_df <- train %>%
  dplyr::select(row_id, outcome5) %>%
  dplyr::left_join(fold_map, by = "row_id")
table(check_df$fold, check_df$outcome5)

# output directory
out_dir <- "~/Desktop/CV_SMOTE"
dir.create(out_dir, showWarnings = FALSE)

# CV loop
for (k in 1:5) {
  
  message("Processing fold ", k)
  
  train_fold <- df %>%
    dplyr::filter(fold != k) %>%
    dplyr::select(-fold)
  
  val_fold <- df %>%
    dplyr::filter(fold == k) %>%
    dplyr::select(-fold)
  
  train_smote <- apply_smote_nc(
    df           = train_fold,
    outcome_var  = "outcome5",
    id_vars      = c("patid","tumid","row_id"),
    target_ratio = 0.20,
    k_nn         = 3,
    cat_vars     = nominal_vars,
    ord_vars     = ordinal_vars
  )
  
  write.csv(
    train_smote,
    file.path(out_dir, paste0("train_fold", k, "_SMOTE.csv")),
    row.names = FALSE
  )
  
  write.csv(
    val_fold,
    file.path(out_dir, paste0("val_fold", k, "_unbalanced.csv")),
    row.names = FALSE
  )
}

message("✅ All fold datasets written to: ", out_dir)



# Check Balancing
check_balanced <- lapply(1:5, function(k) {
  
  df <- read.csv(paste0("~/Desktop/CV_SMOTE/train_fold", k, "_SMOTE.csv"))
  
  tibble(
    fold = k,
    n_total = nrow(df),
    n_minority = sum(df$outcome5 == 1),
    n_majority = sum(df$outcome5 == 0),
    prevalence = mean(df$outcome5 == 1)
  )
}) %>% bind_rows()

check_balanced


# Check Validation are untouched
check_val <- lapply(1:5, function(k) {
  df <- read.csv(paste0("~/Desktop/CV_SMOTE/val_fold", k, "_unbalanced.csv"))
  tibble(
    fold = k,
    n_total = nrow(df),
    n_minority = sum(df$outcome5 == 1),
    prevalence = mean(df$outcome5 == 1)
  )
}) %>% bind_rows()

check_val
