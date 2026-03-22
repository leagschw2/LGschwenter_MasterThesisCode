
###############################
# MWOTE Inside 5-Fold Cross Validation 
###############################

############################################################
# 1. kNN helpers (Gower distance)
############################################################

# Minority -> Minority kNN
get_nn_minority <- function(dist_mat, minority_idx, k) {
  dist_sub <- dist_mat[minority_idx, minority_idx, drop = FALSE]
  apply(dist_sub, 1, function(row) {
    order(row)[2:(k + 1)]
  })
}

# Mixed kNN: each sample -> k nearest neighbors (all samples)
get_nn_mixed <- function(dist_mat, k) {
  apply(dist_mat, 1, function(row) {
    order(row)[2:(k + 1)]
  })
}

############################################################
# 2. CORE MWMOTE-NC GENERATOR
############################################################

# X: predictors (no IDs, no outcome)
# y: factor outcome
# informative_idx: indices of informative minority samples (global row indices)
# nn_informative: kNN matrix among informative minority samples
# weights: sampling probabilities for informative seeds (length = length(informative_idx))
# n_new: how many synthetic samples
# num_cols, ord_cols, cat_cols: variable type lists


mwmote_nc_core <- function(X, y,
                           informative_idx,
                           nn_informative,
                           weights,
                           n_new,
                           num_cols,
                           ord_cols,
                           cat_cols) {
  
  if (n_new <= 0) return(list(X = X, y = y))
  
  n_inf <- length(informative_idx)
  synth_list <- vector("list", n_new)
  
  for (i in seq_len(n_new)) {
    
    # 1) Sample seed among informative minority points, weighted by difficulty
    #    MWMOTE twist: seeds are chosen preferentially from hard minority cases.
    seed_pos <- sample(seq_len(n_inf), 1, prob = weights) # randomly picks one informative position, but hard points have higher sampling probability
    seed_idx <- informative_idx[seed_pos]
    
    # 2) Choose one of its informative minority neighbors
    neigh_pos <- sample(nn_informative[, seed_pos], 1)
    neigh_idx <- informative_idx[neigh_pos]
    
    # 3) Extract rows
    x_seed  <- X[seed_idx, , drop = FALSE]
    x_neigh <- X[neigh_idx, , drop = FALSE]
    
    # Start synthetic sample as copy of seed
    x_new <- x_seed
    
    # numeric interpolation
    if (length(num_cols) > 0) {
      lambda <- runif(1)
      x_new[, num_cols] <- x_seed[, num_cols] +
        lambda * (x_neigh[, num_cols] - x_seed[, num_cols])
    }
    
    # categorical + ordinal sampling
    cat_like <- intersect(c(cat_cols, ord_cols), colnames(X))
    for (col in cat_like) {
      x_new[[col]] <- sample(
        c(as.character(x_seed[[col]]),
          as.character(x_neigh[[col]])),
        1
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
  
  y_syn <- factor(rep(1, nrow(X_syn)), levels = levels(y))
  
  list(
    X = bind_rows(X, X_syn),
    y = factor(c(as.character(y), as.character(y_syn)),
               levels = levels(y))
  )
}


############################################################
# 3. APPLY MWMOTE-NC TO *ONE TRAINING FOLD*
############################################################

# df: imputed training dataframe
# outcome_var: name of target column
# id_vars: ID columns
# target_ratio: desired final minority proportion
# k_mixed: k for mixed (all) neighbors (difficulty estimation)
# k_informative: k for kNN among informative minority points
# min_majority_neighbors: minimum # of majority neighbors to call a minority "informative"

apply_mwmote_nc <- function(df,
                            outcome_var,
                            id_vars,
                            target_ratio,
                            k_mixed,
                            k_informative,
                            min_majority_neighbors,
                            cat_vars,
                            ord_vars) {
  
  # Separate target and predictors 
  y <- factor(df[[outcome_var]], levels = c(0,1))
  
  X <- df %>%
    dplyr::select(-dplyr::all_of(c(id_vars, outcome_var)))
  
  # Variable types
  num_cols <- names(X)[sapply(X, is.numeric)]
  ord_cols <- intersect(ord_vars, names(X))
  cat_cols <- setdiff(intersect(cat_vars, names(X)), ord_cols)
  
  message("Detected: ",
          length(num_cols), " numeric, ",
          length(cat_cols), " categorical, ",
          length(ord_cols), " ordinal predictors.")
  
  # Gower distance
  gower_mat <- as.matrix(daisy(X, metric = "gower"))
  
  # Class indices
  minority_idx <- which(y == 1)
  
  if (length(minority_idx) <= k_mixed) {
    stop("Not enough minority samples for MWMOTE.")
  }
  
  # mixed kNN for difficulty
  nn_mixed <- get_nn_mixed(gower_mat, k_mixed) # nn_mixed: k_mixed x n, column j = neighbors of sample j
  
  
  maj_counts <- sapply(minority_idx, function(idx) { # For each minority sample: count # majority neighbors among its k_mixed neighbors
    sum(y[nn_mixed[, idx]] == 0)
  })
  
  message("Minority maj-neighbor counts summary (out of ", k_mixed, "):")
  print(summary(maj_counts))
  print(table(maj_counts))
  
  # Define "informative" minority samples
  informative_mask <- maj_counts >= min_majority_neighbors # Informative = minority with at least 1 majority neighbors
  informative_idx  <- minority_idx[informative_mask]
  informative_maj  <- maj_counts[informative_mask]
  
  if (length(informative_idx) == 0) {
    warning("No informative minority points; falling back to all minority.")
    informative_idx <- minority_idx
    informative_maj <- maj_counts
  }
  
  message("Informative fraction: ",
          round(length(informative_idx) / length(minority_idx), 2))
  
  message("Informative minority: ", length(informative_idx),
          " / ", length(minority_idx))
  
  #  Difficulty-based weights for informative samples
  difficulty <- informative_maj / k_mixed 
  # 1 majority neighbor → difficulty = 1/5 = 0.2
  # 3 majority neighbors → difficulty = 3/5 = 0.6
  # .....
  
  # Avoid all-zero vector
  if (all(difficulty == 0)) {
    weights <- rep(1 / length(informative_idx), length(informative_idx))
  } else {
    weights <- difficulty / sum(difficulty)
  }
  
  # kNN among informative minority samples
  nn_informative <- get_nn_minority(
    gower_mat, informative_idx, k_informative
  )
  
  current_min <- length(minority_idx)
  current_tot <- length(y)
  target_min  <- ceiling(target_ratio * current_tot / (1 - target_ratio))
  n_new       <- max(0, target_min - current_min)
  
  message("Current minority: ", current_min,
          " → generating ", n_new, " synthetic samples.")
  
  # Call core MWMOTE-NC
  mwmote_res <- mwmote_nc_core(
    X               = X,
    y               = y,
    informative_idx = informative_idx,
    nn_informative  = nn_informative,
    weights         = weights,
    n_new           = n_new,
    num_cols        = num_cols,
    ord_cols        = ord_cols,
    cat_cols        = cat_cols
  )
  
  n_new_rows <- nrow(mwmote_res$X) - nrow(X)
  
  ids_orig <- df[, id_vars, drop = FALSE]
  ids_syn  <- as.data.frame(lapply(ids_orig, function(x) rep(NA, n_new_rows)))
  
  out <- bind_cols(bind_rows(ids_orig, ids_syn), mwmote_res$X)
  out[[outcome_var]] <- mwmote_res$y
  
  out
}

############################################################
# 4. RUN 5-FOLD CV
############################################################

# ---- USER INPUT ----
train_csv <- "~/Desktop/train_imputed_missForest.csv"
fold_csv  <- "~/Desktop/fold_map_train.csv"
out_dir   <- "~/Desktop/CV_MWMOTE"

outcome_var <- "outcome5"
id_vars <- c("patid","tumid","row_id")

cat_vars <- c("lat","topo","mph","tt1","tt2","lymph","ven",
              "her2rec","sfu","m_detec","cm","y_ptnm")
ord_vars <- c("pt","pn","stg_filled","grd")
numeric_vars <- c("birth_year", "index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct")

target_ratio <- 0.20
k_mixed <- 10
k_informative <- 5
min_majority_neighbors <- 8

# ---- LOAD DATA ----
df <- read.csv(train_csv, stringsAsFactors = FALSE)
fold_map <- read.csv(fold_csv)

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

df <- df |>
  dplyr::select(-dplyr::any_of(drop_vars))
names(df)

# 1. Converting Numeric Variables
for (v in intersect(numeric_vars, names(df))) {
  df[[v]] <- as.numeric(df[[v]])
}

# 2. Converting Nominal Variables
for (v in intersect(nominal_vars, names(df))) {
  df[[v]] <- factor(df[[v]])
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

for (v in intersect(ordinal_vars, names(df))) {
  df[[v]] <- factor(df[[v]], 
                       levels = ord_spec[[v]], 
                       ordered = TRUE)
  
  n_levels <- length(levels(df[[v]]))
  cat(sprintf("  %s: %d ordered levels\n", v, n_levels))
}

# create row_id if it does not exist
if (!"row_id" %in% names(df)) {
  df$row_id <- seq_len(nrow(df))
}

df <- dplyr::left_join(df, fold_map, by = "row_id")
df[[outcome_var]] <- factor(df[[outcome_var]], levels = c(0,1))



dir.create(out_dir, showWarnings = FALSE)

# ---- CV LOOP ----
for (k in 1:5) {
  
  message("===== Fold ", k, " =====")
  
  train_fold <- df %>%
    dplyr::filter(fold != k) %>%
    dplyr::select(-fold)
  
  val_fold <- df %>%
    dplyr::filter(fold == k) %>%
    dplyr::select(-fold)
  
  train_mwmote <- apply_mwmote_nc(
    df                     = train_fold,
    outcome_var            = outcome_var,
    id_vars                = id_vars,
    target_ratio           = target_ratio,
    k_mixed                = k_mixed,
    k_informative          = k_informative,
    min_majority_neighbors = min_majority_neighbors,
    cat_vars               = cat_vars,
    ord_vars               = ord_vars
  )
  
  write.csv(
    train_mwmote,
    file.path(out_dir, paste0("train_fold", k, "_MWMOTE.csv")),
    row.names = FALSE
  )
  
  write.csv(
    val_fold,
    file.path(out_dir, paste0("val_fold", k, "_unbalanced.csv")),
    row.names = FALSE
  )
}

# Most relapse cases are embedded in majority-dominated neighborhoods


