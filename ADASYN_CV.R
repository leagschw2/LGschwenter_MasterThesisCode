
###############################
# ADASYN Inside 5-Fold Cross Validation 
###############################

library(dplyr)
library(cluster)

############################################################
# Helpers: kNN on Gower distance
############################################################

get_nn_mixed <- function(dist_mat, k) {
  apply(dist_mat, 1, function(row) order(row)[2:(k + 1)])
}

get_nn_minority <- function(dist_mat, minority_idx, k) {
  dist_sub <- dist_mat[minority_idx, minority_idx, drop = FALSE]
  apply(dist_sub, 1, function(row) order(row)[2:(k + 1)])
}

############################################################
# ADASYN-NC on ONE training fold
############################################################

apply_adasyn_nc <- function(df,
                            outcome_var,
                            id_vars,
                            target_ratio = 0.20,
                            k_mixed = 5,
                            k_gen = 5,
                            cat_vars,
                            ord_vars) {
  
  # outcome
  y <- factor(df[[outcome_var]], levels = c(0, 1))
  
  # predictors only
  X <- df %>% dplyr::select(-dplyr::all_of(c(id_vars, outcome_var)))
  
  minority_idx <- which(y == 1)
  n_min   <- length(minority_idx)
  n_total <- nrow(df)
  
  if (n_min < 2) {
    warning("Not enough minority samples for ADASYN (need >=2). Returning unchanged.")
    return(df)
  }
  
  # target count
  target_min    <- ceiling(target_ratio * n_total / (1 - target_ratio))
  n_to_generate <- max(0, target_min - n_min)
  
  message("Current minority: ", n_min, " of ", n_total,
          " (", round(100 * n_min / n_total, 2), "%).")
  message("Target minority count: ", target_min,
          " -> generating ", n_to_generate, " ADASYN samples.")
  
  if (n_to_generate == 0) return(df)
  
  # ensure factor types exist (important for Gower + later recast)
  for (v in intersect(cat_vars, names(X))) X[[v]] <- factor(X[[v]])
  for (v in intersect(ord_vars, names(X))) X[[v]] <- factor(X[[v]])

  
  numeric_cols  <- names(X)[sapply(X, is.numeric)]
  cat_like_cols <- setdiff(names(X), numeric_cols)
  
  # Gower distances on THIS training fold only
  gower_mat <- as.matrix(daisy(X, metric = "gower"))
  
  # 1) mixed kNN difficulty
  k_mixed_eff <- min(k_mixed, n_total - 1)
  nn_mixed <- get_nn_mixed(gower_mat, k = k_mixed_eff)  # k x n
  
  r <- numeric(n_min)
  for (m in seq_along(minority_idx)) {
    i <- minority_idx[m]
    neigh <- nn_mixed[, i]
    r[m] <- sum(y[neigh] == 0) / k_mixed_eff
  }
  
  # normalize weights
  weights <- if (sum(r) == 0) rep(1 / length(r), length(r)) else r / sum(r)
  
  # 2) allocate synthetics exactly
  g_i <- as.integer(rmultinom(1, size = n_to_generate, prob = weights))
  
  # 3) minority-only kNN for generation
  k_gen_eff <- min(k_gen, n_min - 1)
  nn_min <- get_nn_minority(gower_mat, minority_idx, k = k_gen_eff)  # k x n_min
  
  # generate (collect list, bind once)
  synth_list <- vector("list", n_to_generate)
  s <- 0
  
  for (m in seq_along(minority_idx)) {
    n_syn <- g_i[m]
    if (n_syn <= 0) next
    
    seed_idx <- minority_idx[m]
    neigh_pos <- nn_min[, m]
    neigh_global <- minority_idx[neigh_pos]
    
    chosen <- sample(neigh_global, size = n_syn, replace = TRUE)
    
    for (nn in chosen) {
      s <- s + 1
      
      xi <- X[seed_idx, , drop = FALSE]
      xj <- X[nn,       , drop = FALSE]
      new <- xi
      
      # numeric interpolation
      if (length(numeric_cols) > 0) {
        lambda <- runif(1)
        new[, numeric_cols] <- xi[, numeric_cols, drop = FALSE] +
          lambda * (xj[, numeric_cols, drop = FALSE] - xi[, numeric_cols, drop = FALSE])
      }
      
      # categorical/ordinal: seed vs neighbor
      if (length(cat_like_cols) > 0) {
        for (col in cat_like_cols) {
          vals <- c(as.character(xi[[col]]), as.character(xj[[col]]))
          vals <- vals[!is.na(vals)]
          new[[col]] <- if (length(vals) == 0) NA else sample(vals, 1)
        }
        # CRITICAL: prevent bind_rows ordered-factor conflicts
        for (col in cat_like_cols) new[[col]] <- as.character(new[[col]])
      }
      
      synth_list[[s]] <- new
    }
  }
  
  X_syn <- bind_rows(synth_list[seq_len(s)])
  
  # recast to original structure (based on X)
  nom_cols <- names(X)[sapply(X, is.factor) & !sapply(X, is.ordered)]
  for (col in nom_cols) X_syn[[col]] <- factor(X_syn[[col]], levels = levels(X[[col]]))
  
  ord_cols <- names(X)[sapply(X, is.ordered)]
  for (col in ord_cols) X_syn[[col]] <- factor(X_syn[[col]], levels = levels(X[[col]]), ordered = TRUE)
  
  # add IDs + outcome for synthetics
  for (id in id_vars) X_syn[[id]] <- NA
  X_syn[[outcome_var]] <- factor(1, levels = c(0, 1))
  
  # bind back
  bind_rows(df, X_syn)
}

############################################################
# STEP 1 — Load + clean ONCE
############################################################

set.seed(42)

train_csv <- "~/Desktop/train_imputed_missForest.csv"
fold_csv  <- "~/Desktop/fold_map_train.csv"
out_dir   <- "~/Desktop/CV_ADASYN"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

df <- read.csv(train_csv, stringsAsFactors = FALSE, header = TRUE)

# drop vars (same as before)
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
df <- df %>% dplyr::select(-dplyr::any_of(drop_vars))

# variable lists
cat_vars <- c("lat","topo","mph","tt1","tt2","lymph","ven",
              "her2rec","sfu","m_detec","cm","y_ptnm")
ord_vars <- c("pt","pn","stg_filled","grd")
numeric_vars <- c("birth_year", "index_age", "time_dx_to_tx", "pathsize", "er_pct", "pr_pct")

# enforce types
for (v in intersect(numeric_vars, names(df))) df[[v]] <- as.numeric(df[[v]])
for (v in intersect(cat_vars, names(df)))     df[[v]] <- factor(df[[v]])

# ordered levels (match your SMOTE script)
pt_levels  <- c("0","1","1mi","1a","1b","1c","2","3","4","4a","4b","4c","4d")
pn_levels  <- c("0","1","1mi","1a","1b","1c","2","2a","2b","3","3a","3b","3c")
stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")
grd_levels <- c("1","2","3")

ord_spec <- list(pt = pt_levels, pn = pn_levels, stg_filled = stg_levels, grd = grd_levels)
for (v in intersect(ord_vars, names(df))) {
  df[[v]] <- factor(df[[v]], levels = ord_spec[[v]])  # NOT ordered=TRUE
}

# row_id + fold join
if (!"row_id" %in% names(df)) df$row_id <- seq_len(nrow(df))
fold_map <- read.csv(fold_csv)

df <- df %>% left_join(fold_map, by = "row_id")
df$outcome5 <- factor(df$outcome5, levels = c(0, 1))

############################################################
# STEP 2 — CV loop (ONLY fold stuff here)
############################################################

target_ratio <- 0.20
k_mixed <- 5
k_gen   <- 5

for (k in 1:5) {
  message("===== Fold ", k, " =====")
  
  train_fold <- df %>% filter(fold != k) %>% dplyr::select(-fold)
  val_fold   <- df %>% filter(fold == k) %>% dplyr::select(-fold)
  
  train_bal <- apply_adasyn_nc(
    df           = train_fold,
    outcome_var  = "outcome5",
    id_vars      = c("patid","tumid","row_id"),
    target_ratio = target_ratio,
    k_mixed      = k_mixed,
    k_gen        = k_gen,
    cat_vars     = cat_vars,
    ord_vars     = ord_vars
  )
  
  write.csv(train_bal, file.path(out_dir, paste0("train_fold", k, "_ADASYN.csv")), row.names = FALSE)
  write.csv(val_fold,  file.path(out_dir, paste0("val_fold", k, "_unbalanced.csv")), row.names = FALSE)
}

message("✅ ADASYN CV datasets written to: ", out_dir)

