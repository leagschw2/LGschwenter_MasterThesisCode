
###############################
#
# Purpose: Setting up steps for MICE imputation
# Name: Lea Gschwenter
#
###############################


# ----------------------- CONVERTING NAs to 'Unknown'----------------------- #

df_imputeMICE <- train_df

# -------------------------- MISSINGNESS INDICATOR ----- ------------------- #

df_imputeMICE <- df_imputeMICE %>%
  mutate(
    log_pathsize = log(pathsize + 1)
  )

df_imputeMICE <- df_imputeMICE %>%
  mutate(
    # PATHSIZE
    pathsize_was_missing = is.na(pathsize),
    
    # PATHSIZE
    ven_was_missing = is.na(ven),
    lymph_was_missing = is.na(lymph),
    
    # PT/PN
    pt_was_missing = is.na(pt),
    pn_was_missing = is.na(pn)
  )

# ----------------------- PREPARATION FOR IMPUTATION ----------------------- #

# Continuous Variables: pr_pct, er_pct, time_dx_to_tx, pathsize
hist(train_df$pr_pct) # Not Normal, integers 0-100 --> pmm
hist(train_df$er_pct) # Not Normal, integers 0-100 --> pmm
hist(log(train_df$time_dx_to_tx)) # Approx Normally Distributed
hist(log(train_df$pathsize)) # Approx Normally Distributed
hist(train_df$pathsize)

View(train_df)

## Defining Variable Types ##
# Numeric + Nominal
nominal_vars <- c(
  "cant","civ","lat","topo","mph", "tt1",
  "tt2", "lymph","ven", "her2rec",
  "sfu", "m_detec", "pathsize_was_missing", 
  "ven_was_missing", "lymph_was_missing",
  "pt_was_missing", "pn_was_missing", "cm",
  "y_ptnm"
)

ordinal_vars <- c("pt","pn","stg_filled","grd")

numeric_vars <- c(
  "pathsize", "time_dx_to_tx", "time_days", "time_years", "follow_up_year",
  "follow_up_age", "exit_year", "exit_age", "index_age", "index_year", 
  "birth_year", "pr_pct", "er_pct", "outcome5"
)

# Total Relevant Variables = 37
# length(numeric_vars) + length(ordinal_vars) + length(nominal_vars) = 37
dim(df_imputeMICE) # 56


# 1. Converting Numeric Variables
for (v in intersect(numeric_vars, names(df_imputeMICE))) {
  df_imputeMICE[[v]] <- as.numeric(df_imputeMICE[[v]])
}

# 2. Converting Nominal Variables
for (v in intersect(nominal_vars, names(df_imputeMICE))) {
  df_imputeMICE[[v]] <- factor(df_imputeMICE[[v]])
}


# 3. Converting Ordinal Variables
# Defining Ordered Levels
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

# Apply ordering
for (v in intersect(ordinal_vars, names(df_imputeMICE))) {
  df_imputeMICE[[v]] <- factor(df_imputeMICE[[v]], 
                           levels = ord_spec[[v]], 
                           ordered = TRUE)
  
  n_levels <- length(levels(df_imputeMICE[[v]]))
  cat(sprintf("  %s: %d ordered levels\n", v, n_levels))
}

# Check Ordering
for (v in intersect(ordinal_vars, names(df_imputeMICE))) {
  cat(sprintf("=== %s ===\n", v))
  cat("Is ordered? ", is.ordered(df_imputeMICE[[v]]), "\n")
  cat("Levels: ", paste(levels(df_imputeMICE[[v]]), collapse = " < "), "\n")
  
  # Show distribution
  cat("Distribution:\n")
  print(table(df_imputeMICE[[v]], useNA = "always"))
  cat("\n")
}

df_imputeMICE <- df_imputeMICE %>%
  mutate(across(where(is.factor), droplevels))

# ----------------------- SELECT VARIABLES FOR MICE DATASET  ----------------------- #

vars_to_impute <- c(
  "tt1",
  "grd",
  "er_pct",
  "pr_pct",
  "her2rec",
  "time_dx_to_tx",
  "pt",
  "pn",
  "pathsize",
  "stg_filled",
  "lymph",
  "ven",
  "cm",
  "lat"
)

predictor_vars <- c(
  # Outcome
  "outcome5",
  
  # Temporal
  "index_age",
  "time_dx_to_tx",

  # Demographic/administrative
  "cant",
  "topo",
  "lat",
  "mph",
  
  # Already converted to "Unknown"
  "m_detec",
  "civ",
  "y_ptnm",
  "sfu",
  "tt2",
  
  # Clinical variables
  "pathsize",
  "pt",
  "tt1",
  "pn",
  "lymph",
  "ven",
  "grd",
  "er_pct",
  "pr_pct",
  "her2rec",
  "stg_filled",
  "cm"
)

# Missingness indicators
missingness_indicators <- c(
  "pathsize_was_missing",
  "ven_was_missing",
  "lymph_was_missing",
  "pt_was_missing", 
  "pn_was_missing"
)

# Create dataset for MICE
vars_to_include <- unique(c(vars_to_impute, predictor_vars, missingness_indicators)) #29
vars_exist <- vars_to_include[vars_to_include %in% names(df_imputeMICE)]
vars_missing_from_data <- vars_to_include[!(vars_to_include %in% names(df_imputeMICE))]

# Dataframe for MICE
df_for_mice <- df_imputeMICE %>%
  select(all_of(vars_exist)) %>%
  distinct()

str(df_for_mice)

# ----------------------- SELECTING MICE METHODS  ----------------------- #


# Initialize MICE
init <- mice(df_for_mice, maxit = 0, print = FALSE)

# Start with Default Methods
methods <- init$method
pred_matrix <- matrix(0, 
                      nrow = ncol(df_for_mice), 
                      ncol = ncol(df_for_mice),
                      dimnames = list(names(df_for_mice), names(df_for_mice)))


# --- CONTINUOUS VARIABLES (pmm) --- #
continuous_to_impute <- c("pathsize", "er_pct", "pr_pct", "time_dx_to_tx")
for (v in continuous_to_impute) {
  if (v %in% names(df_for_mice)) methods[v] <- "pmm"
}

#if ("time_dx_to_tx" %in% names(df_for_mice)) methods["time_dx_to_tx"] <- "pmm"


# --- ORDINAL VARIABLES (polr) --- #
ordinal_to_impute <- c("pt", "pn", "grd")
for (v in ordinal_to_impute) {
  if (v %in% names(df_for_mice)) methods[v] <- "polr"
}

if ("stg_filled" %in% names(df_for_mice)) methods["stg_filled"] <- ""
if ("stg_filled" %in% names(df_for_mice)) methods["cm"] <- ""



# --- NOMINAL VARIABLES (polyreg or cart) --- #
# Use polyreg for small number of categories
nominal_small <- c("her2rec", "lymph", "ven")
for (v in nominal_small) {
  if (v %in% names(df_for_mice)) methods[v] <- "polyreg"
}

if ("tt1" %in% names(df_for_mice)) methods["tt1"] <- "rf"



# --- NON-IMPUTED VARIABLES --- #
# Complete variables
complete_vars <- c("outcome5", "index_age", "cant", "topo", "nat", "lat", "mph")

for (v in complete_vars) {
  if (v %in% names(df_for_mice)) methods[v] <- ""
}

# Already converted to "Unknown"
unknown_vars <- c("m_detec", "civ", "sfu", "tt2")

for (v in unknown_vars) {
  if (v %in% names(df_for_mice)) methods[v] <- ""
}

# Missingness indicators
for (v in missingness_indicators) {
  if (v %in% names(df_for_mice)) methods[v] <- ""
}

# ----------------------- SELECTING UP PREDICTOR MATRIX  ----------------------- #

for (target in vars_to_impute) {
  for (predictor in predictor_vars) {
    
    # Rule 1: Don't predict a variable with itself
    if (target == predictor) {
      pred_matrix[target, predictor] <- 0
      next
    }
    
    # Rule 2: Don't use a missingness indicator to predict its own variable
    # Example: Don't use pathsize_was_missing to predict pathsize
    if (predictor == paste0(target, "_was_missing")) {
      pred_matrix[target, predictor] <- 0
      next
    }
    
    # Otherwise, use this predictor
    if (target %in% rownames(pred_matrix) && predictor %in% colnames(pred_matrix)) {
      pred_matrix[target, predictor] <- 1
    }
  }
}

# Add missingness indicators as predictors
for (indicator in missingness_indicators) {
  
  if (!(indicator %in% colnames(pred_matrix))) next
  
  # Extract base variable (e.g., "pathsize" from "pathsize_was_missing")
  base_var <- gsub("_was_missing", "", indicator)
  
  # Add indicator as predictor for all imputed variables (except its base variable)
  for (target in vars_to_impute) {
    if (target != base_var && target %in% rownames(pred_matrix)) {
      pred_matrix[target, indicator] <- 1
    }
  }
}

