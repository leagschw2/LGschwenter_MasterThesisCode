###############################
#
# Purpose: MCA, UMAP, LDA, etc.
# Name: Lea Gschwenter
#
###############################

df_mixed <- df_imputed_final
nominal_vars <- c(
  "cant","civ","lat","topo","mph", "tt1",
  "tt2", "lymph","ven", "her2rec",
  "sfu", "m_detec", "cm", "y_ptnm")
ordinal_vars <- c("pt", "pn", "grd", "stg_filled")
numeric_vars <- c("pathsize", "time_dx_to_tx", "index_age", 
                  "pr_pct", "er_pct")
id_vars <- c("patid","tumid")
target_var <- "outcome5"


library(FactoMineR)
## Preprocessing MCA/FAMD ##
# Subset for MCA to only nomincal variables
mca_res <- MCA(df_mixed[, nominal_vars], graph = FALSE)

# FAMD
# FAMD centers & scales numeric vars, creates indicator matrix for cat vars, preserves ordinal structure
famd_vars <- c(numeric_vars, nominal_vars, ordinal_vars)
famd_res <- FAMD(
  df_mixed[, famd_vars],
  ncp   = 30,    # change
  graph = FALSE
)


## Extracting low-dimensional coordinates
# MCA
mca_coords <- mca_res$ind$coord  # rows = patients, cols = MCA dimensions

# FAMD
famd_coords <- famd_res$ind$coord  # rows = patients, cols = FAMD components

## Visalualize Relapse vs Non-Relapse
#MCA
df_coords_mca <- data.frame(
  Dim1 = mca_coords[,1],
  Dim2 = mca_coords[,2],
  outcome = df_mixed[[target_var]]
)

ggplot(df_coords_mca, aes(Dim1, Dim2, color = factor(outcome))) +
  geom_point(alpha = 0.4, size = 1) +
  scale_color_manual(values = c("grey70", "red")) +
  theme_minimal() +
  labs(title = "MCA – Geometry of Categorical Variables",
       color = "Relapse")

mca_contrib <- as.data.frame(round(mca_res$var$contrib)) %>%
  mutate(Category = rownames(.)) %>%
  arrange(desc(`Dim 2`))

ggplot(mca_contrib[1:20,], aes(x = reorder(Category, `Dim 2`), y = `Dim 2`)) +
  geom_col() +
  coord_flip() +
  labs(title = "Top 20 MCA Contributors to Dim1")

#FMDA
df_coords_famd <- data.frame(
  Dim1 = famd_coords[,1],
  Dim2 = famd_coords[,2],
  outcome = df_mixed[[target_var]]
)

ggplot(df_coords_famd, aes(Dim1, Dim2, color = factor(outcome))) +
  geom_point(alpha = 0.4, size = 1) +
  scale_color_manual(values = c("grey70", "red")) +
  theme_minimal() +
  labs(title = "FAMD – Global Patient Geometry",
       color = "Relapse")

## tSNE
famd_coords <- famd_res$ind$coord   # n_patients x n_dims
y <- df_mixed[[target_var]]    # relapse label (0/1)

famd_res$eig[1:10, ]  # first 10 components


eig <- famd_res$eig
n_dims <- nrow(eig)
k_max <- min(30, n_dims)

cum_var <- eig[, "cumulative percentage of variance"]
idx_20  <- which(cum_var >= 20)[1]

if (!is.na(idx_20)) {
  k <- min(idx_20, k_max)
} else {
  k <- k_max   # if never reaches 20%, just use k_max
}

k

X_famd <- famd_coords[, 1:k, drop = FALSE]

library(Rtsne)
set.seed(123)
tsne_res <- Rtsne(
  X_famd,
  perplexity = 30,      # you can try 20–50
  theta      = 0.5,
  verbose    = TRUE
)

tsne_df <- data.frame(
  tSNE1   = tsne_res$Y[,1],
  tSNE2   = tsne_res$Y[,2],
  relapse = factor(y)
)

ggplot(tsne_df, aes(tSNE1, tSNE2, color = relapse)) +
  geom_point(alpha = 0.5, size = 0.7) +
  scale_color_manual(values = c("grey70", "red")) +
  theme_minimal() +
  labs(title = "t-SNE on FAMD components",
       color = "Relapse")


library(uwot)
set.seed(123)
umap_res <- umap(
  X_famd,
  n_neighbors = 30,
  min_dist    = 0.1,
  metric      = "euclidean"
)

umap_df <- data.frame(
  UMAP1   = umap_res[,1],
  UMAP2   = umap_res[,2],
  relapse = factor(y)
)

ggplot(umap_df, aes(UMAP1, UMAP2, color = relapse)) +
  geom_point(alpha = 0.5, size = 0.7) +
  scale_color_manual(values = c("grey70", "red")) +
  theme_minimal() +
  labs(title = "UMAP on FAMD components",
       color = "Relapse")


#######                         #######
#### Linear Discriminant Analysis ####
# LDA = projecting data onto a lower-dim space that maximizes the separability between different classes
library(MASS)

predictor_vars <- c(nominal_vars, ordinal_vars, numeric_vars)

df_lda <- df_mixed %>%
  dplyr::select(all_of(c(target_var, predictor_vars))) %>% # Keeps only 'outcome5', all predictors
  
  tidyr::drop_na(all_of(c(target_var, predictor_vars))) # removes rows with missing values

str(df_lda[[target_var]]) # Outcome must be a factor
table(df_lda[[target_var]])

# Fit LDA
form <- as.formula(paste(target_var, "~ ."))

lda_fit <- lda(form, data = df_lda)
lda_fit

# Plot
dim(lda_pred$x)
colnames(lda_pred$x)


lda_plot_df <- data.frame(
  LD1 = lda_pred$x[, 1],
  outcome5 = df_lda[[target_var]]
)

ggplot(lda_plot_df, aes(x = LD1, fill = outcome5)) +
  geom_density(alpha = 0.4) +
  theme_minimal() +
  labs(
    title = "LDA: Separation of Relapse vs No Relapse on LD1",
    x = "LD1",
    fill = "Outcome (5y)"
  )

ggplot(lda_plot_df, aes(x = outcome5, y = LD1, color = outcome5)) +
  geom_jitter(width = 0.2, alpha = 0.5, size = 1) +
  theme_minimal() +
  labs(
    title = "LDA scores (LD1) by 5-year outcome",
    x = "Outcome (5y)",
    y = "LD1"
  )

ggplot(lda_plot_df, aes(x = outcome5, y = LD1, fill = outcome5)) +
  geom_boxplot(alpha = 0.5) +
  theme_minimal() +
  labs(title = "LDA (LD1) Scores by Outcome", x = "Outcome (5y)", y = "LD1")
