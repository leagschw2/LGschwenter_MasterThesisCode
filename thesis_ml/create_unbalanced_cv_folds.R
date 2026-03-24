# Create CV folds for unbalanced dataset
# This script creates 5-fold CV splits matching your existing pipeline structure

library(dplyr)
library(caret)

# Set seed for reproducibility
set.seed(42)

# Load the unbalanced training data
train_data <- read.csv("~/Desktop/train_imputed_missForest.csv")

# Create 5 folds using the same indices as your other balanced methods
# (If you have saved fold indices, use those for consistency)
folds <- createFolds(train_data$outcome5, k = 5, list = TRUE, returnTrain = FALSE)

# Create output directory
output_dir <- "~/Desktop/CV_UNBALANCED"
dir.create(output_dir, showWarnings = FALSE)

# Generate each fold
for (fold_num in 1:5) {
  val_indices <- folds[[fold_num]]
  train_indices <- setdiff(1:nrow(train_data), val_indices)
  
  # Split data
  train_fold <- train_data[train_indices, ]
  val_fold <- train_data[val_indices, ]
  
  # Save files with naming convention matching your pipeline
  train_file <- file.path(output_dir, paste0("train_fold", fold_num, "_UNBALANCED.csv"))
  val_file <- file.path(output_dir, paste0("val_fold", fold_num, "_unbalanced.csv"))
  
  write.csv(train_fold, train_file, row.names = FALSE)
  write.csv(val_fold, val_file, row.names = FALSE)
  
  cat(sprintf("Fold %d created: %d train, %d val (relapse rate: %.3f / %.3f)\n",
              fold_num, nrow(train_fold), nrow(val_fold),
              mean(train_fold$outcome5), mean(val_fold$outcome5)))
}

cat("\n✓ Unbalanced CV folds created successfully in:", output_dir, "\n")
