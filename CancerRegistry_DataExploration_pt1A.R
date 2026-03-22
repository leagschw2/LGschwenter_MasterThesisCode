
###############################
#
# Purpose: Data Exploration pt.1!
# Name: Lea Gschwenter
#
##############################

library(dplyr)
library(ggplot2)

# ----------------------------- Original Data -------------------------------- #

## Original Data ##
df <- read.csv("/Users/lea/Desktop/Daten Jahresbericht 2024/daten_jahresbericht_1980_2022_20250723_kurz.csv", header = TRUE, sep = ";")
df$tumid <- as.integer(df$tumid)
df$patid <- as.integer(df$patid)

original_rows <- nrow(df) # 320,845
original_cols <- ncol(df) # 48

  ## Merging Relapse Columns to main Dataframe (df) ##
rlps <- read.csv("/Users/lea/Desktop/Daten Jahresbericht 2024/20250919_med_FU_age.csv", header = TRUE, sep = ";")
rlps$PID <- as.integer(rlps$PID)
rlps$DATE_OPEN <- as.Date(rlps$DATE_OPEN, tryFormats = c("%Y-%m-%d","%d.%m.%Y","%Y%m%d","%m/%d/%Y","%d/%m/%Y"))

# Drop Empty Rows
empty_row <- is.na(rlps$EVENT_TYPE)
sum(empty_row) # 9649
rlps <- rlps[!empty_row, ]

# Keep relapse age + relapse year
rel <- rlps[rlps$EVENT_TYPE == 4 & !is.na(rlps$age_relapse), c("PID", "TID","age_relapse", "DATE_OPEN")]
rel$PID <- as.integer(rel$PID)
rel$TID <- as.integer(rel$TID)
rel$relapse_year <- format(rel$DATE_OPEN, "%Y")

length(unique(rlps$PID)) # 33279
length(unique(rlps$TID)) # 34616, so 1337 patients relapsed more than once

rel_sorted <- rel[order(rel$PID, rel$age_relapse, rel$DATE_OPEN), ]
rel_first <- rel_sorted[!duplicated(rel_sorted$PID), ]
rel_first <- rel_first[, !(names(rel_first) %in% c("PID","DATE_OPEN"))]

# Add to Original Dataframe, binarize
rownames(rel_first) <- NULL
df <- merge(df, rel_first, by.x = "tumid", by.y = "TID", all.x = TRUE)
df$relapse <- as.integer(!is.na(df$age_relapse))
df <- df[-276778, ]


# Check
sum(df$relapse) # Number Relapses: 5625
table(df$relapse_year)
hist(as.numeric(df$relapse_year), breaks = 40,
     main = "Distribution of Relapse Years", xlab = "Relapse Year")

  ## Merging Ly Columns to main Dataframe (df) ##
lymph <- read.csv("/Users/lea/Desktop/Daten Jahresbericht 2024/Zusatzdaten_lymph_ven_inv.csv", header = TRUE, sep = ";")
lymph <- lymph[, c(2:4)]
lymph$tumid <- as.character(lymph$tumid)
df$tumid    <- as.character(df$tumid)
df <- merge(df, lymph, by = "tumid", all.x = TRUE)

# ----------------------------- Filter for Breast Cancer Only -------------------------------- #
# Subset dataset to only patients with breast as the primary tumor site
# Use ICDO3 (Topographie)
# Breast = C50_, so only keep these rows
# C500, C501, C502, C503, C504, C505, C506, C508, C509

df_breast <- df[grepl("^C50", df$topo), ]
breast_rows <- nrow(df_breast) # 43,972
breast_cols <- ncol(df_breast) # 52

# ----------------------------- Removing Columns with only NAs -------------------------------- #

## Removing Columns with NA's in all rows ##
df_cleaned <- df_breast[, colSums(is.na(df_breast)) < nrow(df_breast)]

cleaned_rows <- nrow(df_cleaned) # 43,972
cleaned_cols <- ncol(df_cleaned) # 49

# Features Removed
dropped_columns <- names(df_breast)[colSums(is.na(df_breast)) == nrow(df_breast)]
print(dropped_columns) # mmt: Behandlungsmonat, yyt: Behandlungsjahr, her2me: HER2 Methode


# ----------------------------- Variable Types -------------------------------- #
  ## Checking Variable Types ##
column_classes <- sapply(df_cleaned, class)

# Number of numerical and categorical features
numeric_features <- names(column_classes[column_classes %in% c("numeric", "integer")])
categorical_features <- names(column_classes[column_classes %in% c("factor", "character")])

length(numeric_features) # 30
print(numeric_features)

length(categorical_features) # 18
print(categorical_features)

# Defining Variable Types
numerical_vars <- c("patid", "tumid", "yyb", "yyi", "age_i", "pathsize",
                    "age_t", "yyf", "age_f", "er", "pr", "age_relapse",
                    "relapse_year")
categorical_vars <- setdiff(names(subset(df_cleaned)), numerical_vars)

# Convert numerical variables to numeric + categorical variables to factors
df_cleaned[numerical_vars] <- lapply(df_cleaned[numerical_vars], as.numeric)
df_cleaned[categorical_vars] <- lapply(df_cleaned[categorical_vars], as.factor)

# Check
str(df_cleaned[, c(numerical_vars[1:3], categorical_vars[1:10])])

  ## Range of Numeric Variables ##
num_summary <- lapply(df_cleaned[numerical_vars], function(x) {
  list(
    min = min(x, na.rm = TRUE),
    max = max(x, na.rm = TRUE),
    n_unique = length(unique(x[!is.na(x)]))
  )
})

for (var in names(num_summary)) {
  cat(var, 
      ": min =", num_summary[[var]]$min, 
      ", max =", num_summary[[var]]$max, 
      ", unique values =", num_summary[[var]]$n_unique, "\n")
}

  ## Levels of each Categorical Variable
cat_summary <- lapply(df_cleaned[categorical_vars], function(x) levels(droplevels(x)))
for (var in names(cat_summary)) {
  cat("\n", var, ":\n", paste(cat_summary[[var]], collapse = ", "), "\n")
}

# Number of Levels of each Categorical Variable
n_levels <- sapply(df_cleaned[categorical_vars], function(x) nlevels(droplevels(x)))
for (var in names(n_levels)) {
  cat(var, ": ", n_levels[[var]], " levels\n")
}


# ----------------------------- Converting 9, 999, 9999, 99, "", ... to NA -------------------------------- #
# 1. Convert all empty string entries ("") to NA
df_cleaned[df_cleaned == ""] <- NA

# 2. Variables where 9 represents unknown
for (var in c("bd", "lat", "beh", "civ", "m_detec", "y_ptnm", 
              "grd", "sfu", "her2rec")) {
  df_cleaned[[var]] <- as.character(df_cleaned[[var]])
  df_cleaned[[var]][df_cleaned[[var]] == "9"] <- NA
  df_cleaned[[var]] <- as.factor(df_cleaned[[var]])
}

for (var in c("lymph", "ven")) {
  df_cleaned[[var]] <- as.character(df_cleaned[[var]])

    df_cleaned[[var]][df_cleaned[[var]] == "9"] <- NA
  # Keep 8 as "Cannot_assess"
  df_cleaned[[var]][df_cleaned[[var]] == "8"] <- "Cannot_assess"
  
  df_cleaned[[var]] <- as.factor(df_cleaned[[var]])
}


# 3. Variables where 99 represents unknown
for (var in c("ct", "cn", "cm", "pt", "pn", "pm", "stg")) {
  df_cleaned[[var]] <- as.character(df_cleaned[[var]])
  df_cleaned[[var]][df_cleaned[[var]] %in% c("99")] <- NA
  df_cleaned[[var]][df_cleaned[[var]] == "X"] <- NA
  df_cleaned[[var]][df_cleaned[[var]] == "88"] <- NA
  
  
  
  df_cleaned[[var]] <- as.factor(df_cleaned[[var]])
}

# 4. Treatment variables: 999 represents unknown
for (var in c("tt1", "tt2", "tt3", "tt4", "tt5")) {
  df_cleaned[[var]] <- as.character(df_cleaned[[var]])
  df_cleaned[[var]][df_cleaned[[var]] %in% c("999")] <- NA
  df_cleaned[[var]][df_cleaned[[var]] == "998"] <- "No_treatment"
  df_cleaned[[var]] <- as.factor(df_cleaned[[var]])
}

# 5. Individual Replacements
for (var in c("yyb", "yyf", "nat")) {
  df_cleaned[[var]] <- as.numeric(df_cleaned[[var]])
  df_cleaned[[var]][df_cleaned[[var]] == 9999] <- NA
}

df_cleaned$age_i[df_cleaned$age_i == 99999] <- NA

for (var in c("pathsize")) {
  df_cleaned[[var]] <- as.numeric(df_cleaned[[var]])
  df_cleaned[[var]][df_cleaned[[var]] == 999] <- NA
}

table(df_cleaned$er)
table(df_cleaned$pr)

# Recode values for ER and PR
for (var in c("er", "pr")) {
  df_cleaned[[var]] <- as.numeric(df_cleaned[[var]])  # make sure numeric
  df_cleaned[[var]][df_cleaned[[var]] == 222] <- 0
}

# Recode values for sfu
df_cleaned$sfu[df_cleaned$sfu == "3"] <- NA

# ----------------------------- Recoding ER/PR Variable -------------------------------- #

# Function to process receptor variables
process_receptor <- function(df, var_name) {
  
  original_var <- paste0(var_name, "_original")  # Save original
  pct_var <- paste0(var_name, "_pct")            # Continuous %
  status_var <- paste0(var_name, "_status")      # Categorical status
  
  # Save original
  df[[original_var]] <- df[[var_name]]
  
  # Create continuous % variable
  df[[pct_var]] <- as.numeric(df[[var_name]])
  df[[pct_var]][df[[var_name]] == "333"] <- NA   # Known positive, but % unknown
  df[[pct_var]][df[[var_name]] == "888"] <- NA   # Not performed
  df[[pct_var]][df[[var_name]] == "999"] <- NA   # Unknown
  
  # Create categorical status variable
  df[[status_var]] <- case_when(
    # Numeric values 0-100
    !is.na(as.numeric(df[[var_name]])) & 
      as.numeric(df[[var_name]]) >= 0 & 
      as.numeric(df[[var_name]]) <= 100 ~ 
      ifelse(as.numeric(df[[var_name]]) > 0, "Positive", "Negative"),
    
    # Special codes
    df[[var_name]] == "333" ~ "Positive_NOS",      # NOS = Not Otherwise Specified
    df[[var_name]] == "888" ~ "Not_performed",
    df[[var_name]] == "999" ~ NA_character_,       # True unknown → impute
    
    TRUE ~ NA_character_
  )
  
  df[[status_var]] <- factor(df[[status_var]], 
                             levels = c("Negative", "Positive", "Positive_NOS", "Not_performed"))
  
  return(df)
}

# Apply to ER and PR
df_cleaned <- process_receptor(df_cleaned, "er")
df_cleaned <- process_receptor(df_cleaned, "pr")

# Result:
# - er_pct: continuous 0-100 (or NA)
# - er_status: "Negative", "Positive", "Positive_NOS", "Not_performed", or NA
# - pr_pct: continuous 0-100 (or NA)
# - pr_status: "Negative", "Positive", "Positive_NOS", "Not_performed", or NA


# ----------------------------- Post-Cleaning Values Check -------------------------------- #
# Redefine Variable Types
df_cleaned[numerical_vars] <- lapply(df_cleaned[numerical_vars], as.numeric)
df_cleaned[categorical_vars] <- lapply(df_cleaned[categorical_vars], as.factor)

# Recalculate numeric summaries
num_summary_clean <- lapply(df_cleaned[numerical_vars], function(x) {
  list(
    min = min(x, na.rm = TRUE),
    max = max(x, na.rm = TRUE),
    n_unique = length(unique(x[!is.na(x)]))
  )
})

for (var in names(num_summary_clean)) {
  cat(var, 
      ": min =", num_summary_clean[[var]]$min, 
      ", max =", num_summary_clean[[var]]$max, 
      ", unique values =", num_summary_clean[[var]]$n_unique, "\n")
}

# Recalculate categorical levels (excluding NA)
cat_summary_clean <- lapply(df_cleaned[categorical_vars], function(x) levels(droplevels(x)))
for (var in names(cat_summary_clean)) {
  cat("\n", var, ":\n", paste(cat_summary_clean[[var]], collapse = ", "), "\n")
}

# Recalculate number of levels
n_levels_clean <- sapply(df_cleaned[categorical_vars], function(x) nlevels(droplevels(x)))
for (var in names(n_levels_clean)) {
  cat(var, ": ", n_levels_clean[[var]], " levels\n")
}

# ----------------------------- Dropping Variables -------------------------------- #

vars_to_exclude <- c(
  "mmi",   # Month of diagnosis, less relevant (have year)
  "mmb",   # Month of birth, less relevant
  "mmf",   # Month of last follow-up or death
  "tt5",   # 5th line of treatment – too many missing (94%)
  "pm"     # Too many missing (99.5%) 
)

df_cleaned2 <- df_cleaned[ , !(names(df_cleaned) %in% vars_to_exclude)]

dim(df_cleaned2) # 43972    45

# ----------------------------- Remove Patients where cancer found post-death --------------------------- #
sum(df_cleaned2$dcn == 1 | df_cleaned2$bd == 0) # 410

df_cleaned2 <- df_cleaned2[!(df_cleaned2$dcn == 1 | df_cleaned2$bd == 0), ]

nrow(df_cleaned2) # 43,562
ncol(df_cleaned2) # 45

sum(df_cleaned2$m_detec == 6, na.rm = TRUE) # 102

df_cleaned2 <- df_cleaned2[
  is.na(df_cleaned2$m_detec) | df_cleaned2$m_detec != 6,
]

nrow(df_cleaned2) # 43,460
ncol(df_cleaned2) # 45

# Keep ONLY patients between Age 18-80
cond <- df_cleaned2$age_i >= 6574 & df_cleaned2$age_i <= 29220
removed <- df_cleaned2[!cond, , drop = FALSE]
sum(removed$relapse == 1, na.rm = TRUE) # 48 patients with relapse removed
nrow(removed) # 5551 patients removed


df_cleaned2 <- df_cleaned2[
  df_cleaned2$age_i >= 6574 & df_cleaned2$age_i <= 29220, # Removes 5551 patients
]

# ----------------------------- NA's per Column -------------------------------- #

# Number and % NA's
na_summary <- data.frame(
  variable = names(df_cleaned2),
  n_missing = sapply(df_cleaned2, function(x) sum(is.na(x))),
  pct_missing = sapply(df_cleaned2, function(x) mean(is.na(x)) * 100)
)

na_summary <- na_summary[order(-na_summary$pct_missing), ]
print(na_summary, row.names = FALSE)

# ----------------------------- NA's per Row -------------------------------- #

df_cleaned2$na_count <- rowSums(is.na(df_cleaned2)) # number NAs per row
df_cleaned2$na_pct <- rowMeans(is.na(df_cleaned2)) * 100 # %

hist(df_cleaned2$na_pct,
     breaks = 20,
     col = "skyblue",
     border = "white",
     main = "Distribution of Missing Data per Patient",
     xlab = "Percentage of Missing Values",
     ylab = "Number of Patients")

# ----------------------------- Exploring NAs Over Time -------------------------------- #

## Plotting Missing Data over Time ##
df_cleaned2$na_count <- rowSums(is.na(df_cleaned2))
df_cleaned2$na_pct <- rowMeans(is.na(df_cleaned2)) * 100

# Summarise average missing values by year (yyi)
na_by_year <- df_cleaned2 %>%
  group_by(yyi) %>%
  summarise(
    n_patients = n(),
    avg_na = mean(na_count, na.rm = TRUE),
    avg_na_pct = mean(na_pct, na.rm = TRUE)
  ) %>%
  arrange(yyi)

plot(na_by_year$yyi, na_by_year$avg_na_pct,
     type = "b",                         # line + points
     col = "steelblue",
     pch = 19,
     xlab = "Diagnosis Year",
     ylab = "Avg % Missing per Patient",
     main = "Missing Data Over Time")


## Missing Data of Features at different time periods
# Define periods
df_cleaned2 <- df_cleaned2 %>%
  mutate(period = case_when(
    yyi >= 1980 & yyi <= 1990 ~ "1980–1990",
    yyi >= 1991 & yyi <= 2010 ~ "1991–2010",
    yyi >= 2011 & yyi <= 2022 ~ "2011–2022",
    TRUE ~ "Other"
  ))

df_periods <- df_cleaned2 %>%
  filter(period %in% c("1980–1990", "1991–2010", "2011–2022"))

# Calculate missing
missing_by_period <- df_periods %>%
  group_by(period) %>%
  summarise(across(
    .cols = everything(),
    .fns = ~mean(is.na(.)) * 100,
    .names = "{.col}"
  )) %>%
  t() %>%
  as.data.frame()

colnames(missing_by_period) <- missing_by_period[1, ]
missing_by_period <- missing_by_period[-1, ]
missing_by_period <- missing_by_period %>%
  mutate(variable = rownames(missing_by_period)) %>%
  dplyr::select(variable, `1980–1990`, `1991–2010`, `2011–2022`) %>%
  mutate(across(c(`1980–1990`, `1991–2010`, `2011–2022`), as.numeric)) %>%
  arrange(desc(`1980–1990`))

head(missing_by_period[order(-missing_by_period$`1980–1990`), ], 20)
head(missing_by_period[order(-missing_by_period$`2011–2022`), ], 20)


# ----------------------------- Plotting Features -------------------------------- #

# Numeric Variables
par(mfrow = c(2, 2))

for (var in c("patid", "tumid", "yyb", "yyi", "age_i", "pathsize",
              "age_t", "yyf", "age_f", "er", "pr", "age_relapse",
              "relapse_year", "er_pct", "pr_pct")) {
  hist(df_cleaned2[[var]],
       main = paste("Distribution of", var),
       xlab = var,
       col = "skyblue",
       border = "white")
}
par(mfrow = c(1, 1))

# Categorical Variables
par(mfrow = c(2,2))

for (var in c("sex", "cant", "nat", "bd", "dcn", "lat", "beh", "m_detec", 
              "mph", "y_ptnm", "grd", "her2rec", "cm", "mp_ind",
              "her2rec", "icd", "topo", "cn", "pt", "pn", "stg", "sfu",
              "icd10_2", "cancer_grp2", "civ", "ct", "relapse", "lymph", "ven",
              "pr_status", "er_status")) {
  counts <- table(df_cleaned2[[var]])
  barplot(counts,
          main = paste("Distribution of", var),
          col = "darkseagreen4",
          border = "white",
          las = 2)  
}
par(mfrow = c(1, 1))

