

###############################
#
# Purpose: Data Exploration pt.4!
# Name: Lea Gschwenter
# Finalizing Dataframe, Distribution of NAs, Distirbution of variables
#
###############################

library(Amelia)
library(corrplot)
library(reshape2)
library(dplyr)

  ## Defining Variable Types ##
nominal_vars <- c(
  "cant","nat","civ","lat","topo","mph",
  "tt1","tt2","tt3", "tt4", "lymph","ven","outcome",
  "her2rec", "sfu", "m_detec", "y_ptnm", "cm", "icd"
)

ordinal_vars <- c("pt","pn","stg_filled","grd")

numeric_vars <- c(
  "pathsize", "time_dx_to_tx", "time_days", "follow_up_year",
  "follow_up_age", "exit_year", "exit_age", "relapse_year", "relapse_age",
  "index_age", "index_year", "birth_year", "tumid", "patid", "pr_pct", "er_pct",
  "treatm_age"
)

# Converting Numeric + Ordinal Cat Variables
for (v in intersect(numeric_vars, names(df_patient))) {
  df_patient[[v]] <- as.numeric(df_patient[[v]])
}

for (v in intersect(nominal_vars, names(df_patient))) {
  df_patient[[v]] <- factor(df_patient[[v]])
}

# Converting Ordinal Variables
# Defining the Order
table(df_patient$grd)
table(df_patient$stg_filled)
table(df_patient$pt)
table(df_patient$pn)

pt_levels  <- c("0","1","1mi", "1a","1b","1c","2","3","4","4a","4b","4c","4d")
pn_levels  <- c(
  "0",   
  "1", "1mi" ,"1a", "1b", "1c",
  "2", "2a", "2b",
  "3", "3a", "3b", "3c")

stg_levels <- c("IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV")
grd_levels <- c("1","2","3")

ord_spec <- list(pt = pt_levels, # Create a list of the orders
                 pn = pn_levels, 
                 stg_filled = stg_levels, 
                 grd = grd_levels)

for (v in intersect(ordinal_vars, names(df_patient))) {
  df_patient[[v]] <- factor(df_patient[[v]], levels = ord_spec[[v]], ordered = TRUE)
}


  ## Missingness Columns + Patients ##
exclude_cols <- c("relapse_age", "relapse_year", "icd", "tt1_group_label", "tt1_code_chr",
                  "tt1_org", "tt2_group_label", "tt2_code_chr", "tt2_org", "mph_group_label mph_group_label,",
                  "mph_code", "mph_org")

na_summary <- data.frame(
  Variable = setdiff(names(df_patient), exclude_cols),
  NA_Count = sapply(df_patient[ , setdiff(names(df_patient), exclude_cols), drop=FALSE],
                    function(x) sum(is.na(x))),
  stringsAsFactors = FALSE
)

na_summary$NA_Percent <- round(100 * na_summary$NA_Count / nrow(df_patient), 2)
na_summary <- na_summary[order(-na_summary$NA_Percent), ]
print(na_summary)

# Dropping Columns with too many NAs + that are not needed
drop_na_cols <- c("cn", "ct", "tt4", "tt3")
df_patient <- df_patient[, setdiff(names(df_patient), drop_na_cols), drop = FALSE]


# NA Distribution Patients
df_no_excl <- df_patient[ , setdiff(names(df_patient), exclude_cols), drop=FALSE]
na_per_patient <- rowSums(is.na(df_no_excl))

table(na_per_patient)
round(100 * table(na_per_patient) / nrow(df_patient), 2)

na_pct_patient <- rowSums(is.na(df_no_excl)) / ncol(df_no_excl) * 100
hist(na_pct_patient,
     breaks = 18,
     main   = "Distribution of % Missing per Patient",
     xlab   = "Percentage of missing variables per patient",
     ylab   = "Number of patients",
     col    = "lightblue")

# NA's per outcome (Relapse vs Non-Relapse)
na_pct_by_outcome <- data.frame(
  outcome = df_patient$outcome,
  na_pct  = na_pct_patient
)

for (o in unique(na_pct_by_outcome$outcome)) {
  hist(na_pct_by_outcome$na_pct[na_pct_by_outcome$outcome == o],
       main=paste("NAs for Outcome Type:", o),
       xlab="% missing columns per patient",
       col="lightgreen", breaks=20, xlim=c(0,55))
}

table(df_patient$outcome)


# Distribution of Variables
# Numeric
numeric_vars <- c(
  "pathsize", "time_dx_to_tx", "time_days", "follow_up_year",
  "follow_up_age", "exit_year", "exit_age", "relapse_year", "relapse_age",
  "index_age", "index_year", "birth_year", "pr_pct", "er_pct", "treatm_age"
)


for (v in intersect(numeric_vars, names(df_patient))) {
  df_patient[[v]] <- suppressWarnings(as.numeric(df_patient[[v]]))
}

par(mfrow = c(2,2))
for (v in intersect(numeric_vars, names(df_patient))) {
  hist(df_patient[[v]], main=paste("Histogram of", v),
       xlab=v, col="lightblue", breaks=30)
}
par(mfrow = c(1,1))


categorical_vars <- c(
  "cant","nat","civ","lat","topo","mph",
  "tt1","tt2","tt3", "tt4", "lymph","ven","outcome",
  "her2rec", "sfu", "m_detec", "y_ptnm", "pr_status", "er_status",
  "pt","pn","stg_filled","grd"
)

par(mfrow = c(2,2))
for (v in intersect(categorical_vars, names(df_patient))) {
  counts <- table(df_patient[[v]])
  barplot(counts, main=paste("Distribution of", v),
          las=2, col="lightyellow", ylab="Count")
}
par(mfrow = c(1,1))




  ## Missingness Explored in more Detail ##
# Missingness Map
missmap(df_patient[,-c(1:8)], main="Missingness Map")

# Correlation among Missing
miss_matrix <- is.na(df_patient[,-c(1:8)])
miss_matrix <- miss_matrix[, colSums(miss_matrix) > 0]
cor_missing <- cor(miss_matrix)

corrplot(cor_missing,
         method="color",
         order="hclust",
         col=colorRampPalette(c("blue","white", "red"))(200),
         type="upper",
         tl.col="black", tl.srt=90,
         title="Correlation of Missingness",
         mar=c(0,0,2,0))

with(df_patient, tapply(is.na(er_pct), index_year, mean))


  ## Proportion of Missing by Year of Diagnosis ##
vars_to_check <- c("er_pct", "pr_pct", "her2rec", 
                   "pt", "pn", "grd", "stg_filled", "pathsize", "civ", 
                   "tt2", "lymph", "ven", "y_ptnm")

# Missingness proportion by year
miss_by_year <- sapply(vars_to_check, function(v) {
  tapply(is.na(df_patient[[v]]), df_patient$index_year, mean)
})

miss_by_year <- as.data.frame(miss_by_year)
miss_by_year$Year <- as.numeric(rownames(miss_by_year))

# Plot
miss_long <- melt(miss_by_year, id.vars="Year",
                  variable.name="Variable", value.name="MissingRate")
ggplot(miss_long, aes(x=Year, y=MissingRate, color=Variable)) +
  geom_line(size=1) +
  geom_point() +
  scale_y_continuous(labels=scales::percent_format(accuracy=1)) +
  labs(title="Proportion Missing by Year of Diagnosis",
       x="Year of diagnosis", y="% Missing") +
  theme_minimal() +
  theme(legend.position="bottom")

# Set y_ptnm NAs = Unknown, only started collecting in 2020
# Pathsize missing upwards trend
