
###############################
#
# Purpose: Data Exploration pt.2!
# Name: Lea Gschwenter
#
###############################

# _______________________ Comparing icd, icd10_2, cancer_grp2 Entries ____________________ #

# Define new label mappings
icd_c50      <- c("C50", "C500", "C501", "C502", "C503", "C504", "C505", "C506", "C508", "C509")
icd_c825     <- c("C82", "C83", "C84", "C85")
icd_c88      <- c("C88", "C884")
icd_d05      <- c("D05", "D050", "D051", "D057", "D059")
icd_d48      <- c("D48", "D486")

# Recode ICD
df_cleaned2$ICD_group <- with(df_cleaned2,
                              ifelse(icd %in% icd_c50,  "C50",
                                     ifelse(icd %in% icd_c825, "C82-85",
                                            ifelse(icd %in% icd_c88,  "C88",
                                                   ifelse(icd %in% icd_d05,  "D05",
                                                          ifelse(icd %in% icd_d48,  "D48", NA))))))

# Recode ICD10_2
df_cleaned2$ICD10_group <- with(df_cleaned2,
                                ifelse(icd10_2 == "C50",   "C50",
                                       ifelse(icd10_2 %in% c("C82", "C83", "C84", "C85"), "C82-85",
                                              ifelse(icd10_2 == "C88",   "C88",
                                                     ifelse(icd10_2 == "D05",   "D05",
                                                            ifelse(icd10_2 == "D48",   "D48", NA))))))

# Recode Cancer_grp2
df_cleaned2$Cancer_group <- with(df_cleaned2,
                                 ifelse(cancer_grp2 == "C50",           "C50",
                                        ifelse(cancer_grp2 == "C82-C85, C96",  "C82-85",
                                               ifelse(cancer_grp2 == "C88",           "C88",
                                                      ifelse(cancer_grp2 == "D05",           "D05",
                                                             ifelse(cancer_grp2 == "D48",           "D48", NA))))))


table(df_cleaned2$ICD_group, df_cleaned2$ICD10_group, useNA = "ifany")
table(df_cleaned2$ICD_group, df_cleaned2$Cancer_group, useNA = "ifany")
table(df_cleaned2$ICD10_group, df_cleaned2$Cancer_group, useNA = "ifany")

sum(df_cleaned2$ICD_group == df_cleaned2$ICD10_group & 
      df_cleaned2$ICD_group == df_cleaned2$Cancer_group, na.rm = TRUE) # 36,600


# -------------------------------- Edits to the Dataset ---------------------------------------- #

# Only Keep Patients in C50, C500-C509
valid_codes <- c("C50", paste0("C50", 0:9))

df_cleaned2 <- df_cleaned2 %>%
  filter(icd %in% valid_codes,
         icd10_2 %in% valid_codes,
         cancer_grp2 %in% valid_codes)

table(df_cleaned2$icd)
table(df_cleaned2$icd10_2)
table(df_cleaned2$cancer_grp2)

# Only keep women, Sex = 2
# Remove any Patients with In Situ Breast Cancer
# Remove Patients with mph = 8540, 8541, 8543 (Paget Cancer)
df_cleaned2 <- df_cleaned2 %>%
  filter(
    sex == "2",
    !(mph %in% c("8540", "8541", "8543")),
    beh != "2"
  )

# _______________________ Follow-Up Variables ____________________ #

# Follow-up time in years
df_cleaned2$followup_years <- df_cleaned2$yyf - df_cleaned2$yyi
df_cleaned2$followup_years <- as.numeric(df_cleaned2$followup_years)


# Follow-up time in age (days)
df_cleaned2$followup_age <- df_cleaned2$age_f - df_cleaned2$age_i
df_cleaned2$followup_age   <- as.numeric(df_cleaned2$followup_age)


summary(df_cleaned2$followup_years)
summary(df_cleaned2$followup_age)

hist(df_cleaned2$followup_years,
     breaks = 30, col = "skyblue", border = "white",
     main = "Follow-up Time (Years)",
     xlab = "Years of Follow-up")

hist(df_cleaned2$followup_age,
     breaks = 30, col = "skyblue", border = "white",
     main = "Follow-up Time (Age Difference)",
     xlab = "Age_f - Age_i")


# New Feature: Time between Diagnosis + Treatment
df_cleaned2$time_dx_to_tx <- df_cleaned2$age_t - df_cleaned2$age_i
df_cleaned2$time_dx_to_tx[df_cleaned2$time_dx_to_tx < 0] <- NA
df_cleaned2$time_dx_to_tx  <- as.numeric(df_cleaned2$time_dx_to_tx)


summary(df_cleaned2$time_dx_to_tx)
range(df_cleaned2$time_dx_to_tx, na.rm = TRUE)

# Inspect Extreme Value in time_dx_to_tx
x <- df_cleaned2$time_dx_to_tx
idx_top30 <- order(-x)[1:30]
df_cleaned2$time_dx_to_tx[idx_top30] <- NA # Maybe Remove Completely???
max(df_cleaned2$time_dx_to_tx, na.rm = TRUE)

hist(df_cleaned2$time_dx_to_tx,
     col    = "skyblue",
     main   = "Time from Diagnosis to Treatment (Top 30 removed)",
     xlab   = "Days")


# ------------------------ Defining Second Primary Tumor -------------------------------- #


# # sort rows by patient and diagnosis time
# df <- df_cleaned2[order(df_cleaned2$patid, df_cleaned2$age_i), ]
# 
# # initialize flag
# df$second_primary <- 0L
# 
# # loop over patients
# uids <- unique(df$patid)
# 
# for (id in uids) {
#   rows <- which(df$patid == id)
#   if (length(rows) > 1) {
#     first_age <- df$age_i[rows[1]]     # earliest diagnosis
#     for (j in 2:length(rows)) {
#       # check time gap
#       if (!is.na(df$age_i[rows[j]]) && (df$age_i[rows[j]] - first_age) > 0) {
#         df$second_primary[rows[j]] <- 1L
#       }
#     }
#   }
# }
# 
# # check results
# table(df$second_primary) # 1738 Second Primary Tumors


# ------------------------ Defining Relapse OG -------------------------------- #


# Recurrent Breast Cancer: Same Morphology, can have different Topography
# Second Primary Breast Cancer: Can have different Morphology and different Topography

# Create two new columns: (1) Recurrent, (2) Second Primary
# First tumor for each patient → always 0 for both columns.
# Every subsequent tumor → flagged as Second Primary
# If morphology matches any earlier tumor → also flagged as Recurrent

# df_cleaned2 <- df_cleaned2[order(df_cleaned2$patid, df_cleaned2$age_i), ]
# 
# df_cleaned2$relapse_recurrent  <- 0L
# df_cleaned2$relapse_secondprim <- 0L
# 
# uids <- unique(df_cleaned2$patid)
# 
# for (id in uids) {
#   rows <- which(df_cleaned2$patid == id)
#   
#   if (length(rows) > 1) {
#     for (j in 2:length(rows)) {
#       cur <- rows[j]
#       prev <- rows[1:(j-1)]
#       
#       # check age difference (in days)
#       age_diff <- df_cleaned2$age_i[cur] - df_cleaned2$age_i[prev]
#       
#       # if current tumor is diagnosed at the SAME time (age diff == 0), skip (synchronous)
#       if (any(age_diff == 0, na.rm = TRUE)) next
#       
#       # otherwise, count as second primary
#       df_cleaned2$relapse_secondprim[cur] <- 1L
#       
#       # recurrent if morphology matches any earlier tumor
#       if (df_cleaned2$mph[cur] %in% df_cleaned2$mph[prev]) {
#         df_cleaned2$relapse_recurrent[cur] <- 1L
#       }
#     }
#   }
# }
# 
# table(df_cleaned2$relapse_recurrent)
# table(df_cleaned2$relapse_secondprim)

# ------------------------ Subsetting the Dataset 2010-2022 -------------------------------- #

df_post2010 <- df_cleaned2[df_cleaned2$yyi >= 2010 & df_cleaned2$yyi <= 2022, ]
dim(df_post2010) # 16,472    54

table(df_post2010$relapse) # Relapse = 326, subsetting to age 18-80 removed 48 with relapse


#------------------------------------- Mising Values ------------------------- #

# Missing Values Patient Level
df_post2010$na_count <- rowSums(is.na(df_post2010))
df_post2010$na_pct <- rowMeans(is.na(df_post2010)) * 100

hist(df_post2010$na_pct,
     breaks = 30,
     col = "skyblue",
     border = "white",
     main = "Distribution of Missing Data per Patient",
     xlab = "Percentage of Missing Values",
     ylab = "Number of Patients")


# Missing values per column
na_count_col <- colSums(is.na(df_post2010))
na_pct_col   <- colMeans(is.na(df_post2010)) * 100

na_summary <- data.frame(
  variable = names(na_count_col),
  n_missing = na_count_col,
  pct_missing = round(na_pct_col, 2)
)

head(na_summary[order(-na_summary$pct_missing), ], 50)

# -------------------------------- Remove Patients Follow-UP Years = NA ---------------------------------------- #

sum(is.na(df_post2010$followup_years)) # 14
df_post2010 <- df_post2010[!is.na(df_post2010$followup_years), ]

sum(is.na(df_post2010$followup_years)) # 0


# Again
df_post2010$na_count <- rowSums(is.na(df_post2010))
df_post2010$na_pct <- rowMeans(is.na(df_post2010)) * 100

hist(df_post2010$na_pct,
     breaks = 30,
     col = "skyblue",
     border = "white",
     main = "Distribution of Missing Data per Patient",
     xlab = "Percentage of Missing Values",
     ylab = "Number of Patients")


# Missing values per column
na_count_col <- colSums(is.na(df_post2010))
na_pct_col   <- colMeans(is.na(df_post2010)) * 100

na_summary <- data.frame(
  variable = names(na_count_col),
  n_missing = na_count_col,
  pct_missing = round(na_pct_col, 2)
)

head(na_summary[order(-na_summary$pct_missing), ], 50)

# -------------------------------- Plotting Features ---------------------------------------- #

# Numeric Variables
par(mfrow = c(2, 2))

for (var in c("yyb", "yyi", "age_i", "pathsize", "er", 
              "pr", "age_t", "yyf","age_f", "time_dx_to_tx",
              "followup_age", "followup_years", "age_relapse",
              "relapse_year")) {
  hist(df_post2010[[var]],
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
              "her2rec", "topo","ct", "cn", "pt", "pn", "stg", "sfu", "icd",
              "icd10_2", "cancer_grp2", "civ", "relapse", "lymph", "ven")) {
  counts <- table(df_post2010[[var]])
  barplot(counts,
          main = paste("Distribution of", var),
          col = "darkseagreen4",
          border = "white",
          las = 2)  
}
par(mfrow = c(1, 1))

