
###############################
#
# Purpose: Data Exploration pt.3!
# Name: Lea Gschwenter
#
###############################
library(stringr)

# Split by patient
by_pat <- split(df_post2010, df_post2010$patid)

# For each patient: keep earliest tumor + collapse relapse
patient_level <- lapply(by_pat, function(d) {
  # earliest tumor (min age_i)
  first_tumor <- d[which.min(d$age_i), ]
  
  # collapse relapse: 1 if any tumor relapsed
  first_tumor$relapse <- as.integer(any(d$relapse == 1, na.rm = TRUE))
  
  return(first_tumor)
})

# Combine back
df_patient <- do.call(rbind, patient_level)
rownames(df_patient) <- NULL

table(df_patient$relapse) # 326

# 1) Rename
names(df_patient)[names(df_patient) == "age_i"]         <- "index_age"
names(df_patient)[names(df_patient) == "yyi"]           <- "index_year"
names(df_patient)[names(df_patient) == "age_relapse"]   <- "relapse_age"
names(df_patient)[names(df_patient) == "relapse"]       <- "outcome"
names(df_patient)[names(df_patient) == "age_f"]         <- "follow_up_age"   # absolute age at last FU
names(df_patient)[names(df_patient) == "yyf"]           <- "follow_up_year"
names(df_patient)[names(df_patient) == "yyb"]           <- "birth_year"
names(df_patient)[names(df_patient) == "age_t"]           <- "treatm_age"


## 2) Exit age
df_patient$exit_age <- ifelse(df_patient$outcome == 1 & !is.na(df_patient$relapse_age),
                              df_patient$relapse_age,
                              df_patient$follow_up_age)

## Exit year
df_patient$exit_year <- ifelse(df_patient$outcome == 1 & !is.na(df_patient$relapse_year),
                               df_patient$relapse_year,
                               df_patient$follow_up_year)

## 3) Time-to-event
df_patient$time_days  <- df_patient$exit_age - df_patient$index_age
df_patient$time_years  <- df_patient$exit_year - df_patient$index_year


# Create Dataframe
desired_order <- c(
  "patid","tumid","outcome", "birth_year","index_age","index_year",
  "relapse_age","relapse_year","exit_age","exit_year",
  "follow_up_age","follow_up_year","time_days", "time_years",
  "treatm_age", "time_dx_to_tx"
)

df_patient <- df_patient[, c(desired_order, setdiff(names(df_patient), desired_order))]


# NAs per variable
na_summary <- data.frame(
  variable = names(df_patient),
  pct_missing = round(sapply(df_patient, function(x) mean(is.na(x)) * 100), 2)
)

na_summary <- na_summary[order(-na_summary$pct_missing), ]

head(na_summary, 20)


# _______________________ Filling in Stage Manually ____________________ #

# Checking where cm is missing
table(is.na(df_patient$stg), is.na(df_patient$cm),
      dnn = c("stg_missing", "cm_missing"))

# Recoding Ambiguous Stage
df_patient %>%
  filter(stg %in% c("I", "II", "III")) %>%
  count(stg)

df_patient %>%
  filter(stg %in% c("I", "II", "III")) %>%
  count(stg, pt, pn) %>%
  arrange(stg, pt, pn)

cm_before <- df_patient$cm
stg_before <- df_patient$stg

df_patient <- df_patient %>%
  mutate(
    # --- normalize pt (pathological T) ---
    pt_l = tolower(pt) %>% str_replace("^pt", "") %>% str_replace("^t", ""),
    t_grp = case_when(
      pt_l == "0"                                  ~ "0",
      pt_l == "is"                                 ~ "is",
      pt_l %in% c("1","1a","1b","1c","1mi","1mic") ~ "1",
      pt_l %in% c("2","2a","2b")                   ~ "2",
      pt_l == "3"                                  ~ "3",
      pt_l %in% c("4","4a","4b","4c","4d")         ~ "4",
      TRUE ~ NA_character_
    ),
    
    # --- normalize pn (pathological N) ---
    pn_l = tolower(pn) %>% str_replace("^pn", "") %>% str_replace("^n", ""),
    n_grp = case_when(
      pn_l %in% c("0","0i-","0i+","0(i+)(sn)")       ~ "0",
      pn_l %in% c("1","1a","1b","1c")                ~ "1",
      pn_l == "1mi"                                  ~ "1mi",
      pn_l %in% c("2","2a","2b")                     ~ "2",
      pn_l %in% c("3","3a","3b","3c")                ~ "3",
      TRUE ~ NA_character_
    ),
    
    
    # --- derive stage per your rules (AJCC labels) ---
    stg_derived = case_when(
      !is.na(t_grp) & !is.na(n_grp) & is.na(stg) ~ case_when(
        # T0
        t_grp == "0" & n_grp == "1mi"  ~ "IB",
        t_grp == "0" & n_grp == "1"  ~ "IIA",
        t_grp == "0" & n_grp == "2"  ~ "IIIA",
        
        # T1
        t_grp == "1" & n_grp == "0"  ~ "IA",
        t_grp == "1" & n_grp == "1mi"  ~ "IB",
        t_grp == "1" & n_grp == "1"  ~ "IIA",
        t_grp == "1" & n_grp == "2"  ~ "IIIA",
        t_grp == "1" & n_grp == "3"  ~ "IIIC",
        
        # T2
        t_grp == "2" & n_grp == "0"  ~ "IIA",
        t_grp == "2" & n_grp == "1"  ~ "IIB",
        t_grp == "2" & n_grp == "2"  ~ "IIIA",
        t_grp == "2" & n_grp == "3"  ~ "IIIC",
        
        # T3
        t_grp == "3" & n_grp == "0"  ~ "IIB",
        t_grp == "3" & n_grp == "1"  ~ "IIIA",
        t_grp == "3" & n_grp == "2"  ~ "IIIA",
        t_grp == "3" & n_grp == "3"  ~ "IIIC",
        
        # T4
        t_grp == "4" & n_grp %in% c("0","1","2") ~ "IIIB",
        t_grp == "4" & n_grp == "3"          ~ "IIIC",
        
        TRUE ~ NA_character_
      ),
      TRUE ~ NA_character_
    ),
    
    # if stg is NA and cm == 1, stage is IV
    cm_chr = as.character(cm),
    stg_from_cm = ifelse(is.na(stg) & cm_chr == "1", "IV", NA_character_),
    
    # prefer existing stage; otherwise cm-based, then derived
    stg_filled = coalesce(stg, stg_from_cm, stg_derived),
    
    # --- backfill cm: if cm is NA and stage is IV, set cm = 1 ---
    cm = {
      tmp <- as.character(cm)
      tmp[is.na(tmp) & stg_filled == "IV"] <- "1"
      tmp
    },
    
    # Ambiguous Stage
    stg_refined = case_when(
      # Stage I
      stg_filled == "I" & t_grp == "1" & n_grp == "0"  ~ "IA",
      stg_filled == "I" & t_grp == "1" & n_grp == "1mi" ~ "IB",
      
      # Stage II
      stg_filled == "II" & t_grp == "2" & n_grp == "0" ~ "IIA",
      stg_filled == "II" & t_grp %in% c("2","3") & n_grp == "1" ~ "IIB",
      stg_filled == "II" & t_grp %in% c("2","3") & n_grp == "1mi" ~ "IIB",
      
      # Stage III
      stg_filled == "III" & t_grp %in% c("1","2","3") & n_grp == "2" ~ "IIIA",
      stg_filled == "III" & t_grp == "4" & n_grp %in% c("0","1","2") ~ "IIIB",
      stg_filled == "III" & n_grp == "3" ~ "IIIC",
      
      TRUE ~ stg_filled
    ),
    
    # update final stage (keep existing specific stages)
    stg_filled = if_else(stg_filled %in% c("I","II","III"), stg_refined, stg_filled)

  )

# How many did we fill?
cm_after <- df_patient$cm
sum(is.na(cm_before)) - sum(is.na(cm_after)) # 31


n_stg_missing_before <- sum(is.na(stg_before)) # 5083
n_stg_missing_after <- sum(is.na(df_patient$stg_filled)) # 518 missing
n_stg_missing_before - n_stg_missing_after # 4565


sum(is.na(df_patient$pn)) # 1252
sum(is.na(df_patient$pt)) # 989
sum(is.na(df_patient$pn) & is.na(df_patient$pt)) # 955
sum(is.na(df_patient$pn) & is.na(df_patient$pt) & !is.na(df_patient$stg)) # 586
sum(is.na(df_patient$pn) & is.na(df_patient$pt) & is.na(df_patient$stg)) # 369

sum(is.na(df_patient$pn) & !is.na(df_patient$pt)) # 297
sum(!is.na(df_patient$pn) & is.na(df_patient$pt)) # 34

sum(is.na(df_patient$pn) & !is.na(df_patient$pt) & is.na(df_patient$stg)) + sum(!is.na(df_patient$pn) & is.na(df_patient$pt) & is.na(df_patient$stg)) + sum(is.na(df_patient$pn) & is.na(df_patient$pt) & is.na(df_patient$stg))


df_patient %>%
  filter(stg_filled %in% c("I", "II", "III")) %>%
  count(stg_filled)

df_patient %>%
  filter(stg_filled %in% c("I", "II", "III")) %>%
  count(stg_filled, pt, pn) %>%
  arrange(stg_filled, pt, pn)

# Remove Patients with inconsistent staging
df_patient <- df_patient %>%
  mutate(
    stg_filled = if_else(
      stg_filled == "III" & pn == "2a",
      "IIIA",
      stg_filled
    )
  )

n_removed <- df_patient %>%
  filter(stg_filled %in% c("II","III"), pt == "0", pn == "0") %>%
  nrow()

df_patient <- df_patient %>%
  filter(!(stg_filled %in% c("II","III") & pt == "0" & pn == "0"))

table(df_patient$stg_filled)


# Checking where cm is missing but stage is known
table(is.na(df_patient$stg_filled), is.na(df_patient$cm),
      dnn = c("stg_missing", "cm_missing"))

# stg_filled != 4, then cm = 0
df_patient <- df_patient %>%
  mutate(
    cm = case_when(
      !is.na(stg_filled) & stg_filled != "IV" & is.na(cm) ~ "0",
      TRUE ~ cm
    )
  )


## Dropping Redundant Variables ##
drop_vars <- c("stg_derived", "n_grp", "pt_l","t_grp","pn_l","icd10_2","mp_ind","stg", 
               "beh", "bd", "dcn", "sex", "followup_age","followup_years", "cancer_grp2",
               "na_count", "na_pct", "period", "ICD_group", "ICD10_group", "Cancer_group",
               "stg_from_cm", "cm_chr", "er", "pr", "er_status", "er_original", "pr_status", 
               "pr_original", "stg_refined")
keep <- setdiff(names(df_patient), drop_vars)
df_patient <- df_patient[ , keep, drop = FALSE]

# _______________________ RECODING 'tt1' VARIABLE ____________________ #


# Mapping Table for Re-Coding tt1
tt1_map <- tribble(
  ~code,          ~group_no, ~group_label,
  # Group 1 (red): Unspecified surgical procedures (incl. metastasis removal, registry-only)
  "Z00.R1",       1, "Unspecified surgical procedure (registry-only)",
  "Z00.R2",       1, "Unspecified surgical procedure (registry-only)",
  "Z00.R7",       1, "Removal of metastases (unspecified)",
  "Z00.RD",       1, "Local excision (unspecified, registry-only)",
  "Z00.RN",       1, "Removal of metastases (unspecified)",
  "Z00.RQ",       1, "Unspecified surgical procedure (registry-only)",
  
  # Group 2 (purple): Regional (axillary) lymph node surgery
  "Z40.23.11",    2, "Axillary lymph node surgery (incl. sentinel)",
  "Z40.3X.00",    2, "Regional lymph node excision (unspecified)",
  "Z40.3X.09",    2, "Regional lymph node excision (other)",
  "Z40.3X.12",    2, "Axillary lymphadenectomy (standalone)",
  "Z40.3X.22",    2, "Axillary lymphadenectomy (with other surgery)",
  "Z40.51.11",    2, "Radical axillary lymph node excision (with other surgery)",
  "Z40.23.00",    2, "Axillary lymph node surgery (unspecified)",
  
  # Group 3 (pink): Local excision (breast-conserving small)
  "Z85.20",       3, "Local excision/destruction of breast tissue (unspecified)",
  "Z85.21",       3, "Local excision of breast lesion",
  "Z85.28",       3, "Local excision of breast lesion/tissue",
  "Z85.29",       3, "Local excision/destruction of breast tissue (other)",
  
  # Group 4 (yellow): Partial mastectomy
  "Z85.26",       4, "Partial mastectomy",
  "Z85.A1",       4, "Partial mastectomy",
  
  # Group 5 (orange): Plastic / reconstructive
  "Z85.31",       5, "Mammoplasty / reduction",
  "Z85.89.99",    5, "Other mammoplasty",
  "Z85.9",        5, "Other breast operation",
  "Z85.B",        5, "Mammoplasty / reduction",
  
  # Group 6 (blue): Skin-/nipple-sparing mastectomy variants
  "Z85.34.00",    6, "Subcutaneous/skin-sparing/nipple-sparing mastectomy",
  "Z85.34.11",    6, "Skin-sparing mastectomy (no further measures)",
  "Z85.34.12",    6, "Skin-sparing mastectomy (with mastopexy)",
  "Z85.34.22",    6, "Nipple-sparing mastectomy (with mastopexy)",
  "Z85.34.99",    6, "Subcutaneous mastectomy (other)",
  "Z85.A2.11",    6, "Skin-sparing mastectomy (no further measures)",
  "Z85.A2.12",    6, "Skin-sparing mastectomy (with mastopexy)",
  "Z85.A3.11",    6, "Nipple-sparing mastectomy (no further measures)",
  "Z85.A3.12",    6, "Nipple-sparing mastectomy (with mastopexy)",
  "Z85.A2",       6, "Subcutaneous/skin-sparing/nipple-sparing mastectomy (unspecified subtype)",
  
  
  # Group 7 (green): Simple/total mastectomy (unspecified)
  "Z85.40",       7, "Mastectomy (unspecified/simple)",
  "Z85.A0",       7, "Mastectomy (unspecified/simple)",
  "Z85.A9",       7, "Mastectomy (other)",
  
  # Group 8 (wine red): Simple mastectomy (explicit)
  "Z85.41",       8, "Simple mastectomy",
  "Z85.A4",       8, "Simple mastectomy",
  
  # Group 9 (neon turquoise): Radical / modified radical
  "Z85.43",       9, "Modified radical mastectomy",
  "Z85.45.00",    9, "Radical mastectomy (unspecified)",
  "Z85.A5",       9, "Modified radical mastectomy",
  "Z85.A6.11",    9, "Radical mastectomy (no chest wall resection)",
  "Z85.A7",       9, "Extended radical mastectomy",
  "Z85.A6",     9, "Radical mastectomy (unspecified subtype)",
  
  
  # Group 10: Radiotherapy (general)
  "Z92.2",        10, "Radiotherapy (therapeutic radiology / nuclear medicine)",
  
  # Group 11: Intraoperative radiotherapy
  "Z92.22.1",     11, "Intraoperative radiotherapy",
  "Z92.4",        11, "Intraoperative radiation procedure",
  
  # Group 12 (neon green): Palliative / symptomatic / registry procedures
  "Z93.8A.2",     12, "Palliative complex treatment",
  "Z93.8B",       12, "Specialized palliative care",
  "Z00.RR",       12, "Shunt (registry-only; palliative/symptomatic)",
  
  # Group 13 (brown): Chemotherapy (unspecified)
  "Z99.25",       13, "Chemotherapy (cytostatics) unspecified",
  "Z99.25.00",    13, "Chemotherapy (cytostatics) unspecified",
  
  # Group 14: Non-complex chemotherapy
  "Z99.25.51",    14, "Chemotherapy (non-complex)",
  
  # Group 15: Moderate/intensive chemotherapy
  "Z99.25.52",    15, "Chemotherapy (moderate/intensive)",
  
  # Group 16: Radiotherapy of metastases
  "Z99.25.A1",    16, "Radiotherapy of metastases",
  
  # Group 17: Immunotherapy (general BRM)
  "Z99.28",       17, "Immunotherapy / BRM (general)",
  
  # Group 18 (dark green): Instillation / immunomodulators / immunosuppression
  "Z99.28.00",    18, "Immunotherapy instillation / immunomodulators (incl. immunosuppression)",
  "Z99.28.08",    18, "Immunotherapy instillation / immunomodulators (incl. immunosuppression)",
  "Z99.28.13",    18, "Immunotherapy with immunomodulators",
  "Z99.28.15",    18, "Immunotherapy / immunosuppression (other route)",
  
  # Group 19: Immunotherapy (non-modified antibodies)
  "Z99.28.11",    19, "Immunotherapy with non-modified antibodies",
  
  # Group 20: Immunotherapy (modified antibodies)
  "Z99.28.12",    20, "Immunotherapy with modified/engineered antibodies",
  
  # Group 21 (rosa): Hormone therapy – AI / unspecified
  "Z99.2R",       21, "Hormone therapy (unspecified)",
  "Z99.2R.04",    21, "Hormone therapy (aromatase inhibitor)",
  "Z99.2R.01", 21, "Hormone therapy (unspecified subtype)",
  "Z99.2R.0",  21, "Hormone therapy (unspecified; malformed code)",
  
  # Group 22 (purple): Hormone therapy – anti-estrogen (Tamoxifen-type)
  "Z99.2R.02",    22, "Hormone therapy (anti-estrogen, unspecified)",
  "Z99.2R.03",    22, "Hormone therapy (Tamoxifen-type)",
  "Z99.2R.06",    22, "Hormone therapy (new generation; anti-estrogen-like)",
  
  # Group 23 (light brown): Hormone therapy – LHRH / gonadal suppression
  "Z99.2R.05",    23, "Hormone therapy (LHRH inhibitor / ovarian suppression)",
  "Z99.2R.07",    23, "Hormone therapy (anti-testosterone / Zoladex)",
  
  # Group 24 (other / non-oncologic / follow-up / registry placeholders)
  "Z99.BC",       24, "Complementary medicine complex treatment",
  "Z99.99",       24, "Other diverse measures",
  "Z89.0A.09",    24, "Special follow-up / surveillance",
  "Z65.39",       24, "Oophorectomy (other) — registry stray",
  "Z32.29",       24, "Local excision/destruction of lung lesion — unrelated",
  "Z20.42.00",    24, "Frontal sinus surgery — unrelated (ENT)",
  "Z00.9",        24, "Other measures/interventions (unspecified)",
  "Z54.A1",    24, "Aftercare / follow-up measure (registry stray)",
  "Z65.40",    24, "Other procedure (registry stray)",
  "Z77.60",    24, "Other procedure (registry stray)",
  "Z00.10",    24, "Other measures/interventions (unspecified)",
  "998",       24, "Other diverse measures (placeholder / stray)",
  
  # Group 25: No treatment
  "No_treatment", 25, "No treatment"
)

# Join to df_patient and create grouped variables
df_patient <- df_patient %>%
  mutate(tt1_code_chr = as.character(tt1)) %>%
  left_join(tt1_map, by = c("tt1_code_chr" = "code")) %>%
  mutate(
    tt1_group_no = case_when(
      is.na(tt1_code_chr) ~ NA_integer_,           # keep NA as NA
      !is.na(group_no)     ~ group_no,
      TRUE                 ~ 0L                    # unmapped codes
    ),
    tt1_group_label = case_when(
      is.na(tt1_code_chr) ~ NA_character_,         # keep NA as NA
      !is.na(group_label) ~ group_label,
      TRUE                 ~ "Unmapped"
    )
  ) %>%
  dplyr::select(-group_no, -group_label)

sum(is.na(df_patient$tt1_group_no)) # 165 NAs
sum(is.na(df_patient$tt1)) # 165, so matches!

# Frequency by group
table(df_patient$tt1_group_no) # Lowest Group Number: 11


# _______________________ RECODING 'tt2' VARIABLE ____________________ #


# Mapping for tt2 
tt2_map <- tribble(
  ~code,          ~group_no, ~group_label,
  # Group 1 (purple): Regional lymph node surgery
  "Z40.23.11", 1, "Axillary lymph node surgery (incl. sentinel)",
  "Z40.3X.00", 1, "Regional lymph node excision (unspecified)",
  "Z40.3X.09", 1, "Regional lymph node excision (other)",
  "Z40.3X.12", 1, "Axillary lymphadenectomy (standalone)",
  "Z40.3X.20", 1, "Regional lymph node excision (unspecified variant)",
  "Z40.3X.22", 1, "Axillary lymphadenectomy (with other surgery)",
  "Z40.51.10", 1, "Radical axillary lymph node excision",
  "Z40.59.20", 1, "Other lymph node excision (unspecified)",
  
  # Group 2 (pink): Local excision
  "Z85.21", 2, "Local excision of breast lesion",
  "Z85.28", 2, "Local excision of breast lesion/tissue",
  "Z85.29", 2, "Local excision/destruction of breast tissue (other)",
  
  # Group 3 (yellow): Partial mastectomy
  "Z85.26", 3, "Partial mastectomy",
  "Z85.A1", 3, "Partial mastectomy",
  
  # Group 4 (blue): Skin-/nipple-sparing mastectomy variants
  "Z85.34.00", 4, "Subcutaneous/skin-sparing/nipple-sparing mastectomy",
  "Z85.34.11", 4, "Skin-sparing mastectomy (no further measures)",
  "Z85.34.12", 4, "Skin-sparing mastectomy (with mastopexy)",
  "Z85.34.22", 4, "Nipple-sparing mastectomy (with mastopexy)",
  "Z85.34.99", 4, "Subcutaneous mastectomy (other)",
  "Z85.A2.11", 4, "Skin-sparing mastectomy (no further measures)",
  "Z85.A2.12", 4, "Skin-sparing mastectomy (with mastopexy)",
  "Z85.A3.11", 4, "Nipple-sparing mastectomy (no further measures)",
  "Z85.A3.12", 4, "Nipple-sparing mastectomy (with mastopexy)",
  
  # Group 5 (green): Simple/total mastectomy (unspecified)
  "Z85.40", 5, "Mastectomy (unspecified/simple)",
  "Z85.A0", 5, "Mastectomy (unspecified/simple)",
  
  # Group 6 (wine red): Simple mastectomy (explicit)
  "Z85.41", 6, "Simple mastectomy",
  "Z85.A4", 6, "Simple mastectomy",
  
  # Group 7 (neon turquoise): Radical / modified radical
  "Z85.43", 7, "Modified radical mastectomy",
  "Z85.45.00", 7, "Radical mastectomy (unspecified)",
  "Z85.47", 7, "Radical mastectomy (variant)",
  "Z85.A5", 7, "Modified radical mastectomy",
  
  # Group 8: Radiotherapy (general)
  "Z92.2", 8, "Radiotherapy (therapeutic radiology / nuclear medicine)",
  
  # Group 9 (dark wine red): Intraoperative radiotherapy
  "Z92.22.1", 9, "Intraoperative radiotherapy",
  "Z92.4", 9, "Intraoperative radiation procedure",
  
  # Group 10 (brown): Chemotherapy (unspecified)
  "Z99.25", 10, "Chemotherapy (cytostatics) unspecified",
  "Z99.25.00", 10, "Chemotherapy (cytostatics) unspecified",
  
  # Group 11: Non-complex chemotherapy
  "Z99.25.51", 11, "Chemotherapy (non-complex)",
  
  # Group 12: Moderate/intensive chemotherapy
  "Z99.25.52", 12, "Chemotherapy (moderate/intensive)",
  
  # Group 13: Radiotherapy of metastases
  "Z99.25.A1", 13, "Radiotherapy of metastases",
  
  # Group 14: Immunotherapy (general BRM)
  "Z99.28", 14, "Immunotherapy / BRM (general)",
  
  # Group 15 (dark green): Instillation / immunomodulators / immunosuppression
  "Z99.28.08", 15, "Immunotherapy instillation / immunomodulators",
  "Z99.28.10", 15, "Immunotherapy instillation / other",
  "Z99.28.13", 15, "Immunotherapy with immunomodulators",
  "Z99.28.15", 15, "Immunotherapy / immunosuppression (other route)",
  
  # Group 16: Immunotherapy (non-modified antibodies)
  "Z99.28.11", 16, "Immunotherapy with non-modified antibodies",
  
  # Group 17: Immunotherapy (modified antibodies)
  "Z99.28.12", 17, "Immunotherapy with modified/engineered antibodies",
  
  # Group 18 (rosa): Hormone therapy – AI / unspecified
  "Z99.2R.01", 18, "Hormone therapy (unspecified)",
  "Z99.2R.04", 18, "Hormone therapy (aromatase inhibitor)",
  
  # Group 19 (purple): Hormone therapy – anti-estrogen (Tamoxifen-type)
  "Z99.2R.02", 19, "Hormone therapy (anti-estrogen, unspecified)",
  "Z99.2R.03", 19, "Hormone therapy (Tamoxifen-type)",
  "Z99.2R.06", 19, "Hormone therapy (new generation; anti-estrogen-like)",
  
  # Group 20 (light brown): Hormone therapy – LHRH / gonadal suppression
  "Z99.2R.05", 20, "Hormone therapy (LHRH inhibitor / ovarian suppression)",
  "Z99.2R.07", 20, "Hormone therapy (anti-testosterone / Zoladex)",
  
  # Group 21 (other): Non-oncologic / registry placeholders / No treatment
  "Z99.99", 21, "Other diverse measures",
  "Z99.BC", 21, "Complementary medicine complex treatment",
  "Z93.8B", 21, "Specialized palliative care",
  "Z89.0A.09", 21, "Special follow-up / surveillance",
  "Z77.60", 21, "Registry placeholder",
  "Z65.30", 21, "Other surgery (registry stray)",
  "Z65.39", 21, "Oophorectomy (other; registry stray)",
  "No_treatment", 21, "No treatment",
  "Z20.42.00", 21, "Frontal sinus surgery — unrelated (ENT)",
  "Z32.29", 21, "Local excision/destruction of lung lesion — unrelated",
  
  "Z85.89.99", 22, "Plastic / other breast operation",
  "Z85.9",     22, "Plastic / other breast operation",
  "Z85.99",    22, "Plastic / other breast operation",
  
  # Group 23 (red): Unspecified surgical (registry-only)
  "Z00.R1",    23, "Unspecified surgical procedure (registry-only)",
  "Z00.R2",    23, "Unspecified surgical procedure (registry-only)",
  "Z00.R7",    23, "Removal of metastases (unspecified)",
  "Z00.RD",    23, "Local excision (unspecified, registry-only)",
  "Z00.RN",    23, "Removal of metastases (unspecified)",
  "Z00.RE",    23, "Erweiterte Exzision (registry-only)",
  "Z01.59.11", 23, "Sonstige Exzision von nicht hirneigenem intrazerebralen Tumorgewebe am Gehirn",
  
  "Unknonw",   24, "Unknown"
)

# Join to df_Patient
df_patient <- df_patient %>%
  mutate(tt2_code_chr = as.character(tt2)) %>%
  left_join(tt2_map, by = c("tt2_code_chr" = "code")) %>%
  mutate(
    tt2_group_no = case_when(
      is.na(tt2_code_chr) ~ NA_integer_,           # keep NA
      !is.na(group_no)     ~ group_no,
      TRUE                 ~ 0L                    # unmapped
    ),
    tt2_group_label = case_when(
      is.na(tt2_code_chr) ~ NA_character_,
      !is.na(group_label) ~ group_label,
      TRUE                 ~ "Unmapped"
    )
  ) %>%
  dplyr::select(-group_no, -group_label)

sum(is.na(df_patient$tt2_group_no)) # 1322 NAs
sum(is.na(df_patient$tt2)) # 1322, so matches!

# Frequency by group
table(df_patient$tt2_group_no) # Lowest Group Number: 19

# _______________________ CHECKING lat VARIABLE ____________________ #

table(df_patient$lat)
df_patient <- df_patient %>%
  mutate(
    lat = case_when(
      lat %in% c(1, 2) ~ as.character(lat),       # left or right
      lat == 4         ~ "bilateral",
      TRUE             ~ NA_character_            # remove 0 or 3
    )
  )

table(df_patient$mph)

# _______________________ RECODING mph VARIABLE ____________________ #

# Coding 
mph_map <- tribble(
  ~mph,     ~mph_group,               ~mph_group_label,
  # Baseline
  8500, "NST", "Invasive ductal / NST",
  
  # Ductal / NST
  8503, "ductal", "Ductal variant",
  8504, "ductal", "Ductal variant",
  8507, "ductal", "Ductal variant",
  8570, "ductal", "Tubular carcinoma",
  8572, "ductal", "Medullary carcinoma",
  8573, "ductal", "Mucinous carcinoma",
  8574, "ductal", "Papillary carcinoma",
  8575, "ductal", "Cribriform / metaplastic carcinoma",
  8510, "ductal", "Medullary carcinoma (NOS)",
  8513, "ductal", "Atypical medullary carcinoma",
  
  # Lobular
  8520, "lobular", "Lobular carcinoma",
  8521, "lobular", "Pleomorphic lobular carcinoma",
  
  # Mixed
  8522, "mixed", "Mixed ductal and lobular carcinoma",
  8523, "mixed",  "Mixed ductal invasive carcinoma",
  8524, "mixed",  "Mixed lobular invasive carcinoma",
  
  # Special types
  8480, "special", "Mucinous (colloid) carcinoma",
  8481, "special", "Mucinous variant",
  8490, "special", "Signet ring cell carcinoma",
  8530, "special", "Inflammatory carcinoma",
  8541, "special", "Paget disease of nipple",
  8543, "special", "Paget variant",
  8560, "special", "Adenosquamous / metaplastic carcinoma",
  8525, "special", "Low-grade polymorphous adenocarcinoma",
  
  # Sarcomas / stromal
  8801, "sarcoma", "Sarcoma NOS",
  8811, "sarcoma", "Fibrosarcoma",
  8982, "sarcoma", "Carcinosarcoma",
  9020, "sarcoma", "Phyllodes tumor",
  9120, "sarcoma", "Angiosarcoma",
  
  # Other / NOS / rare
  8000, "other", "Carcinoma NOS",
  8004, "other", "Spindle cell carcinoma",
  8010, "other", "Carcinoma NOS",
  8013, "other", "Large cell carcinoma",
  8032, "other", "Pleomorphic carcinoma",
  8041, "other", "Small cell carcinoma",
  8050, "other", "Papillary carcinoma",
  8140, "other", "Adenocarcinoma NOS",
  8200, "other", "Cribriform adenocarcinoma",
  8201, "other", "Tubular adenocarcinoma",
  8211, "other", "Tubulolobular carcinoma",
  8230, "other", "Solid carcinoma",
  8240, "other", "Neuroendocrine carcinoma",
  8246, "other", "Neuroendocrine variant",
  8249, "other", "Neuroendocrine variant",
  8260, "other", "Papillary adenocarcinoma",
  8310, "other", "Clear cell adenocarcinoma",
  8315, "other", "Clear cell variant",
  8401, "other", "Apocrine carcinoma"
)

# Join to df_patient
mph_map_chr <- mph_map %>%
  mutate(mph_code = as.character(mph)) %>%
  dplyr::select(mph_code, mph_group, mph_group_label)

df_patient <- df_patient %>%
  mutate(
    mph_code = as.character(mph)  # convert factor -> character safely
  ) %>%
  left_join(mph_map_chr, by = "mph_code") %>%
  mutate(
    mph_group = dplyr::case_when(
      is.na(mph) ~ NA_character_,            # keep true missing as NA
      is.na(mph_group) ~ "unmapped",         # code present but not in map
      TRUE ~ mph_group
    )
  )

# Check distribution
table(df_patient$mph_group)

unmapped_codes <- df_patient %>%
  filter(!is.na(mph), mph_group == "unmapped") %>%
  distinct(mph_code) %>%
  arrange(mph_code)

print(unmapped_codes)


# _______________________ RENAMING VARIABLES ____________________ #

df_patient <- df_patient %>%
  rename(
    tt1_org = tt1,
    tt2_org  = tt2,
    mph_org  = mph,
    tt1      = tt1_group_no,
    tt2      = tt2_group_no,
    mph      = mph_group
  )

# _______________________ RECODING pn AND pt VARIABLE ____________________ #

df_patient %>%
  filter(pt == "4") %>%
  dplyr::select(patid, pt, stg_filled, pathsize, pn, grd)

df_patient %>%
  filter(pt == "1") %>%
  dplyr::select(patid, pt, stg_filled, pathsize, pn, grd)


df_patient <- df_patient %>%
  mutate(
    # pt and pn as characters
    pt = as.character(pt),
    pn = as.character(pn),
    
    # Fix patient 1079022
    pt = if_else(patid == 1079022, "1c", pt),
    
    # Merge N0 variants
    pn = case_when(
      pn %in% c("0", "0(i+)(sn)", "0i-", "0i+") ~ "0",
      TRUE ~ pn
    ),
    
    # Merge N0 variants
    pt = case_when(
      pn %in% c("mi", "mic") ~ "mi",
      TRUE ~ pt
    ),
    
    # re-factor for tidy output
    pt = factor(pt, levels = c("0",
                               "1","1mi","1a","1b","1c","2","3",
                               "4","4a","4b","4c","4d")),
    pn = factor(pn, levels = c("0","1","1a","1b",
                               "1c","1mi","2","2a","2b","3","3a","3b","3c"))
  )

# Checks
df_patient %>% filter(patid == 1079022) %>% dplyr::select(patid, pt)
table(df_patient$pt, useNA = "ifany")
table(df_patient$pn, useNA = "ifany")


# _______________________ NEOADJUVANT THERAPY VS PATHSIZE MISSING ____________________ #

sum(is.na(df_patient$y_ptnm))/nrow(df_patient) # 61% NA

df_patient %>%
  group_by(y_ptnm) %>%
  summarise(
    n_patients = n(),
    n_missing_pathsize = sum(is.na(pathsize)),
    prop_missing_pathsize = mean(is.na(pathsize))
  )

df_patient %>%
  group_by(y_ptnm) %>%
  summarise(
    n_patients = n(),
    n_missing_pathsize = sum(is.na(pathsize)),
    prop_missing_pathsize = mean(is.na(pathsize)),
    n_missing_pt = sum(is.na(pt)),
    prop_missing_pt = mean(is.na(pt))
  )

#
# High Missingness of pathsize when neoadj = 1!!! Not High Missingness in pt
# following neoadjuvant treatment, residual tumor tissue may be reduced/absent, 
# so size measurement unreliable
#
# pt showed lower missingness (1.6%) among neoadjuvant cases, so a post-therapy T category
# is assigned even when precise size is unavailable.
#
