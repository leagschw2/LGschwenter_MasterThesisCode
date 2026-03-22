###############################
#
# Purpose: Data Exploration pt.5!
# Name: Lea Gschwenter
# Exploring Relapse Variable
#
###############################

  ## Relapse Time Distribution ##
relapse_times <- df_patient$time_years[df_patient$outcome == 1]
summary(relapse_times)

par(mar = c(5, 5, 4, 2), mfrow = c(1, 1))
hist(relapse_times,
     main="Distribution of Relapse Times",
     xlab="Years since diagnosis",
     col="lightcoral")

  ## Proportion relapsed within 2, 3, 5, 10 years ##
cutoffs <- c(2, 3, 5, 10)

prop_relapse <- sapply(cutoffs, function(c) {
  mean(relapse_times <= c, na.rm=TRUE)
})

prop_relapse # 2 Years: 0.2810811; 3 Years: 0.4000000; 5 Years: 0.6270270; 10 Years:0.9189189

  ## Incidence of Relapse per Year ##
N <- nrow(df_patient)

prop_relapse_all <- sapply(cutoffs, function(c) {
  mean(df_patient$time_years <= c & df_patient$outcome == 1, na.rm=TRUE)
})

prop_relapse_all # 2 Years: 0.006595637; 3 Years: 0.009386098; 5 Years: 0.014713343; 10 Years: 0.021562659

  ## Distribution of Follow-Up Times ##
hist(df_patient$time_years,
     main="Distribution of Follow-up Times",
     xlab="Follow-up time (years)",
     col="lightblue")

summary(df_patient$time_years)

  ## Cummulative Incidence of Relapse (Death not competing risk)
relapse_event <- as.integer(df_patient$outcome == 1)

km_fit <- survfit(Surv(time_days, relapse_event)~1, data=df_patient)
plot(km_fit, fun="event",
     xlab="Years since diagnosis",
     ylab="Cumulative incidence of relapse",
     main="Cumulative Relapse Incidence",
     col="darkred", lwd=2)

abline(v=c(2,3,5,10), lty=2, col="grey")


  ## Correlation between Variables ##
# Corr between numeric variables
numeric_vars <- c(
  "pathsize", "time_dx_to_tx", "time_days", "exit_age",
  "index_age","birth_year", "pr_pct", "er_pct"
)

cor_num <- cor(df_patient[, numeric_vars], use="pairwise.complete.obs")
corrplot(cor_num, 
         method="color",
         col=colorRampPalette(c("blue","white", "red"))(200),
         type="upper",
         tl.col="black", 
         tl.srt=40,
         title="Correlation among numeric variables")

# Corr between ordinal variables
ordinal_vars <- c("pt","pn","stg_filled","grd")
cor_ord <- cor(sapply(df_patient[, ordinal_vars], as.numeric),
               method="spearman", use="pairwise.complete.obs")

corrplot(cor_ord, 
         method="color",
         col=colorRampPalette(c("blue","white", "red"))(100),
         type="upper",
         tl.col="black", 
         tl.srt=45,
         title="Correlation among ordinal variables (Spearman)")

mixed_vars <- c(numeric_vars, ordinal_vars)
cor_mixed <- cor(sapply(df_patient[, mixed_vars], as.numeric),
                 method="spearman", use="pairwise.complete.obs")

corrplot(cor_mixed, method="color", type="upper",
         col=colorRampPalette(c("blue","white","red"))(200),
         tl.col="black", tl.srt=90,
         title="Spearman Correlation: Numeric + Ordinal Variables",
         mar=c(0,0,2,0))

