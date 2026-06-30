library(tidyverse)    # package that supports the "tibble" data structure which is a dataframe
library(mlbench)      # equivalent of Python's sklearn package and supports various machine learning algorithms
library(rpart)        # The PART classifier, not included in mlbench
library(rpart.plot)   # visualize the decision tree that is built
library(caret)  
library(RWeka)        # RWeka provides access to the PART classifier
library(RWekajars)
# install.packages(RWeka)
#install.packages(RWekajars)
library(FSelector)


# Task 1: Data Preprocessing
print("TASK 1: Preprocessing Spambase")
spambase = read.csv("spambase/spambase.data", header = FALSE)
colnames(spambase) = c(paste0("attr", 1:57), "class")

# Converting class into factor (1=spam, 0=nonspam)
spambase$class = factor(ifelse(spambase$class == 1, "spam", "nonspam"))

# Check for missing values
print("Missing values per column:")
print(colSums(is.na(spambase)))

# Normalize predictors
predictors = spambase %>% select(-class)
predictors = scale(predictors)
spambase = data.frame(predictors, class = spambase$class)

# Feature Selection using Chi-squared
weights = chi.squared(class ~ ., spambase)
subset = cutoff.k(weights, 20)   # Kept top 20 features
formula = as.simple.formula(subset, "class")
print("Selected formula for classification:")
print(formula)

# Split dataset: 70% training, 30% testing
set.seed(123)
trainIndices = createDataPartition(y = spambase$class, p = 0.7, list = FALSE)
training = spambase[trainIndices, ]
testing  = spambase[-trainIndices, ]

print("Training set size:")
print(dim(training))
print("Testing set size:")
print(dim(testing))

# Task 2: Train Classifiers

print("TASK2: CLASSIFIER TRAINING")

trctrl = trainControl(method = "repeatedcv", number = 10, repeats = 3)

# Decision Tree 
set.seed(3333)
dtree_fit = train(form = formula, data = training, method = "rpart",
                  parms = list(split = "information"),
                  control = rpart.control(minsplit = 2),
                  trControl = trctrl,
                  tuneLength = 5)
print("Decision Tree Model:")
print(dtree_fit)
prp(dtree_fit$finalModel, box.palette = "Blues", tweak = 1.2)

# PART Classifier model 
set.seed(3333)
rulesFit = train(form = formula, data = training, method = "PART",
                 trControl = trctrl,
                 tuneLength = 5)

print("PART Classifier Model:")
print(rulesFit)
print("PART Rules:")
print(rulesFit$finalModel)

# JRIP Model 
set.seed(3333)
RipperFit = train(form = formula, data = training, method = "JRip",
                  trControl = trctrl,
                  tuneLength = 1)

print("JRip (Ripper) Model:")
print(RipperFit)
print("JRip Rules:")
print(RipperFit$finalModel)


# Task 3: Accuracy Comparison

print("TASK 3: ACCURACY COMPARISION WITH ANOVA")

# Collect accuracy from samples
accu_dtree = dtree_fit$resample$Accuracy
accu_part  = rulesFit$resample$Accuracy
accu_jrip  = RipperFit$resample$Accuracy

acc_data = data.frame(
  accuracy = c(accu_dtree, accu_part, accu_jrip),
  classifier = factor(c(rep("DecisionTree", length(accu_dtree)),
                        rep("PART", length(accu_part)),
                        rep("JRip", length(accu_jrip))))
)

# ANOVA test
anova_model = aov(accuracy ~ classifier, data = acc_data)
print("ANOVA Table:")
print(summary(anova_model))

p_value = round(summary(anova_model)[[1]]$`Pr(>F)`[1], 5)
print("P value for ANOVA: ")
print(p_value)

# If significant, run Tukey test
if (p_value<0.05){
  tukey_res = TukeyHSD(anova_model)
}
print("Tukey Test Results:")
print(tukey_res)


#MILESTONE 2

print("TASK4: Robustness with Noise Injection")

set.seed(2025)

#NOISE INJECTION
spambase_noisy = spambase
n_total = nrow(spambase_noisy)
n_noise = round(0.10 * n_total)

noise_idx = sample(1:n_total, n_noise, replace = FALSE)

# Flip labels: spam -> nonspam, nonspam -> spam
spambase_noisy$class[noise_idx] = factor(
  ifelse(spambase_noisy$class[noise_idx] == "spam", "nonspam", "spam"),
  levels = levels(spambase_noisy$class)
)

cat("Injected noise into", n_noise, "rows\n")
cat("Class distribution after noise injection:\n")
print(table(spambase_noisy$class))

# Train/test split again
set.seed(123)
trainIndices_noisy = createDataPartition(y = spambase_noisy$class, p = 0.7, list = FALSE)
training_noisy = spambase_noisy[trainIndices_noisy, ]
testing_noisy  = spambase_noisy[-trainIndices_noisy, ]

# Train on noisy dataset
set.seed(3333)
dtree_noisy = train(formula, data = training_noisy, method = "rpart",
                    parms = list(split = "information"),
                    control = rpart.control(minsplit = 2),
                    trControl = trctrl,
                    tuneLength = 5)

set.seed(3333)
part_noisy = train(formula, data = training_noisy, method = "PART",
                   trControl = trctrl,
                   tuneLength = 5)

set.seed(3333)
jrip_noisy = train(formula, data = training_noisy, method = "JRip",
                   trControl = trctrl,
                   tuneLength = 1)

print("NOISY Decision Tree:")
print(dtree_noisy)
print("NOISY PART:")
print(part_noisy)
print("NOISY JRip:")
print(jrip_noisy)

# Compare accuracies with ANOVA
noisyAccu_dtree = dtree_noisy$resample$Accuracy
noisyAccu_part  = part_noisy$resample$Accuracy
noisyAccu_jrip  = jrip_noisy$resample$Accuracy

acc_data_noisy = data.frame(
  accuracy = c(noisyAccu_dtree, noisyAccu_part, noisyAccu_jrip),
  classifier = factor(c(rep("DecisionTree", length(noisyAccu_dtree)),
                        rep("PART", length(noisyAccu_part)),
                        rep("JRip", length(noisyAccu_jrip))))
)

anova_noisy = aov(accuracy ~ classifier, data = acc_data_noisy)
print("ANOVA Table (Noisy Data):")
print(summary(anova_noisy))

noisyPval = round(summary(anova_noisy)[[1]]$`Pr(>F)`[1], 5)
cat("P value for ANOVA (noisy data):", noisyPval, "\n")

# Tukey test if p<0.05
if (noisyPval < 0.05) {
  tukey_noisy = TukeyHSD(anova_noisy)
  print("Tukey HSD noisy data Results:")
  print(tukey_noisy)
}

# TASK 5 Ranking Classifiers


print("TASK 5: Ranking classifiers on 4 criterias")

mean_acc_clean = c(mean(accu_dtree), mean(accu_part), mean(accu_jrip))
sd_acc_clean   = c(sd(accu_dtree), sd(accu_part), sd(accu_jrip))
noisyAccu_mean = c(mean(noisyAccu_dtree), mean(noisyAccu_part), mean(noisyAccu_jrip))
sd_acc_noisy   = c(sd(noisyAccu_dtree), sd(noisyAccu_part), sd(noisyAccu_jrip))

drop_in_acc = mean_acc_clean - noisyAccu_mean

summary_tbl = data.frame(
  Classifier = c("DecisionTree", "PART", "JRip"),
  MeanAcc_Clean = round(mean_acc_clean, 4),
  MeanAcc_Noisy = round(noisyAccu_mean, 4),
  DropAcc = round(drop_in_acc, 4),
  SD_Clean = round(sd_acc_clean, 4),
  SD_Noisy = round(sd_acc_noisy, 4)
)

print("Summary of classifier performance:")
print(summary_tbl)

# Ranking (1=best, 3=worst) done manually in report