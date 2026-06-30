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
