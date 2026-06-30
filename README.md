# Spam Classification Analysis with R

## Overview
This script performs a complete machine learning workflow for the Spambase dataset using three classifiers:
- Decision Tree
- PART rule-based classifier
- JRip (Ripper) rule-based classifier

The script covers preprocessing, feature selection, model training, accuracy comparison, and robustness testing under noisy labels.

## What the script does
1. Loads the Spambase dataset from the folder structure expected by the script.
2. Converts the target column into a factor with labels `spam` and `nonspam`.
3. Checks for missing values and standardizes the predictor variables.
4. Applies Chi-squared feature selection and keeps the top 20 features.
5. Splits the data into training and testing sets.
6. Trains the three classifiers using repeated cross-validation.
7. Compares model accuracy using ANOVA and Tukey HSD tests.
8. Tests robustness by injecting 10% label noise and retraining the classifiers.
9. Produces a summary table comparing clean vs. noisy performance.

## Required R packages
Install the following packages before running the script:

```r
install.packages(c(
  "tidyverse",
  "mlbench",
  "rpart",
  "rpart.plot",
  "caret",
  "RWeka",
  "RWekajars",
  "FSelector"
))
```

## Data requirement
The script expects the dataset file at:

```text
spambase/spambase.data
```

Make sure the folder containing the script also contains a subfolder named `spambase` with the dataset file.

## How to run
Open R or RStudio and run:

```r
setwd("path/to/your/project/folder")
source("sub2.R")
```

## Expected output
The script will print:
- preprocessing information
- selected features
- model summaries for each classifier
- ANOVA results
- Tukey test results (when significant)
- performance comparison for clean and noisy datasets

## Notes
- The script uses fixed random seeds for reproducibility.
- Some parts of the script may take some time because of repeated cross-validation and rule-based classifiers.
- The `RWeka` package may require Java to be installed on your system.
