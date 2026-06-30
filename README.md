# Spambase Email Classification

This project builds and compares several classification models to detect spam emails using the Spambase dataset.

## What the script does

The R script performs the following tasks:

1. Loads the Spambase dataset from a local CSV file.
2. Preprocesses the data by:
   - renaming columns,
   - converting the class label to a factor,
   - checking for missing values,
   - normalizing predictor variables.
3. Applies feature selection using chi-squared filtering.
4. Splits the data into training and testing sets.
5. Trains and evaluates three classifiers:
   - Decision Tree
   - PART rule-based classifier
   - JRip (Ripper)
6. Compares model accuracy using ANOVA and Tukey HSD tests.

## Required packages

Install the following R packages if they are not already available:

```r
install.packages(c("tidyverse", "mlbench", "rpart", "rpart.plot", "caret", "RWeka", "RWekajars", "FSelector"))
```

## Dataset requirement

The script now resolves the dataset path relative to the project/script location, so it will look for the file in common project-relative locations such as:

- spambase/spambase.data
- ../../spambase/spambase.data

If your dataset is stored elsewhere, place it in a folder named spambase near the project or update the path logic in the script.

## How to run

1. Open the R script in RStudio or another R environment.
2. Make sure the dataset path is correct.
3. Run the script line by line or as a whole.

## Output

The script prints:

- missing value summary,
- selected features,
- training and testing set sizes,
- model summaries for each classifier,
- ANOVA results,
- Tukey test results.

## Notes

- The script uses 70% of the data for training and 30% for testing.
- A fixed random seed is used to make the results reproducible.
- The feature selection step keeps the top 20 attributes.
