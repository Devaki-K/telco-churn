# Model Selection Note – TP02

## 1. Objective

Compare Logistic Regression, Decision Tree, Random Forest and a majority-class baseline for predicting customer churn.

All models were evaluated using the same stratified 60/20/20 train-validation-test split (random seed: 42) and the same six input features:

- tenure
- MonthlyCharges
- TotalCharges
- Contract
- InternetService
- PaymentMethod

The test set was reserved and was not used for model selection.

## 2. Primary selection metric

Average Precision was selected in advance as the primary metric because the target variable is imbalanced: approximately 26.5% of customers in the training set belong to the churn class.

## 3. Validation results

| Model | Average Precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.6579 | 0.6644 | 0.5187 | 0.5826 | 0.8027 |
| Logistic Regression | 0.6475 | 0.6644 | 0.5294 | 0.5893 | 0.8041 |
| Decision Tree | 0.6033 | 0.6303 | 0.6016 | 0.6156 | 0.8006 |
| Majority Baseline | 0.2654 | 0.0000 | 0.0000 | 0.0000 | 0.7346 |

Precision, recall and F1 were calculated at the default classification threshold of 0.5.

## 4. Model selection

Random Forest was selected as the current primary candidate because it achieved the highest validation Average Precision of 0.6579.

However, its advantage over Logistic Regression was small (0.0104). Logistic Regression also trained faster in this experiment and achieved slightly higher recall, F1 and accuracy than Random Forest.

Decision Tree achieved the highest recall and F1 at the default threshold, making it a possible alternative if identifying more churners is the main operational priority.

## 5. Conclusion

Random Forest is selected based on the pre-established primary metric, Average Precision. This is a validation-based selection, not a claim that it is universally the best model.

The selected model will undergo final evaluation on the reserved test set. Further threshold tuning or hyperparameter selection, if performed, must use training/validation data rather than the test set.