# smart-complaint-routing

Predicts the product category of a bank complaint from its text,
so it can be sent to the right team.

## Data
CFPB complaint narratives archive (September 2023 to March 2024):
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/

A 5% sample gave 15,939 complaints. After removing 4,105 duplicates,
11,834 remained, in 11 categories.

## Method
1. Cleaned the text
2. Stratified 80/20 train-test split
3. TF-IDF (words and word pairs)
4. Logistic Regression with balanced class weights
5. Predictions below 50% confidence are flagged for human review

## Results
| Metric | Score |
|---|---|
| Accuracy | 0.79 |
| Macro F1 | 0.61 |

Always guessing the largest class would give about 0.64 accuracy.

## Limitations
- Weak on rare categories (Debt or credit management: F1 0.00)
- Money transfer is often confused with Checking or savings
- Historical US data, so performance may drift over time

## Next steps
BiLSTM and DistilBERT comparison, and a React front end
