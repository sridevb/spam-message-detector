# SMS Spam Message Detector

A machine learning project that classifies SMS messages as HAM (normal) or SPAM using Natural Language Processing (NLP).

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Logistic Regression
- Google Colab

## Dataset

The dataset contains 5,520 practice SMS messages created by VirtualWorks for internship purposes.

- HAM: 4,730 messages
- SPAM: 790 messages

After removing duplicate and conflicting messages, 2,605 unique, non-conflicting messages were used.

## Data Preprocessing
- Converted text to lowercase.
- Normalized whitespace.
- Removed punctuation and unnecessary characters.
- Identified and removed conflicting labels.
- Removed duplicate messages.

## Feature Extraction

Used TF-IDF Vectorization with:
- Unigrams and bigrams.
- Minimum document frequency of 2.
- Vectorizer fitted only on training data.

## Model Training

Two classification algorithms were implemented:

1. Multinomial Naive Bayes
2. Logistic Regression

The cleaned dataset was split into 80% training data and 20% testing data using stratified sampling.

## Model Evaluation

Both models achieved the same test results.

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 99.81% | 99.81% |
| Spam Precision | 99.30% | 99.30% |
| Spam Recall | 100% | 100% |
| Spam F1-score | 99.65% | 99.65% |

Each model correctly classified 520 out of 521 test messages.

## Confusion Matrix

The confusion matrix for both models:

| Actual / Predicted | HAM | SPAM |
|---|---:|---:|
| HAM | 379 | 1 |
| SPAM | 0 | 141 |

## Error Analysis

Both models incorrectly classified one normal personal conversation as spam. Words such as "dear" and "free" may have contributed to this prediction.

Four additional challenging normal messages were examined and correctly classified.

## Custom Predictions

Three custom messages were tested:

- OTP notification: HAM
- Prize and reward message: SPAM
- Personal library meeting message: HAM

A prediction function was implemented to classify new messages and display the model-estimated spam probability.

## Conclusion

Both Multinomial Naive Bayes and Logistic Regression achieved identical performance, with 99.81% accuracy and 99.65% spam F1-score. Both models successfully detected all 141 spam messages in the test set, with one normal message incorrectly classified as spam. Naive Bayes was used for the custom prediction function because it provided the same evaluation performance with a straightforward implementation.

## Limitations

- The models may misclassify normal messages containing words commonly associated with spam.
- The dataset consists of practice messages and may not represent all real-world SMS patterns.
- Estimated spam probabilities are not guarantees of message safety.

## How to Run

1. Download or clone this repository.
2. Open the notebook in Google Colab.
3. Upload `sms_messages.csv` to the notebook session.
4. Run all cells from beginning to end.

## Dataset Credit

Dataset: VirtualWorks SMS Messages Practice Dataset.

The dataset was created by VirtualWorks for internship practice and is used here for educational and portfolio purposes.
