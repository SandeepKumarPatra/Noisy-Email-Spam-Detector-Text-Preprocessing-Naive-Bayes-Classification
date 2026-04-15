# Noisy-Email-Spam-Detector-Text-Preprocessing-Naive-Bayes-Classification


A Python-based machine learning pipeline designed to classify emails as **Spam** or **Ham** (Legitimate). This project specifically handles "noisy" data by implementing a custom text-cleaning pipeline before training a Naive Bayes classifier.

## 📊 Workflow
1. **EDA:** Visualizing class distributions and text length patterns.
2. **Feature Engineering:** Creating metadata features (word and sentence counts).
3. **Preprocessing:** * HTML & URL removal.
    * Punctuation and emoji stripping.
    * Case folding (lowercasing).
4. **Vectorization:** Converting text to numerical format via `CountVectorizer`.
5. **Modeling:** Training a `MultinomialNB` (Naive Bayes) classifier.
6. **Evaluation:** Analyzing performance via Confusion Matrix and F1-Scores.
