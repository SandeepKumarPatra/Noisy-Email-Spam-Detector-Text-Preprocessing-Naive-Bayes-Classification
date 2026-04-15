

# ---- IMPORT LIBRARIES --========================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---- LOAD DATASET ----

# ⚠️ Make sure this path is correct
df = pd.read_csv("noisy_email_spam_dataset - noisy_email_spam_dataset.csv")  



# ---- VIEW BASIC INFO ----

print("First 5 rows:\n", df.head())
print("\nDataset shape:", df.shape)


# ---- CLASS DISTRIBUTION ----

df["label"].value_counts().plot(kind="bar")
plt.title("Spam vs Ham Count")
plt.show()


# ---- FEATURE ENGINEERING ----

df["char_count"] = df["email_text"].str.len()
df["word_count"] = df["email_text"].apply(lambda x: len(x.split()))
df["sentence_count"] = df["email_text"].apply(lambda x: len(x.split(".")))


# ---- DATA ANALYSIS ----

print("\nOverall stats:\n", df.describe())

print("\nSpam stats:\n",
      df[df["label"] == "spam"][["char_count", "word_count", "sentence_count"]].describe())

print("\nHam stats:\n",
      df[df["label"] == "ham"][["char_count", "word_count", "sentence_count"]].describe())


# ---- VISUALIZATION ----

sns.histplot(df[df["label"] == "ham"]["char_count"], label="Ham")
sns.histplot(df[df["label"] == "spam"]["char_count"], color='red', label="Spam")
plt.legend()
plt.title("Character Count Distribution")
plt.show()

sns.pairplot(df, hue="label")
plt.show()


# ---- TEXT CLEANING ----

import re
import string
import emoji


def remove_html_tags(text):
    return re.sub("<.*?>", "", str(text))


def remove_urls(text):
    return re.sub("https?://\\S+", "", str(text))


exclude = string.punctuation
def remove_punctuation(text):
    for char in exclude:
        text = text.replace(char, "")
    return text


def handle_emojis(text):
    return emoji.replace_emoji(text, replace='')


def preprocess(text):
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = handle_emojis(text)
    text = text.lower()
    return text


# apply preprocessing
df["clean_text"] = df["email_text"].apply(preprocess)


# ---- VECTORIZATION ----

from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(max_features=3000)

X = cv.fit_transform(df["clean_text"]).toarray()
y = df["label"]


# ---- TRAIN TEST SPLIT ----

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---- MODEL TRAINING ----

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train, y_train)


# ---- PREDICTION ----

y_pred = model.predict(X_test)


# ---- EVALUATION ----

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))
