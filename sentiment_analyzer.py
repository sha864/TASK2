"""
🎬 Movie Review Sentiment Analyzer with User Input
Author: [Your Name]
Description:
This script trains a sentiment analysis model using NLTK's movie_reviews dataset.
Then it allows you to input your own movie review sentences to get predicted sentiment.
"""

import nltk
from nltk.corpus import movie_reviews
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# Download required NLTK data
nltk.download('movie_reviews')

# Load and shuffle movie reviews dataset
documents = [(movie_reviews.raw(fileid), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]
random.shuffle(documents)

# Split into texts and labels
texts = [text for text, label in documents]
labels = [label for text, label in documents]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42)

# Convert text to vectors
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test and show accuracy
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy on test set: {round(accuracy * 100, 2)}%")

# Show sample predictions
print("\n📋 Sample Predictions:")
for i in range(3):
    print(f"Review snippet: {X_test[i][:100].replace('\n', ' ')}...")
    print(f"Actual: {y_test[i]} | Predicted: {y_pred[i]}\n")

# Confusion matrix (bonus)
conf_matrix = confusion_matrix(y_test, y_pred, labels=["pos", "neg"])
sns.heatmap(conf_matrix, annot=True, fmt='d',
            xticklabels=["Positive", "Negative"],
            yticklabels=["Positive", "Negative"])
plt.title("📊 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Save model (optional)
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

# 🔄 Predict your own reviews
print("\n🔍 You can now enter your own movie reviews (type 'exit' to quit):\n")
while True:
    user_input = input("Enter a sentence: ")
    if user_input.lower() == 'exit':
        print("👋 Exiting. Thank you!")
        break
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)[0]
    sentiment = "Positive" if prediction == "pos" else "Negative"
    print(f"Sentiment: {sentiment}\n")
