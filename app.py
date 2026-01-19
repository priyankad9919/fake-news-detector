import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detector")
st.write("Check whether a news article is **REAL or FAKE** using Machine Learning.")

# Load dataset
data = pd.read_csv("dataset.csv")

# Split data
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,stratify=y
)

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test accuracy
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)

st.info(f"📊 Model Accuracy: {accuracy:.2f}")

# User input
user_news = st.text_area("✍️ Enter News Text Below", height=150)

if st.button("Check News"):
    if user_news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        news_vec = vectorizer.transform([user_news])
        result = model.predict(news_vec)[0]
        confidence = model.predict_proba(news_vec).max()

        if result == "FAKE":
            st.error(f"🛑 Fake News Detected\n\nConfidence: {confidence:.2f}")
        else:
            st.success(f"✅ This News Looks Real\n\nConfidence: {confidence:.2f}")
