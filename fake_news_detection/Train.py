import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample dataset
data = {
    "text": [
        "Government launches new scheme for farmers",
        "Aliens landed in New York yesterday",
        "Stock market reaches all time high",
        "Celebrity reveals secret cure for cancer"
    ],
    "label": [1, 0, 1, 0]  # 1 = Real, 0 = Fake
}
df = pd.DataFrame(data)

# Convert text to features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model + vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model trained successfully!")