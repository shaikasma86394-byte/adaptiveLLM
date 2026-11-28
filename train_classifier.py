
import pandas as pd
import numpy as np
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("query_dataset.csv")

queries = data["query"].astype(str).tolist()
labels = data["label"].values

print("Total questions:", len(queries))
print("Category distribution:")
print(data["label"].value_counts())

# 2. Load embedding model
print("\nLoading embedding model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Generate embeddings
print("\nGenerating embeddings...")

X = embedding_model.encode(
    queries,
    show_progress_bar=True
)

joblib.dump(
    {"embeddings": X, "labels": y if "y" in locals() else labels},
    "training_reference.pkl"
)

y = np.array(labels)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Train classifier
print("\nTraining classifier...")

classifier = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

classifier.fit(X_train, y_train)

# 6. Evaluate
predictions = classifier.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Save both models
joblib.dump(classifier, "classifier.pkl")
joblib.dump(embedding_model, "embedding_model.pkl")

print("\nBoth models saved successfully!")
