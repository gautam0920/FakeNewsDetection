import pandas as pd
import sys
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
# Load true news dataset

true_df = pd.read_csv('True.csv')
true_df['label'] = 0  # Add a label column for true news

# Load fake news dataset
fake_df = pd.read_csv('Fake.csv')
fake_df['label'] = 1  # Add a label column for fake news

# Combine the datasets
df = pd.concat([true_df, fake_df], ignore_index=True)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

#train the model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

# Make predictions on the test set
predictions = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)
classification_report_result = classification_report(y_test, predictions)

# Print the evaluation results
print(f'Accuracy: {accuracy}')
print(f'Classification Report:\n{classification_report_result}')

def classify_text(text: str):
    if not text or not text.strip():
        print("No text provided. Please enter a non-empty news article.")
        return
    pred = model.predict([text])[0]
    # If classifier supports predict_proba, show confidence
    conf = None
    if hasattr(model, 'predict_proba'):
        try:
            probs = model.predict_proba([text])[0]
            conf = max(probs)
        except Exception:
            conf = None

    label = 'true' if pred == 0 else 'fake'
    if conf is not None:
        print(f"Prediction: The news is likely to be {label}. (confidence: {conf:.2f})")
    else:
        print(f"Prediction: The news is likely to be {label}.")
    # Provide an explanation (top contributing features)
    try:
        explain_text(text, top_n=8)
    except Exception:
        pass


def explain_text(text: str, top_n: int = 8):
    """Print the top_n features (n-grams) that most influenced the prediction.

    This extracts the fitted TfidfVectorizer and MultinomialNB from the pipeline.
    For multinomial NB we can use log probabilities times feature value as a simple
    proxy for importance for the given document.
    """
    # Only works when pipeline is make_pipeline(TfidfVectorizer(), MultinomialNB())
    try:
        vec = None
        clf = None
        # If pipeline used named steps, we could access by name; try both
        if hasattr(model, 'named_steps'):
            steps = model.named_steps
            # find first vectorizer and classifier
            for s in steps.values():
                if isinstance(s, TfidfVectorizer):
                    vec = s
                # MultinomialNB may be nested inside the pipeline as well
            # classifier is the last step
            clf = list(steps.values())[-1]
        else:
            # fallback: pipeline steps attribute
            steps = model.steps
            vec = steps[0][1]
            clf = steps[-1][1]

        if vec is None or clf is None:
            print("Explanation unavailable: unexpected pipeline structure.")
            return

        # Transform text to tfidf vector
        Xv = vec.transform([text])
        feature_names = vec.get_feature_names_out()

        # For MultinomialNB, log prob of feature given class is in feature_log_prob_
        if hasattr(clf, 'feature_log_prob_'):
            # compute per-feature contribution: tfidf_value * (log P(f|class_pos) - log P(f|class_neg))
            import numpy as np

            # difference between class 1 and class 0
            if clf.feature_log_prob_.shape[0] >= 2:
                diff = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            else:
                diff = clf.feature_log_prob_[0]

            tv = Xv.toarray()[0]
            contributions = tv * diff
            # get top positive contributions (towards class 1 / fake) and negative (towards true)
            idx_sorted = np.argsort(-np.abs(contributions))
            top_idx = idx_sorted[:top_n]

            rows = []
            for i in top_idx:
                if tv[i] == 0:
                    continue
                rows.append((feature_names[i], contributions[i], tv[i]))

            if not rows:
                print("No informative features found in the input.")
                return

            print(f"Top {len(rows)} features affecting prediction (feature, contribution, tfidf):")
            for feat, contrib, tv in rows:
                direction = 'fake' if contrib > 0 else 'true'
                print(f"  {feat:20}  {contrib:7.3f}  (tfidf={tv:.3f}) -> {direction}")
        else:
            print("Explanation unavailable: classifier doesn't expose feature_log_prob_.")
    except Exception as e:
        print(f"Explanation error: {e}")


if __name__ == '__main__':
    # If there's piped input or command-line argument, classify once and exit
    try:
        # Check for command-line arguments (join them as a single text)
        if len(sys.argv) > 1:
            text = ' '.join(sys.argv[1:]).strip()
            classify_text(text)
            sys.exit(0)

        # Check for piped stdin
        if not sys.stdin.isatty():
            stdin_text = sys.stdin.read().strip()
            if stdin_text:
                classify_text(stdin_text)
            sys.exit(0)

        # Otherwise, run interactive loop
        while True:
            user_input = input("Enter a news article to classify as True or Fake (or 'quit' to exit): ")
            if user_input.strip().lower() in ('q', 'quit', 'exit'):
                print('Exiting')
                break
            classify_text(user_input)
    except KeyboardInterrupt:
        print('\nInterrupted, exiting')