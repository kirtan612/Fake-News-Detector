from flask import Flask, render_template, request
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# -----------------
# Data Preprocessing
# -----------------
Fake_df = pd.read_csv('news1.csv')
Real_df = pd.read_csv('news2.csv')

Fake_df['predict'] = 0
Real_df['predict'] = 1

df = pd.concat([Fake_df, Real_df])

def wordopt(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['text'] = df['text'].apply(wordopt)

X = df['text']
y = df['predict']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(X_train)
xv_test = vectorization.transform(X_test)

# -----------------
# Model Training
# -----------------
LR_model = LogisticRegression(max_iter=200, solver='lbfgs')
LR_model.fit(xv_train, y_train)

deci_model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
deci_model.fit(xv_train, y_train)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(xv_train, y_train)

# -----------------
# Flask Routes
# -----------------
@app.route("/", methods=["GET", "POST"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]
    new_data = pd.DataFrame({"text": [news]})
    new_data["text"] = new_data["text"].apply(wordopt)
    new_xv_test = vectorization.transform(new_data["text"])

    pred_LR = LR_model.predict(new_xv_test)[0]
    pred_DT = deci_model.predict(new_xv_test)[0]
    pred_RF = rf.predict(new_xv_test)[0]

    def output(n): return "✅ Real News" if n == 1 else "❌ Fake News"

    result = f"""
    Logistic Regression: {output(pred_LR)} <br>
    Decision Tree: {output(pred_DT)} <br>
    Random Forest: {output(pred_RF)}
    """

    return render_template("fakenews.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
