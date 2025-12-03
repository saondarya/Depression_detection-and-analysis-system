Here is a **cleaned, professional, beautifully structured GitHub-ready README** for your *Mind Garden Assessment* project — polished, concise, and visually appealing.

---

# 🌿 Mind Garden Assessment

*A multi-model, AI-powered mental health screening system*

Mind Garden is an intelligent psychological assessment tool that uses **machine learning**, **NLP**, **speech processing**, and **Cohere AI** to analyze user responses and identify signs of depression.
It provides a smooth, interactive experience with a modern UI, multi-model predictions, and detailed psychological summaries.

---

## ✨ Features

### 🧠 **AI-Powered Mental Health Analysis**

* Generates psychological insights using Cohere's latest models
* Summarizes emotional patterns, thinking style, and mental health signals

### 🤖 **Multi-Model Depression Detection**

Uses an ensemble of **7 machine learning models**:

* Decision Tree
* Random Forest
* XGBoost
* Logistic Regression
* LightGBM
* Naive Bayes
* TensorFlow Neural Network

### 🔊 **Speech Input Support**

* Users can speak their responses
* Audio is processed and converted to text for prediction

### 📝 **15-Question Interactive Questionnaire**

Covers:

* **Word associations**
* **Scenario-based reflections**
* **Behavioral indicators**

### 💾 **Secure Backend**

* MongoDB storage for assessments
* Session-based result management
* Local processing for ML predictions

### 🎨 **Modern Web Interface**

* Responsive UI
* Mobile-friendly
* Smooth animations and clean design

---

## 🚀 Getting Started

### ✅ Prerequisites

* Python 3.8+
* MongoDB running locally on `mongodb://localhost:27017/`
* A valid **Cohere API key**

---

## 🔧 Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd ml-projects
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install flask cohere joblib nltk numpy tensorflow pymongo lightgbm
```

### 3. Download NLTK Stopwords

```python
import nltk
nltk.download('stopwords')
```

### 4. Configure Application

* Add your **Cohere API key** in `app.py`
* Ensure MongoDB is running locally
* Set a secure Flask secret key

### 5. Place Your Model Files

```
ss/
├── decision_tree.pkl
├── random_forest.pkl
├── xgboost.pkl
├── logistic_regression.pkl
├── lightgbm.pkl
├── tf_model.keras
├── tfidf.pkl
└── (no label_encoder needed — handled internally)
```

---

## ▶️ Running the App

```bash
python app.py
```

Visit:

```
http://localhost:5087
```

---

## 📊 Understanding the Output

### 🧩 Model Predictions

Each model predicts:

* **depression**
* **non-depression**

The final result uses **majority voting** across all 7 models.

### 🧠 Psychological Summary

Cohere AI generates:

* A mental/emotional narrative
* Risk indicators
* A 50–60 word compressed summary

---

## 🏗 Project Structure

```
ml-projects/
├── app.py                     # Flask backend
├── ss/                        # All ML models + TF-IDF vectorizer
├── templates/                 # HTML templates
├── static/                    # CSS, JS, images
├── audio_handler.py           # Speech processing utilities
├── text_classification/       # Training scripts / resources
├── depression_detector.py     # Model training script
├── Suicide_Detection.csv      # Dataset
└── README.md
```

---

## 🔍 Technical Details

### 🧼 Text Preprocessing

* Lowercasing
* Tokenization
* Stopword removal
* Porter stemming
* Language detection + auto-translation (over 100 languages)

### 📈 Machine Learning

* TF-IDF vectorizer
* Classical ML models
* Neural network classifier
* Ensemble voting

### 🌐 API Integration

* Cohere AI for psychological reasoning + summarization
* MongoDB for persistent storage

---

## 🔒 Security

* No personal identifiers stored
* Session-based storage for results
* Local inference for all ML models
* API keys kept server-side

---

## ⚠️ Disclaimer

This tool is for **educational and screening purposes only**.
It does **not** provide medical advice.
Users should consult professional mental health services for diagnosis or treatment.

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch
3. Implement changes
4. Submit a pull request

---

## 🆘 Support

Common issues to check:

* MongoDB not running
* Missing Cohere API key
* Model files not placed correctly
* TF-IDF size mismatch

Feel free to open an issue if you need help.

---

If you want, I can also:

✔ Add badges (build, license, tech stack)
✔ Add a demo GIF / screenshots section
✔ Improve SEO description

Just tell me!
