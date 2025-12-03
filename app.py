from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import cohere
import joblib
import pickle
import numpy as np
import nltk
import os
import speech_recognition as sr
from pydub import AudioSegment
import tempfile
import shutil
from datetime import datetime
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from deep_translator import GoogleTranslator
from langdetect import detect, DetectorFactory
import xgboost as xgb 
DetectorFactory.seed = 0  # For consistent results

def detect_and_translate_to_english(text, source_language='auto'):
    """
    Detect language and translate text to English if needed
    Returns: (translated_text, detected_language, was_translated)
    """
    try:
        # If source language is specified and not auto, use it
        if source_language != 'auto':
            detected_lang = source_language
        else:
            # Auto-detect language
            try:
                detected_lang = detect(text)
            except:
                detected_lang = 'en'  # Default to English if detection fails
        
        # If already English, no translation needed
        if detected_lang == 'en':
            return text, detected_lang, False
        
        # Translate to English
        translator = GoogleTranslator(source=detected_lang, target='en')
        translated_text = translator.translate(text)
        
        return translated_text, detected_lang, True
        
    except Exception as e:
        print(f"Translation error: {str(e)}")
        # Return original text if translation fails
        return text, 'unknown', False
try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. TensorFlow model will be skipped.")
from pymongo import MongoClient
from collections import Counter

nltk.download('stopwords')

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

try:
    client = MongoClient("mongodb://localhost:27017/")
    db = client["mental_health_db"]
    results_collection = db["survey_results"]
    MONGODB_AVAILABLE = True
except Exception as e:
    print(f"Warning: MongoDB connection failed: {e}")
    MONGODB_AVAILABLE = False

co = cohere.Client(os.environ.get('COHERE_API_KEY', "PwxLrp8utiFT7F2Tl8ZrhGkO10seXHq70FE1lgv7"))

questions = [
    {"type": "word", "text": "Alone →", "placeholder": "e.g., isolated, peaceful, scared"},
    {"type": "word", "text": "Failure →", "placeholder": "e.g., shame, learning, inevitable"},
    {"type": "word", "text": "Joy →", "placeholder": "e.g., laughter, rare, music"},
    {"type": "scenario", "text": "Describe your ideal day in 3 words →", "placeholder": "e.g., sunny, relaxed, fulfilled"},
    {"type": "scenario", "text": "Complete: 'When I wake up, I feel...' →", "placeholder": "e.g., tired but hopeful"},
    {"type": "scenario", "text": "What's something you've given up on? →", "placeholder": "e.g., trusting people"},
    {"type": "scenario", "text": "If emotions were weather, yours would be... →", "placeholder": "e.g., cloudy with lightning"},
    {"type": "scenario", "text": "What comforts you when you're low? →", "placeholder": "e.g., music, solitude"},
    {"type": "scenario", "text": "'I wish people knew...' →", "placeholder": "e.g., how hard I try"},
    {"type": "scenario", "text": "What does 'okay' look like for you? →", "placeholder": "e.g., getting out of bed"},
    {"type": "behavioral", "text": "Rate your energy today (1-10) →", "placeholder": "e.g., 3"},
    {"type": "behavioral", "text": "Do you cancel plans often? (Y/N) →", "placeholder": "e.g., Y"},
    {"type": "behavioral", "text": "Do you still enjoy old hobbies? (Y/N) →", "placeholder": "e.g., N"},
    {"type": "behavioral", "text": "When stressed, you: (1) isolate or (2) seek people →", "placeholder": "e.g., 1"},
    {"type": "behavioral", "text": "Do you have someone to talk to? (Y/N) →", "placeholder": "e.g., Y"}
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/text-input')
def text_input():
    return render_template('text_input.html')

@app.route('/audio-input')
def audio_input():
    return render_template('audio_input.html')

@app.route('/therapeutic-game')
def therapeutic_game():
    return render_template('therapeutic_game.html')

@app.route('/questionnaire')
def questionnaire():
    return render_template('questionnaire.html')

@app.route('/translator')
def translator():
    return render_template('translator.html')

@app.route('/translate', methods=['POST'])
def translate_text():
    try:
        data = request.get_json()
        text = data.get('text', '')
        source_lang = data.get('source_lang', 'auto')
        target_lang = data.get('target_lang', 'en')
        
        if not text:
            return jsonify({"error": "No text provided"})
        
        # Detect language if auto is selected
        if source_lang == 'auto':
            try:
                detected_lang = detect(text)
                source_lang = detected_lang
            except:
                source_lang = 'en'  # Default fallback
        
        # Create translator instance
        translator = GoogleTranslator(source=source_lang, target=target_lang)
        
        # Translate the text
        translated_text = translator.translate(text)
        
        return jsonify({
            "translated_text": translated_text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "confidence": None  # deep-translator doesn't provide confidence scores
        })
        
    except Exception as e:
        print(f"Translation error: {str(e)}")
        return jsonify({"error": f"Translation failed: {str(e)}"})

@app.route('/get-languages', methods=['GET'])
def get_languages():
    """Return available languages for translation"""
    # Define supported languages for Google Translator via deep-translator
    languages = {
        'af': 'Afrikaans', 'sq': 'Albanian', 'am': 'Amharic', 'ar': 'Arabic', 'hy': 'Armenian',
        'az': 'Azerbaijani', 'eu': 'Basque', 'be': 'Belarusian', 'bn': 'Bengali', 'bs': 'Bosnian',
        'bg': 'Bulgarian', 'ca': 'Catalan', 'ceb': 'Cebuano', 'ny': 'Chichewa', 'zh': 'Chinese',
        'co': 'Corsican', 'hr': 'Croatian', 'cs': 'Czech', 'da': 'Danish', 'nl': 'Dutch',
        'en': 'English', 'eo': 'Esperanto', 'et': 'Estonian', 'tl': 'Filipino', 'fi': 'Finnish',
        'fr': 'French', 'fy': 'Frisian', 'gl': 'Galician', 'ka': 'Georgian', 'de': 'German',
        'el': 'Greek', 'gu': 'Gujarati', 'ht': 'Haitian Creole', 'ha': 'Hausa', 'haw': 'Hawaiian',
        'iw': 'Hebrew', 'he': 'Hebrew', 'hi': 'Hindi', 'hmn': 'Hmong', 'hu': 'Hungarian',
        'is': 'Icelandic', 'ig': 'Igbo', 'id': 'Indonesian', 'ga': 'Irish', 'it': 'Italian',
        'ja': 'Japanese', 'jw': 'Javanese', 'kn': 'Kannada', 'kk': 'Kazakh', 'km': 'Khmer',
        'ko': 'Korean', 'ku': 'Kurdish', 'ky': 'Kyrgyz', 'lo': 'Lao', 'la': 'Latin',
        'lv': 'Latvian', 'lt': 'Lithuanian', 'lb': 'Luxembourgish', 'mk': 'Macedonian', 'mg': 'Malagasy',
        'ms': 'Malay', 'ml': 'Malayalam', 'mt': 'Maltese', 'mi': 'Maori', 'mr': 'Marathi',
        'mn': 'Mongolian', 'my': 'Myanmar', 'ne': 'Nepali', 'no': 'Norwegian', 'or': 'Odia',
        'ps': 'Pashto', 'fa': 'Persian', 'pl': 'Polish', 'pt': 'Portuguese', 'pa': 'Punjabi',
        'ro': 'Romanian', 'ru': 'Russian', 'sm': 'Samoan', 'gd': 'Scots Gaelic', 'sr': 'Serbian',
        'st': 'Sesotho', 'sn': 'Shona', 'sd': 'Sindhi', 'si': 'Sinhala', 'sk': 'Slovak',
        'sl': 'Slovenian', 'so': 'Somali', 'es': 'Spanish', 'su': 'Sundanese', 'sw': 'Swahili',
        'sv': 'Swedish', 'tg': 'Tajik', 'ta': 'Tamil', 'te': 'Telugu', 'th': 'Thai',
        'tr': 'Turkish', 'uk': 'Ukrainian', 'ur': 'Urdu', 'ug': 'Uyghur', 'uz': 'Uzbek',
        'vi': 'Vietnamese', 'cy': 'Welsh', 'xh': 'Xhosa', 'yi': 'Yiddish', 'yo': 'Yoruba', 'zu': 'Zulu'
    }
    return jsonify(languages)

from audio_handler import process_audio_for_speech, store_audio_as_wav as store_wav_file

@app.route('/predict-audio', methods=['POST'])
def predict_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided. Please upload an audio file."})
        
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({"error": "No audio file selected. Please upload an audio file."})
        
        # Log the received file information for debugging
        print(f"Received audio file: {audio_file.filename}, Content-Type: {audio_file.content_type}")
        audio_file.seek(0)  # Reset pointer
        file_size = len(audio_file.read())
        print(f"File size: {file_size} bytes")
        
        if file_size == 0:
            return jsonify({"error": "Audio file is empty. Please try recording again."})
        
        # Reset file pointer
        audio_file.seek(0)
        
        # Process audio for speech recognition
        speech_result = process_audio_for_speech(audio_file)
        
        if speech_result.get("error"):
            return jsonify({"error": speech_result["error"]})
        
        text = speech_result["text"]
        
        # Store audio in WAV format (reset pointer first)
        audio_file.seek(0)
        wav_file_path = store_wav_file(audio_file)
        
        if isinstance(wav_file_path, str) and wav_file_path.startswith("Error:"):
            # Audio processing worked but storage failed - continue with prediction
            wav_file_path = "Storage failed but audio processed successfully"
        
        # Predict using the text
        predictions = predict_all_models(text)
        final_result = majority_vote(predictions)
        
        return jsonify({
            "predictions": predictions,
            "final_result": final_result,
            "input_text": text,
            "transcript": text,
            "wav_file_path": wav_file_path,
            "duration_ms": speech_result.get("duration_ms", 0)
        })
        
    except Exception as e:
        print(f"Error in predict_audio: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Error processing audio: {str(e)}"})

# Old audio processing functions removed - now using audio_handler.py
# audio_to_text function removed - now using audio_handler.process_audio_for_speech

@app.route('/predict-text', methods=['POST'])
def predict_text():
    data = request.get_json()
    text = data.get('text', '')
    source_language = data.get('source_language', 'auto')  # Get selected language
    
    if not text:
        return jsonify({"error": "No text provided"})
    
    # Detect and translate to English if needed
    english_text, detected_lang, was_translated = detect_and_translate_to_english(text, source_language)
    
    # Run predictions on the English text
    predictions = predict_all_models(english_text)
    final_result = majority_vote(predictions)
    
    # Get language name for display
    languages = {
        'af': 'Afrikaans', 'sq': 'Albanian', 'am': 'Amharic', 'ar': 'Arabic', 'hy': 'Armenian',
        'az': 'Azerbaijani', 'eu': 'Basque', 'be': 'Belarusian', 'bn': 'Bengali', 'bs': 'Bosnian',
        'bg': 'Bulgarian', 'ca': 'Catalan', 'ceb': 'Cebuano', 'ny': 'Chichewa', 'zh': 'Chinese',
        'co': 'Corsican', 'hr': 'Croatian', 'cs': 'Czech', 'da': 'Danish', 'nl': 'Dutch',
        'en': 'English', 'eo': 'Esperanto', 'et': 'Estonian', 'tl': 'Filipino', 'fi': 'Finnish',
        'fr': 'French', 'fy': 'Frisian', 'gl': 'Galician', 'ka': 'Georgian', 'de': 'German',
        'el': 'Greek', 'gu': 'Gujarati', 'ht': 'Haitian Creole', 'ha': 'Hausa', 'haw': 'Hawaiian',
        'iw': 'Hebrew', 'he': 'Hebrew', 'hi': 'Hindi', 'hmn': 'Hmong', 'hu': 'Hungarian',
        'is': 'Icelandic', 'ig': 'Igbo', 'id': 'Indonesian', 'ga': 'Irish', 'it': 'Italian',
        'ja': 'Japanese', 'jw': 'Javanese', 'kn': 'Kannada', 'kk': 'Kazakh', 'km': 'Khmer',
        'ko': 'Korean', 'ku': 'Kurdish', 'ky': 'Kyrgyz', 'lo': 'Lao', 'la': 'Latin',
        'lv': 'Latvian', 'lt': 'Lithuanian', 'lb': 'Luxembourgish', 'mk': 'Macedonian', 'mg': 'Malagasy',
        'ms': 'Malay', 'ml': 'Malayalam', 'mt': 'Maltese', 'mi': 'Maori', 'mr': 'Marathi',
        'mn': 'Mongolian', 'my': 'Myanmar', 'ne': 'Nepali', 'no': 'Norwegian', 'or': 'Odia',
        'ps': 'Pashto', 'fa': 'Persian', 'pl': 'Polish', 'pt': 'Portuguese', 'pa': 'Punjabi',
        'ro': 'Romanian', 'ru': 'Russian', 'sm': 'Samoan', 'gd': 'Scots Gaelic', 'sr': 'Serbian',
        'st': 'Sesotho', 'sn': 'Shona', 'sd': 'Sindhi', 'si': 'Sinhala', 'sk': 'Slovak',
        'sl': 'Slovenian', 'so': 'Somali', 'es': 'Spanish', 'su': 'Sundanese', 'sw': 'Swahili',
        'sv': 'Swedish', 'tg': 'Tajik', 'ta': 'Tamil', 'te': 'Telugu', 'th': 'Thai',
        'tr': 'Turkish', 'uk': 'Ukrainian', 'ur': 'Urdu', 'ug': 'Uyghur', 'uz': 'Uzbek',
        'vi': 'Vietnamese', 'cy': 'Welsh', 'xh': 'Xhosa', 'yi': 'Yiddish', 'yo': 'Yoruba', 'zu': 'Zulu'
    }
    
    detected_language_name = languages.get(detected_lang, detected_lang)
    
    return jsonify({
        "predictions": predictions,
        "final_result": final_result,
        "input_text": text,
        "english_text": english_text if was_translated else None,
        "detected_language": detected_lang,
        "detected_language_name": detected_language_name,
        "was_translated": was_translated
    })

@app.route('/questions', methods=['GET'])
def get_questions():
    return jsonify(questions)

@app.route('/submit', methods=['POST'])
def submit():
    responses = request.get_json()
    full_analysis = analyze_responses(responses)

    paragraphs = full_analysis.split('\n\n')
    second_paragraph = paragraphs[1] if len(paragraphs) > 1 else paragraphs[0]
    compressed_summary = compress_summary(second_paragraph)
    predictions = predict_all_models(compressed_summary)
    final_result = majority_vote(predictions)

    if MONGODB_AVAILABLE:
        try:
            results_collection.insert_one({
                "responses": responses,
                "analysis": full_analysis,
                "compressed_summary": compressed_summary,
                "predictions": predictions,
                "final_result": final_result
            })
        except Exception as e:
            print(f"Warning: Could not save to MongoDB: {e}")

    session['analysis'] = full_analysis
    session['second_paragraph'] = compressed_summary
    session['predictions'] = predictions
    session['final_result'] = final_result

    return jsonify({"success": True})

@app.route('/results')
def results():
    analysis = session.get('analysis')
    second_paragraph = session.get('second_paragraph')
    predictions = session.get('predictions')
    final_result = session.get('final_result')
    if not analysis or not predictions:
        return redirect(url_for('home'))
    return render_template('results.html', analysis=analysis, second_paragraph=second_paragraph, predictions=predictions, final_result=final_result)

def analyze_responses(responses):
    try:
        prompt = f"""
        Analyze these survey responses from a user:
        {responses}

        Provide only a **concise psychological summary** of the user's 
        emotional and mental state in **one short paragraph** 
        (no headings, no bullet points, no numbered lists). The summary 
        should reflect emotional patterns, mindset, strengths, and concerns
        — all merged naturally in a narrative form.

        Then in a second paragraph, describe what kind of mental health condition the person may be showing signs of.
        """
        response = co.chat(
            model="c4ai-aya-expanse-32b",
            message=prompt,
            temperature=0.7,
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error with Cohere API: {e}")
        return "Unable to analyze responses at this time. Please try again later."

def compress_summary(paragraph):
    try:
        prompt = f"""Compress this paragraph into a summary of 50-60 words:
        {paragraph}
        """
        response = co.chat(
            model="c4ai-aya-summarize",
            message=prompt,
            temperature=0.7,
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error with Cohere API: {e}")
        return paragraph[:100] + "..." if len(paragraph) > 100 else paragraph

def majority_vote(preds):
    labels = [v.lower().strip() for v in preds.values()]
    count = Counter(labels)
    print(f"Individual model predictions: {preds}")
    print(f"Labels after processing: {labels}")
    print(f"Count of each label: {count}")
    if count["depression"] > count["non-depression"]:
        result = "Depressed"
    else:
        result = "Not Depressed"
    print(f"Final result: {result}")
    return result

tokenizer = RegexpTokenizer(r'\w+')
stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    words = tokenizer.tokenize(text)
    words = [word for word in words if word not in stop_words]
    words = [ps.stem(word) for word in words]
    return ' '.join(words)

def predict_all_models(text):
    predictions = {}

    try:
        cleaned = clean_text(text)
        vectorizer = joblib.load('ss/tfidf.pkl')
        transformed = vectorizer.transform([cleaned]).toarray()
        label_encoder = joblib.load('ss/label_encoder.pkl')

        def decode_label(label):
            return label_encoder.inverse_transform([label])[0]
    except Exception as e:
        print("ERROR: vectorizer or label_encoder failed →", e)
        return {"error": "Vectorizer failed"}

    # ---- Naive Bayes ----
    try:
        nb_model = joblib.load("ss/naive_bayes.pkl")
        predictions["Naive Bayes"] = decode_label(nb_model.predict(transformed)[0])
    except Exception as e:
        print("NB ERROR:", e)
        predictions["Naive Bayes"] = "error"

    # ---- Decision Tree ----
    try:
        dt_model = joblib.load("ss/decision_tree.pkl")
        predictions["Decision Tree"] = decode_label(dt_model.predict(transformed)[0])
    except Exception as e:
        print("DT ERROR:", e)
        predictions["Decision Tree"] = "error"

    # ---- Random Forest ----
    try:
        rf_model = joblib.load("ss/random_forest.pkl")
        predictions["Random Forest"] = decode_label(rf_model.predict(transformed)[0])
    except Exception as e:
        print("RF ERROR:", e)
        predictions["Random Forest"] = "error"

    # ---- XGBoost ----
    try:
        import xgboost as xgb
        if not hasattr(xgb.XGBClassifier, "use_label_encoder"):
            xgb.XGBClassifier.use_label_encoder = False
        xgb_model = joblib.load("ss/xgboost.pkl")
        predictions["XGBoost"] = decode_label(xgb_model.predict(transformed)[0])
    except Exception as e:
        print("XGB ERROR:", e)
        predictions["XGBoost"] = "error"

    # ---- LightGBM ----
    try:
        with open("ss/lightgbm.pkl", "rb") as f:
            lgbm_model = pickle.load(f)
        predictions["LightGBM"] = decode_label(lgbm_model.predict(transformed)[0])
    except Exception as e:
        print("LGBM ERROR:", e)
        predictions["LightGBM"] = "error"

    return predictions

    

if __name__ == '__main__':
    # Create necessary directories
    for directory in ['uploads', 'temp_uploads', 'temp_audio_processing']:
        if not os.path.exists(directory):
            os.makedirs(directory)
    
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 7081)))
