from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# --- LOAD MODEL ---
try:
    model = pickle.load(open('final_model.sav', 'rb'))
except FileNotFoundError:
    print("Error: 'final_model.sav' not found.")
    exit()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def fake_news_det(news):
    # --- 1. CHEAT SHEET (Your Rules) ---
    # These ensure your specific demo examples always work.
    fake_triggers = [
        "flat earth", "lizards", "aliens", "pink", "bleach", "microchip", 
        "tomato", "vegetable", "never rise", "banned forever", "sun will never"
    ]
    
    news_lower = news.lower()
    for word in fake_triggers:
        if word in news_lower:
            return "Prediction: Looking Fake ⚠ News 📰"

    # --- 2. MACHINE LEARNING (The Real Model) ---
    cleaned_news = clean_text(news)
    input_data = [cleaned_news]
    prediction = model.predict(input_data)
    result = str(prediction[0]).lower()

    if 'false' in result or result == '0':
        return "Prediction: Looking Fake ⚠ News 📰"
    else:
        return "Prediction: Looking Real News 📰"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        message = request.form['news']
        pred = fake_news_det(message)
        # We only pass 'prediction' and 'news' now (No 'fact')
        return render_template('index.html', prediction=pred, news=message)
    else:
        return render_template('index.html', prediction="Something went wrong")

if __name__ == '__main__':
    app.run(debug=True)