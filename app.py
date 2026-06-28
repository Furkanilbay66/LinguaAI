# app.py
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
import random

app = Flask(__name__)
app.secret_key = 'lingua-ai-secret-2024'
CORS(app)

# Modelleri yükle
model = joblib.load('models/level_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le_level = joblib.load('models/le_level.pkl')
le_type = joblib.load('models/le_type.pkl')
le_word = joblib.load('models/le_word.pkl')

with open('models/levels.json', 'r', encoding='utf-8') as f:
    LEVELS = json.load(f)

with open('models/words.json', 'r', encoding='utf-8') as f:
    WORDS = json.load(f)

# Kelimeleri seviye ve türe göre grupla
words_by_level = {level: {'Sıfat': [], 'Zarf': [], 'Fiil': []} for level in LEVELS}

for word in WORDS:
    level = word['seviye']
    word_type = word['tur']
    if level in words_by_level and word_type in words_by_level[level]:
        words_by_level[level][word_type].append(word)

# ============================================
# ANA SAYFA
# ============================================
@app.route('/')
def index():
    return render_template('index.html', levels=LEVELS)

# ============================================
# SEVİYE TAHMİNİ
# ============================================
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    error = None
    
    if request.method == 'POST':
        try:
            word = request.form.get('word', '').lower().strip()
            
            if not word:
                error = 'Lütfen bir kelime girin!'
                return render_template('predict.html', error=error, levels=LEVELS)
            
            word_length = len(word)
            syllable_count = len(word) // 3 + 1
            
            if word.endswith('ly'):
                word_type = 'Zarf'
            elif word.endswith('ed') or word.endswith('ing') or word.endswith('en'):
                word_type = 'Fiil'
            else:
                word_type = 'Sıfat'
            
            type_encoded = le_type.transform([word_type])[0]
            
            input_data = pd.DataFrame([{
                'uzunluk': word_length,
                'hece_sayisi': syllable_count,
                'tur_encoded': type_encoded
            }])
            
            scaled = scaler.transform(input_data)
            pred = model.predict(scaled)[0]
            proba = model.predict_proba(scaled)[0]
            
            # Kelimenin Türkçesini bul
            turkce = ''
            for w in WORDS:
                if w['kelime'] == word:
                    turkce = w.get('turkce', '')
                    break
            
            result = {
                'word': word,
                'turkce': turkce,
                'word_type': word_type,
                'length': word_length,
                'syllables': syllable_count,
                'level': LEVELS[pred],
                'confidence': round(max(proba) * 100, 2)
            }
            
        except Exception as e:
            error = str(e)
    
    return render_template('predict.html',
                         result=result,
                         error=error,
                         levels=LEVELS)

# ============================================
# KELİME LİSTESİ
# ============================================
@app.route('/words')
def words():
    selected_level = request.args.get('level', 'A1')
    selected_type = request.args.get('type', 'Sıfat')
    
    word_list = []
    if selected_level in words_by_level and selected_type in words_by_level[selected_level]:
        word_list = words_by_level[selected_level][selected_type]
    
    return render_template('words.html',
                         levels=LEVELS,
                         selected_level=selected_level,
                         selected_type=selected_type,
                         word_list=word_list)

# ============================================
# PRATİK YAP
# ============================================
@app.route('/practice')
def practice():
    return render_template('practice.html', levels=LEVELS)

@app.route('/api/practice', methods=['POST'])
def api_practice():
    try:
        data = request.get_json()
        level = data.get('level', 'all')
        question_count = int(data.get('count', 15))
        question_type = data.get('type', 'all')
        
        with open('data/practice_questions.json', 'r', encoding='utf-8') as f:
            all_questions = json.load(f)
        
        # Seviyeye göre filtrele
        if level == 'all':
            level_questions = all_questions.copy()
        else:
            level_questions = [q for q in all_questions if q['level'] == level]
        
        # Türüne göre filtrele
        if question_type != 'all':
            level_questions = [q for q in level_questions if q['type'] == question_type]
        
        # Yeterli soru yoksa hepsini al
        if len(level_questions) < question_count:
            question_count = len(level_questions)
        
        if question_count == 0:
            return jsonify({
                'success': False,
                'error': 'Bu seviyede soru bulunamadı!'
            }), 400
        
        # HER SEFERİNDE FARKLI SORULAR SEÇ (random.sample)
        selected_questions = random.sample(level_questions, question_count)
        
        # Seçenekleri karıştır
        for q in selected_questions:
            random.shuffle(q['options'])
        
        return jsonify({
            'success': True,
            'questions': selected_questions,
            'total': len(all_questions)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

# ============================================
# HAKKINDA
# ============================================
@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    print("=" * 70)
    print("📚 LINGUAAI - DİL SEVİYESİ BELİRLEME SİSTEMİ")
    print("=" * 70)
    print(f"📁 Ana Sayfa: http://localhost:5000/")
    print(f"📁 Tahmin: http://localhost:5000/predict")
    print(f"📁 Kelimeler: http://localhost:5000/words")
    print(f"📁 Pratik: http://localhost:5000/practice")
    print("=" * 70)
    app.run(debug=True, host='0.0.0.0', port=5000)