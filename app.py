from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import hashlib
import os
import pickle
from functools import wraps

app = Flask(__name__)
app.secret_key = os.urandom(24)

DB_PATH = 'database.db'
MODEL_PATH = 'model/fake_news_model.pkl'
VECTORIZER_PATH = 'model/tfidf_vectorizer.pkl'

# ─────────────────────────────────────────────
#  Database helpers
# ─────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    
    return conn

def init_db():
    conn = get_db()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    UNIQUE NOT NULL,
            password TEXT    NOT NULL,
            email    TEXT,
            created  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            news_text  TEXT    NOT NULL,
            result     TEXT    NOT NULL,
            confidence REAL,
            created    DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ─────────────────────────────────────────────
#  Auth decorator
# ─────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────
#  Model loader
# ─────────────────────────────────────────────
def load_model():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('home'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        if not username or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('login.html')
        conn = get_db()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ? AND password = ?',
            (username, hash_password(password))
        ).fetchone()
        conn.close()
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash(f'Welcome back, {user["username"]}!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        confirm  = request.form['confirm_password']
        email    = request.form.get('email', '').strip()
        if not username or not password or not confirm:
            flash('Please fill in all required fields.', 'error')
            return render_template('register.html')
        if len(username) < 3:
            flash('Username must be at least 3 characters.', 'error')
            return render_template('register.html')
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('register.html')
        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')
        try:
            conn = get_db()
            conn.execute(
                'INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
                (username, hash_password(password), email)
            )
            conn.commit()
            conn.close()
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already taken. Try another.', 'error')
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/home')
@login_required
def home():
    conn = get_db()
    history = conn.execute(
        'SELECT * FROM detections WHERE user_id = ? ORDER BY created DESC LIMIT 10',
        (session['user_id'],)
    ).fetchall()
    total = conn.execute(
        'SELECT COUNT(*) as cnt FROM detections WHERE user_id = ?',
        (session['user_id'],)
    ).fetchone()['cnt']
    fake_cnt = conn.execute(
        "SELECT COUNT(*) as cnt FROM detections WHERE user_id = ? AND result = 'FAKE'",
        (session['user_id'],)
    ).fetchone()['cnt']
    real_cnt = conn.execute(
        "SELECT COUNT(*) as cnt FROM detections WHERE user_id = ? AND result = 'REAL'",
        (session['user_id'],)
    ).fetchone()['cnt']
    conn.close()
    return render_template('home.html',
        history=history, total=total, fake_cnt=fake_cnt, real_cnt=real_cnt)

@app.route('/detect', methods=['GET', 'POST'])
@login_required
def detect():
    result = None
    confidence = None
    news_text = ''
    if request.method == 'POST':
        news_text = request.form.get('news_text', '').strip()
        if not news_text:
            flash('Please enter some text to analyse.', 'error')
            return render_template('detect.html', result=None)
        if len(news_text) < 20:
            flash('Please provide at least 20 characters for accurate analysis.', 'error')
            return render_template('detect.html', result=None, news_text=news_text)
        model, vectorizer = load_model()
        if model is None:
            flash('Model not trained yet. Please run train_model.py first.', 'error')
            return render_template('detect.html', result=None, news_text=news_text)
        features = vectorizer.transform([news_text])
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        confidence = round(max(proba) * 100, 2)
        result = 'FAKE' if prediction == 0 else 'REAL'
        # Save to DB
        conn = get_db()
        conn.execute(
            'INSERT INTO detections (user_id, news_text, result, confidence) VALUES (?, ?, ?, ?)',
            (session['user_id'], news_text[:1000], result, confidence)
        )
        conn.commit()
        conn.close()
    return render_template('detect.html', result=result, confidence=confidence, news_text=news_text)

@app.route('/api/detect', methods=['POST'])
@login_required
def api_detect():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing text field'}), 400
    model, vectorizer = load_model()
    if model is None:
        return jsonify({'error': 'Model not trained'}), 503
    features   = vectorizer.transform([data['text']])
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    return jsonify({
        'result':     'FAKE' if prediction == 0 else 'REAL',
        'confidence': round(max(proba) * 100, 2)
    })

if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)
