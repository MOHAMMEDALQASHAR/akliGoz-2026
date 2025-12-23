# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response
# REMOVED: from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from authlib.integrations.flask_client import OAuth
import cv2
import numpy as np
import base64
import os
from datetime import datetime
import json
import pickle
from deepface import DeepFace
import sys
# Add parent directory to path to allow importing firebase_db (since it's in root)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import firebase_db # Custom Firebase Module

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# --- CONFIGURATION (ABSOLUTE PATHS) ---
current_dir = os.path.abspath(os.path.dirname(__file__))

# 2. Faces DB - Still needed for FILE storage
basedir = os.path.dirname(current_dir)
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'faces_db')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Firebase
if not firebase_db.init_firebase():
    print("WARNING: Firebase not connected! Check firebase_config.json")

# --- ADMIN CONFIGURATION ---
ADMIN_EMAILS = [
    'mmpj076@gmail.com',
    'moom@gamil.com'
]

oauth = OAuth(app)

# Google OAuth Configuration
google = oauth.register(
    name='google',
    client_id='YOUR_GOOGLE_CLIENT_ID',
    client_secret='YOUR_GOOGLE_CLIENT_SECRET',
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_kwargs={'scope': 'openid email profile'}
)

# Load OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Helper Wrappers (formerly db.Model)
class User:
    def __init__(self, data):
        self.id = data.get('id')
        self.email = data.get('email')
        self.password = data.get('password')
        self.name = data.get('name')
        self.google_id = data.get('google_id')

class Face:
    def __init__(self, data):
        self.id = data.get('id')
        self.user_id = data.get('user_id')
        self.name = data.get('name')
        self.image_path = data.get('image_path')
        self.encoding = data.get('encoding')
        self.created_at = data.get('created_at', datetime.now()) # Fallback

# No db.create_all() needed for Firestore

# Helper Functions
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def is_admin_user():
    """Check if current user is admin"""
    email = session.get('user_email')
    return email in ADMIN_EMAILS

def extract_face_features_deepface(image):
    """استخراج ميزات الوجه باستخدام DeepFace Facenet512 (512-dimensional embedding)"""
    try:
        # تحويل الصورة إلى تنسيق مؤقت
        temp_path = "temp_face.jpg"
        cv2.imwrite(temp_path, image)
        
        # استخراج embedding باستخدام Facenet512
        embedding_objs = DeepFace.represent(
            img_path=temp_path,
            model_name='Facenet512',
            enforce_detection=False,
            detector_backend='opencv'
        )
        
        # حذف الملف المؤقت
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if embedding_objs and len(embedding_objs) > 0:
            embedding = np.array(embedding_objs[0]['embedding'])
            print(f"Extracted Facenet512 embedding: shape={embedding.shape}")
            return embedding
        else:
            return None
            
    except Exception as e:
        print(f"Error extracting features: {e}")
        if os.path.exists("temp_face.jpg"):
            os.remove("temp_face.jpg")
        return None

def cosine_similarity(vec1, vec2):
    """حساب التشابه الجيبي بين vectorين (Cosine Similarity)"""
    if vec1 is None or vec2 is None:
        return 0.0
    
    try:
        vec1 = np.array(vec1).flatten()
        vec2 = np.array(vec2).flatten()
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    except Exception as e:
        print(f"Error in cosine_similarity: {e}")
        return 0.0

# Routes
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user_data = firebase_db.get_user_by_email(email)
        user = User(user_data) if user_data else None
        
        if user and user.password and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            session['user_email'] = user.email # Storing email for admin check
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error='Hatalı giriş bilgileri')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if firebase_db.get_user_by_email(email):
            return render_template('register.html', error='Bu e-posta adresi zaten kayıtlı')
        
        hashed_password = generate_password_hash(password)
        new_user_data = firebase_db.create_user(name, email, password_hash=hashed_password)
        new_user = User(new_user_data)
        
        session['user_id'] = new_user.id
        session['user_name'] = new_user.name
        session['user_email'] = new_user.email
        return redirect(url_for('dashboard'))
    
    return render_template('register.html')

@app.route('/login/google')
def google_login():
    redirect_uri = url_for('google_callback', _external=True)
    return google.authorize_redirect(redirect_uri)

@app.route('/login/google/callback')
def google_callback():
    try:
        token = google.authorize_access_token()
        user_info = token.get('userinfo')
        
        if user_info:
            user_data = firebase_db.get_user_by_google_id(user_info['sub'])
            
            if not user_data:
                # Create user if not exists
                if not firebase_db.get_user_by_email(user_info['email']):
                     user_data = firebase_db.create_user(
                        name=user_info.get('name', user_info['email']),
                        email=user_info['email'],
                        google_id=user_info['sub']
                    )
                else:
                    # Email exists but not linked to Google? 
                    # For simplicity, just fetch by email
                    user_data = firebase_db.get_user_by_email(user_info['email'])
            
            user = User(user_data)
            session['user_id'] = user.id
            session['user_name'] = user.name
            session['user_email'] = user.email
            return redirect(url_for('dashboard'))
    except Exception as e:
        print(f"Google login error: {e}")
    
    return redirect(url_for('login'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']
    # Fetch faces from Firestore and wrap in Face objects
    faces = [Face(f) for f in firebase_db.get_faces_by_user(user_id)]
    
    is_admin = is_admin_user()
    
    return render_template('dashboard.html', faces=faces, user_name=session.get('user_name'), is_admin=is_admin)

@app.route('/add_face', methods=['POST'])
@login_required
def add_face():
    if not is_admin_user():
        return jsonify({'success': False, 'error': 'Yetkisiz işlem: Sadece Admin fotoğraf ekleyebilir'})

    try:
        print("DEBUG: add_face called")
        name = request.form.get('name')
        image_data = request.form.get('image')
        
        if not name or not image_data:
            print("DEBUG: Missing name or image data")
            return jsonify({'success': False, 'error': 'Ad ve resim gerekli'})
        
        print(f"DEBUG: Processing image for {name}")
        
        # Decode base64 image
        try:
            image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"DEBUG: Image decode error: {e}")
            return jsonify({'success': False, 'error': 'Resim işlenemedi'})
            
        if img is None:
             print("DEBUG: img is None after decode")
             return jsonify({'success': False, 'error': 'Resim boş'})

        # Extract face features using DeepFace Facenet512
        print("DEBUG: Extracting Facenet512 embedding...")
        features = extract_face_features_deepface(img)
        if features is None:
            print("DEBUG: No face detected in image")
            return jsonify({'success': False, 'error': 'Resimde yüz bulunamadı - Lütfen kameraya daha yakın durun veya ışığı kontrol edin'})
        
        print("DEBUG: Face detected. Saving...")
        
        # Save image
        user_id = session['user_id']
        # استخدام اسم الشخص كاسم للملف
        safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
        filename = f"{safe_name}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        print(f"DEBUG: Saving file to {filepath}")
        cv2.imwrite(filepath, img)
        
        # حفظ embedding في ملف منفصل للنظارة
        embedding_file = os.path.join(app.config['UPLOAD_FOLDER'], f"{safe_name}_embedding.pkl")
        with open(embedding_file, 'wb') as f:
            pickle.dump(features, f)
        
        # Save to database (Firestore)
        encoding_bytes = pickle.dumps(features)
        
        new_face_data = firebase_db.add_face(
            user_id=user_id,
            name=name,
            image_path=filepath,
            encoding_bytes=encoding_bytes
        )
        new_face = Face(new_face_data) if new_face_data else None
        
        if not new_face:
             raise Exception("Failed to save to Firestore")
             
        # db.session.add(new_face) -> Logically handled by add_face
        # db.session.commit()
        print("DEBUG: Database commit successful")
        
        # Prepare response data
        print(f"DEBUG: Saved {name} to faces_db!")
        created_at = new_face.created_at.strftime('%Y-%m-%d %H:%M')
        
        return jsonify({
            'success': True, 
            'message': f'{name} başarıyla kaydedildi - النظارة تستطيع رؤيته الآن!',
            'face': {
                'id': new_face.id,
                'name': new_face.name,
                'image_url': url_for('view_face', filename=filename),
                'created_at': created_at
            }
        })
    
    except Exception as e:
        print(f"DEBUG: Critical Error in add_face: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/recognize_face', methods=['POST'])
@login_required
def recognize_face():
    try:
        image_data = request.form.get('image')
        user_id = session['user_id']
        
        if not image_data:
            return jsonify({'success': False, 'error': 'Resim gerekli'})
        
        # Decode image
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Extract face
        face_roi = extract_face_features(img)
        if face_roi is None:
            return jsonify({'success': True, 'name': None, 'message': 'Yüz bulunamadı'})
        
        # Get all faces for this user
        saved_faces = [Face(f) for f in firebase_db.get_faces_by_user(user_id)]
        
        if not saved_faces:
            return jsonify({'success': True, 'name': None, 'message': 'Kayıtlı yüz yok'})
        
        # Create LBPH recognizer
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Prepare training data
        faces_list = []
        labels_list = []
        names_dict = {}
        
        for idx, face in enumerate(saved_faces):
            if face.encoding:
                try:
                    face_img = pickle.loads(face.encoding)
                    # Ensure it's 2D image
                    if len(face_img.shape) == 1:
                        face_img = face_img.reshape(200, 200)
                    faces_list.append(face_img)
                    labels_list.append(idx)
                    names_dict[idx] = face.name
                except:
                    pass
        
        if len(faces_list) == 0:
            return jsonify({'success': True, 'name': None, 'message': 'Kayıtlı yüz yok'})
        
        # Train recognizer
        recognizer.train(faces_list, np.array(labels_list))
        
        # Predict
        label, confidence = recognizer.predict(face_roi)
        
        # Lower confidence = better match (distance metric)
        # Threshold: if confidence < 50, it's a good match
        if confidence < 70:
            name = names_dict.get(label, 'Bilinmeyen')
            return jsonify({
                'success': True,
                'name': name,
                'message': f'Merhaba {name}!',
                'confidence': float(confidence)
            })
        else:
            return jsonify({'success': True, 'name': None, 'message': 'Yüz tanınmadı'})
        
    except Exception as e:
        print(f"Recognition error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/view_face/<filename>')
@login_required
def view_face(filename):
    """عرض صورة من مجلد faces_db المشترك"""
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                image_data = f.read()
            return Response(image_data, mimetype='image/jpeg')
        else:
            return "Image not found", 404
    except Exception as e:
        print(f"Error serving image: {e}")
        return str(e), 500

@app.route('/delete_face/<int:face_id>', methods=['POST'])
@login_required
def delete_face(face_id):
    if not is_admin_user():
        return jsonify({'success': False, 'error': 'Yetkisiz işlem: Sadece Admin silebilir'})

    try:
        user_id = session['user_id']
        # Secure fetch: verify ownership
        user_faces = firebase_db.get_faces_by_user(user_id)
        face_data = next((f for f in user_faces if f['id'] == str(face_id) or f['id'] == face_id), None)
        
        if not face_data:
            return jsonify({'success': False, 'error': 'Yüz bulunamadı'})
            
        face = Face(face_data)
        
        # Delete image file from faces_db
        if face.image_path and os.path.exists(face.image_path):
            try:
                os.remove(face.image_path)
                print(f"Deleted image: {face.image_path}")
            except Exception as e:
                print(f"Error deleting image: {e}")
        
        # Delete embedding file (name_embedding.pkl)
        if face.image_path:
            # Extract filename without extension
            base_name = os.path.splitext(os.path.basename(face.image_path))[0]
            embedding_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{base_name}_embedding.pkl")
            if os.path.exists(embedding_path):
                try:
                    os.remove(embedding_path)
                    print(f"Deleted embedding: {embedding_path}")
                except Exception as e:
                    print(f"Error deleting embedding: {e}")
        
        # Delete from database
        firebase_db.delete_face(face_id)
        
        return jsonify({'success': True, 'message': 'Başarıyla silindi'})
    
    except Exception as e:
        print(f"Delete error: {e}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/edit_face/<int:face_id>', methods=['POST'])
@login_required
def edit_face(face_id):
    if not is_admin_user():
        return jsonify({'success': False, 'error': 'Yetkisiz işlem: Sadece Admin düzenleyebilir'})

    try:
        user_id = session['user_id']
        # Secure fetch
        user_faces = firebase_db.get_faces_by_user(user_id)
        face_data = next((f for f in user_faces if f['id'] == str(face_id) or f['id'] == face_id), None)
        
        if not face_data:
            return jsonify({'success': False, 'error': 'Yüz bulunamadı'})
            
        face = Face(face_data)
            
        new_name = request.form.get('name')
        if not new_name:
            return jsonify({'success': False, 'error': 'Yeni isim gerekli'})
        
        old_name = face.name
        
        # Rename files in faces_db if name changed
        if face.image_path and os.path.exists(face.image_path):
            try:
                # Get old file paths
                old_image_path = face.image_path
                old_base_name = os.path.splitext(os.path.basename(old_image_path))[0]
                old_embedding_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{old_base_name}_embedding.pkl")
                
                # Create new file names
                safe_new_name = "".join(c for c in new_name if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
                new_image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{safe_new_name}.jpg")
                new_embedding_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{safe_new_name}_embedding.pkl")
                
                # Rename image file
                if os.path.exists(old_image_path):
                    os.rename(old_image_path, new_image_path)
                    face.image_path = new_image_path
                    print(f"Renamed image: {old_image_path} -> {new_image_path}")
                
                # Rename embedding file
                if os.path.exists(old_embedding_path):
                     os.rename(old_embedding_path, new_embedding_path)
                     print(f"Renamed embedding: {old_embedding_path} -> {new_embedding_path}")
                     
            except Exception as e:
                print(f"Error renaming files: {e}")
                return jsonify({'success': False, 'error': f'Dosya yeniden adlandırılamadı: {str(e)}'})
        
        # Update name in database
        firebase_db.update_face_name(face_id, new_name)
        
        return jsonify({'success': True, 'message': 'İsim güncellendi'})
    
    except Exception as e:
        print(f"Edit error: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("="*60)
    print("Yuz Tanima Sistemi - Face Recognition System")
    print("="*60)
    print(f"Web sitesi mevcut: http://localhost:5000")
    print(f"Website available at: http://localhost:5000")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)
