import firebase_admin
from firebase_admin import credentials, firestore
import os
import pickle
import numpy as np

# Singleton to ensure we only init once
_db = None

def init_firebase():
    global _db
    if _db is not None:
        return _db
    
    try:
        # Check current directory for config or parent
        config_path = 'firebase_config.json'
        if not os.path.exists(config_path):
             # Try going down levels if running from subfolder?
             # But usually we run from root.
             pass
        
        if not os.path.exists(config_path):
            print(f"❌ firebase_config.json not found at {os.path.abspath(config_path)}")
            return None

        cred = credentials.Certificate(config_path)
        
        try:
             firebase_admin.get_app()
        except ValueError:
             firebase_admin.initialize_app(cred)
        
        _db = firestore.client()
        print("[SUCCESS] Firebase Firestore Connected!")
        return _db
    except Exception as e:
        print(f"[ERROR] Firebase Init Error: {e}")
        return None

def get_db():
    if _db is None:
        return init_firebase()
    return _db

# --- User Operations ---
def get_user_by_email(email):
    db = get_db()
    if not db: return None
    users_ref = db.collection('users')
    query = users_ref.where('email', '==', email).stream()
    for doc in query:
        u = doc.to_dict()
        u['id'] = doc.id
        return u
    return None

def get_user_by_google_id(google_id):
    db = get_db()
    if not db: return None
    users_ref = db.collection('users')
    query = users_ref.where('google_id', '==', google_id).stream()
    for doc in query:
         u = doc.to_dict()
         u['id'] = doc.id
         return u
    return None

def create_user(name, email, password_hash=None, google_id=None):
    db = get_db()
    if not db: return None
    
    new_user = {
        'name': name,
        'email': email,
        'password': password_hash,
        'google_id': google_id,
        'created_at': firestore.SERVER_TIMESTAMP
    }
    update_time, ref = db.collection('users').add(new_user)
    new_user['id'] = ref.id
    return new_user

# --- Face Operations ---
def get_faces_by_user(user_id):
    db = get_db()
    if not db: return []
    faces_ref = db.collection('faces')
    query = faces_ref.where('user_id', '==', user_id).stream()
    faces = []
    for doc in query:
        f = doc.to_dict()
        f['id'] = doc.id
        # Convert blob back if needed? 
        # App expects object with attributes.
        faces.append(f)
    return faces

def get_all_faces():
    """Used by Smart Glasses to load EVERYTHING"""
    db = get_db()
    if not db: return []
    faces = []
    docs = db.collection('faces').stream()
    for doc in docs:
        f = doc.to_dict()
        faces.append(f)
    return faces

def add_face(user_id, name, image_path, encoding_bytes):
    db = get_db()
    if not db: return None
    
    new_face = {
        'user_id': user_id,
        'name': name,
        'image_path': image_path,
        'encoding': encoding_bytes, # Store bytes directly
        'created_at': firestore.SERVER_TIMESTAMP
    }
    update_time, ref = db.collection('faces').add(new_face)
    new_face['id'] = ref.id
    return new_face

def delete_face(face_id):
    db = get_db()
    if not db: return False
    db.collection('faces').document(face_id).delete()
    return True

def update_face_name(face_id, new_name):
    db = get_db()
    if not db: return False
    db.collection('faces').document(face_id).update({'name': new_name})
    return True
