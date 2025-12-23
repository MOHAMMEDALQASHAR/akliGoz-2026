import cv2
import pickle
import os
import threading
import numpy as np
import easyocr
import time
import queue
import re
import pygame
import firebase_db
from ultralytics import YOLO
from gtts import gTTS
from deepface import DeepFace  # Keeping disabled for RPi speed, unless needed
from PIL import Image, ImageDraw, ImageFont

# --- Configuration ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Translations
TRANSLATION_DICT = {
    "person": "kişi", "cell phone": "telefon", "book": "kitap",
    "laptop": "bilgisayar", "mouse": "fare", "keyboard": "klavye",
    "chair": "sandalye", "bottle": "şişe", "cup": "bardak",
    "table": "masa", "pen": "kalem", "tv": "televizyon",
    "remote": "kumanda", "spoon": "kaşık", "fork": "çatal",
    "knife": "bıçak",
    "apple": "Elma", "banana": "Muz", "orange": "Portakal", 
    "broccoli": "Brokoli", "carrot": "Havuç"
}

# Static Audio Cache
AUDIO_CACHE = {
    "scanning": "cache_scanning.mp3",
    "currency_scan": "cache_currency_scan.mp3",
    "fruit_scan": "cache_fruit_scan.mp3",
    "no_text": "cache_no_text.mp3",
    "no_money": "cache_no_money.mp3",
    "error": "cache_error.mp3",
    "too_short": "cache_too_short.mp3",
    "no_face": "cache_no_face.mp3"
}

class VoiceManager:
    """
    Handles text-to-speech with caching for static messages to improve speed.
    """
    def __init__(self):
        self.queue = queue.Queue()
        self.is_speaking = False
        self.audio_enabled = False
        try:
            # Initialize pygame mixer with specific settings for better compatibility
            pygame.mixer.quit()  # Ensure clean state
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self.audio_enabled = True
            print("Audio System: ENABLED")
        except Exception as e:
            print(f"Audio Init Failed: {e}")
            print("Warning: Audio will not work!")
        self._ensure_cache()
        threading.Thread(target=self._worker, daemon=True).start()

    def _ensure_cache(self):
        """Pre-generates common audio files to avoid network lag."""
        if not os.path.exists("audio_cache"):
            os.makedirs("audio_cache")
        
        messages = {
            "scanning": "Okuyorum...",
            "currency_scan": "Parayı kontrol ediyorum...",
            "fruit_scan": "Meyve ve sebze aranıyor...",
            "no_text": "Yazı göremedim.",
            "no_money": "Para tanıyamadım.",
            "error": "Bir hata oluştu.",
            "too_short": "Yazı anlaşılamadı.",
            "no_face": "Tanıdık kimse yok."
        }
        
        print("🔊 Checking audio cache...")
        for key, text in messages.items():
            path = os.path.join("audio_cache", f"{key}.mp3")
            if not os.path.exists(path):
                print(f"   Generating: {key}...")
                try:
                    tts = gTTS(text=text, lang='tr', slow=False)
                    tts.save(path)
                except Exception as e:
                    print(f"   ⚠️ Could not cache {key}: {e}")
            AUDIO_CACHE[key] = path

    def speak(self, text, lang='tr', use_cache_key=None):
        """Adds text to the speech queue. Priority to cached files."""
        if not text and not use_cache_key:
            return
        
        # If it's a static message, prioritize it
        if use_cache_key and use_cache_key in AUDIO_CACHE:
            path = AUDIO_CACHE[use_cache_key]
            if os.path.exists(path):
                print(f"🗣️  Playing Cached: {use_cache_key}")
                self.queue.put(("__FILE__", path))
                return

        print(f"🗣️  Queueing: {text}")
        self.queue.put((text, lang))

    def _worker(self):
        while True:
            data, lang = self.queue.get()
            if data:
                self.is_speaking = True
                try:
                    if not self.audio_enabled:
                        print("Audio disabled - skipping playback")
                        self.queue.task_done()
                        continue
                        
                    file_to_play = None
                    if data == "__FILE__":
                        # Play existing file
                        file_to_play = lang
                        print(f"Playing cached audio: {file_to_play}")
                    else:
                        # Generate new file
                        filename = f"temp_speech_{int(time.time())}.mp3"
                        print(f"Generating speech: {data[:50]}...")
                        tts = gTTS(text=data, lang=lang, slow=False)
                        tts.save(filename)
                        file_to_play = filename
                        print(f"Speech saved to: {filename}")
                    
                    if file_to_play and os.path.exists(file_to_play):
                        print(f"Loading audio file: {file_to_play}")
                        pygame.mixer.music.load(file_to_play)
                        pygame.mixer.music.set_volume(1.0)  # Ensure volume is at max
                        print("Playing audio...")
                        pygame.mixer.music.play()
                        
                        # Wait for playback to complete
                        while pygame.mixer.music.get_busy():
                            time.sleep(0.1)
                        
                        pygame.mixer.music.unload() # Unlock file
                        print("Audio playback completed")
                        
                        # Cleanup temp files
                        if file_to_play.startswith("temp_speech_"):
                            try:
                                os.remove(file_to_play)
                            except:
                                pass
                    else:
                        print(f"ERROR: Audio file not found: {file_to_play}")
                except Exception as e:
                    print(f"Sound Error: {e}")
                    import traceback
                    traceback.print_exc()
                finally:
                    self.is_speaking = False
            self.queue.task_done()





class SmartGlassesAssistant:
    def __init__(self):
        print("\n🚀 Initializing Smart Glasses System (DeepFace + YOLOv8 Nano)...")
        
        self.voice = VoiceManager()
        
        print("1️⃣  Loading OCR (Reader - Turkish Optimized)...")
        # Put 'tr' first for priority
        self.reader = easyocr.Reader(['tr', 'en'], gpu=False) 

        print("2️⃣  Loading YOLO (Nano for RPi 5 Speed)...")
        # SWITCHED TO NANO FOR RASPBERRY PI 5
        self.model = YOLO('yolov8n.pt') 

        print("3️⃣  Loading Currency Model (lira_model_nano)...")
        self.currency_model = None
        currency_path = "lira_model_nano/weights/best.pt"
        if os.path.exists(currency_path):
            try:
                self.currency_model = YOLO(currency_path)
                print(f"   ✅ Currency Model Loaded: {currency_path}")
            except Exception as e:
                print(f"   ❌ Error loading currency model: {e}")
        else:
            print(f"   ⚠️ Currency model not found at: {currency_path}")

        print("3️⃣  Loading Known Faces (DeepFace Facenet512)...")
        # DeepFace Import inside try/except in case of heavy load
        try:
             from deepface import DeepFace
        except:
             print("⚠️ DeepFace module import issue.")
        
        self.known_encodings = []
        self.known_names = []
        
        # Load Haar Cascade for fast detection
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except:
             print("⚠️ Warning: Could not load Haar Cascade.")
             self.face_cascade = None

        self._load_faces()
        




        self.cap = None
        self.last_announced = {}

    def _draw_text_utf8(self, img, text, pos, color=(0, 255, 0), font_size=20):
        """
        Draws UTF-8 text (Turkish) using PIL, then converts back to OpenCV.
        """
        try:
            # Convert to PIL
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            # Load font - simpler logic
            try:
                # Windows usually has arial.ttf
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                font = ImageFont.load_default()
            
            x, y = pos
            draw.text((x, y), text, font=font, fill=color[::-1]) # RGB switch for fill
            
            # Back to OpenCV
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"PIL Error: {e}")
            return img

    def _load_faces(self):
        """
        Loads Face Embeddings directly from Firebase Firestore.
        This ensures 100% synchronization with the web interface.
        """
        print("   📂 Loading faces from Firebase...")
        
        try:
            # Initialize Firebase if not already done (though get_all_faces handles it)
            # Fetch all faces from Firestore
            all_faces = firebase_db.get_all_faces()
            
            self.known_encodings = []
            self.known_names = []
            count = 0
            
            for face_data in all_faces:
                name = face_data.get('name', 'Unknown')
                encoding_blob = face_data.get('encoding')
                
                if encoding_blob:
                    try:
                        # Load embedding from binary blob (pickle bytes)
                        embedding = pickle.loads(encoding_blob)
                        self.known_encodings.append(embedding)
                        self.known_names.append(name)
                        print(f"      👤 Loaded (Firebase): {name}")
                        count += 1
                    except Exception as e:
                        print(f"      ❌ Error parsing embedding for {name}: {e}")
            
            print(f"      ✅ Total Firebase Faces: {count}")
            
        except Exception as e:
            print(f"      ❌ Firebase connection error: {e}")

    def cosine_similarity(self, vec1, vec2):
        """Calculates Cosine Similarity between two vectors"""
        try:
            vec1 = np.array(vec1).flatten()
            vec2 = np.array(vec2).flatten()
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except:
            return 0.0

    def detect_language(self, text):
        """
        Simple heuristic to detect Turkish vs English.
        """
        tr_chars = "ğüşıöçĞÜŞİÖÇ"
        for char in tr_chars:
            if char in text:
                return 'tr'
        return 'en'

    def preprocess_for_ocr(self, frame):
        """
        Enhances image for better text recognition.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Removed sharpening to prevent character fragmentation
        return gray

    def describe_scene(self, frame, results, face_names):
        """
        Generates a verbal description of the scene.
        """
        detected_objects = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf > 0.4: 
                    en_name = self.model.names[cls_id]
                    tr_name = TRANSLATION_DICT.get(en_name, en_name)
                    detected_objects.append(tr_name)

        msg_parts = []
        if face_names:
            unique_faces = list(set(face_names))
            if "Bilinmeyen" in unique_faces and len(unique_faces) > 1:
                unique_faces.remove("Bilinmeyen")
            msg_parts.append(f"{', '.join(unique_faces)} görüyorum.")

        if detected_objects:
            from collections import Counter
            counts = Counter(detected_objects)
            obj_desc = []
            for name, count in counts.most_common(3):
                obj_desc.append(f"{count} {name}")
            msg_parts.append(f"Burada {', '.join(obj_desc)} var.")

        if not msg_parts:
            return "Hiçbir şey göremiyorum."
        return " ".join(msg_parts)
    




    def identify_currency(self, frame):
        """
        Analyzes frame for Turkish Banknotes using lira_model_nano.
        Implements 'Digital Zoom' (Center Crop) to detect distant money.
        """
        self.voice.speak(None, use_cache_key="currency_scan")
        
        if self.currency_model:
            print("💰 Scanning for Currency (Zoom & Standard)...")
            
            # Helper to process results
            def parse_result(results):
                if results and len(results) > 0:
                    r = results[0]
                    # CLASSIFICATION Logic
                    if hasattr(r, 'probs') and r.probs is not None:
                         top1_idx = r.probs.top1
                         conf_score = r.probs.top1conf.item()
                         return r.names[top1_idx], conf_score
                    # DETECTION Logic
                    elif hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
                        b_conf = 0.0
                        b_name = ""
                        for box in r.boxes:
                            c = float(box.conf[0])
                            if c > b_conf:
                                b_conf = c
                                b_name = r.names[int(box.cls[0])]
                        return b_name, b_conf
                return None, 0.0

            try:
                # TTA (Test Time Augmentation) - Voting System
                # We will predict on multiple variations of the image to ensure consistency.
                # This balances "Fluency" (Lower thresholds) with "Accuracy" (Consensus).
                
                votes = []
                
                # Helper to get prediction
                def get_pred(img, source_name):
                    res = self.currency_model.predict(img, verbose=False, conf=0.55)
                    if res and len(res) > 0:
                        r = res[0]
                        # Classification
                        if hasattr(r, 'probs') and r.probs is not None:
                             return r.names[r.probs.top1], r.probs.top1conf.item()
                        # Detection
                        elif hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
                            b_conf = 0.0
                            b_name = ""
                            for box in r.boxes:
                                c = float(box.conf[0])
                                if c > b_conf:
                                    b_conf = c
                                    b_name = r.names[int(box.cls[0])]
                            return b_name, b_conf
                    return None, 0.0

                # 1. Full Frame
                votes.append(get_pred(frame, "Full"))
                
                # 2. Zoomed Frame
                h, w = frame.shape[:2]
                cy, cx = h // 2, w // 2
                zh, zw = int(h * 0.5), int(w * 0.5)
                zoomed = frame[max(0, cy-zh//2):min(h, cy+zh//2), max(0, cx-zw//2):min(w, cx+zw//2)]
                votes.append(get_pred(zoomed, "Zoom"))
                
                # 3. Flipped Frame (Mirror Check) - Filters directional noise
                votes.append(get_pred(cv2.flip(frame, 1), "Flip"))
                
                # Count Votes
                counts = {}
                best_conf_sum = {}
                
                print("   📊 TTA Analysis:")
                for name, conf in votes:
                    if name:
                        print(f"      - {name} ({conf:.2f})")
                        counts[name] = counts.get(name, 0) + 1
                        best_conf_sum[name] = best_conf_sum.get(name, 0.0) + conf
                
                # Winner Logic
                winner = None
                max_votes = 0
                
                for name, count in counts.items():
                    if count > max_votes:
                        max_votes = count
                        winner = name
                
                # Thresholds for decision
                # If we have 2 or more votes for the same currency, it's very reliable.
                # Or if we have 1 vote but with VERY high confidence (>0.85).
                
                final_decision = None
                
                if winner:
                    avg_conf = best_conf_sum[winner] / max_votes
                    
                    if max_votes >= 2:
                        # 2+ sources agree -> High Confidence Result
                        final_decision = winner
                    elif max_votes == 1 and avg_conf > 0.85:
                        # Only 1 source, but super sure -> Accept
                        final_decision = winner
                
                if final_decision:
                     msg = f"{final_decision} Türk Lirası"
                     print(f"💰 CONSENSUS: {msg} (Votes: {max_votes})")
                     self.voice.speak(msg)
                     return
                else:
                    print("   ⚠️ Ambiguous result (No consensus)")

            except Exception as e:
                print(f"Currency Error: {e}")

        self.voice.speak(None, use_cache_key="no_money")

    def identify_fruit_veg(self, frame):
        """
        Scans ONLY for Fruits and Vegetables using standard YOLO model.
        Classes: 46-55 (Banana, Apple, Sandwich, Orange, Broccoli, Carrot...)
        """
        self.voice.speak(None, use_cache_key="fruit_scan")
        print("🍎 Scanning for Fruits/Veg...")

        try:
             # Use lower confidence to find fruits
            results = self.model(frame, verbose=False, conf=0.35)
            
            found_fruits = []
            
            # IDs for Fruit/Veg in COCO (approx checking names is safer)
            target_fruits = ["apple", "banana", "orange", "broccoli", "carrot"]
            
            if results:
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        en_name = self.model.names[cls_id]
                        
                        if en_name in target_fruits and conf > 0.4:
                            tr_name = TRANSLATION_DICT.get(en_name, en_name)
                            found_fruits.append(f"{tr_name}")

            if found_fruits:
                 # Remove duplicates and speak
                 unique = list(set(found_fruits))
                 msg = f"Bu {', '.join(unique)}"
                 print(f"🍎 Found: {msg}")
                 self.voice.speak(msg)
            else:
                 self.voice.speak("Meyve göremedim.")

        except Exception as e:
            print(f"Fruit Error: {e}")

    def read_text(self, frame):
        """
        Reads text from the center of the frame (Faster & More Accurate).
        """
        self.voice.speak(None, use_cache_key="scanning")
        print("📖 Scanning text (Center Zone)...")
        
        try:
            h, w = frame.shape[:2]
            start_x, start_y = int(w * 0.2), int(h * 0.3)
            end_x, end_y = int(w * 0.8), int(h * 0.7)
            
            roi = frame[start_y:end_y, start_x:end_x]
            processed_roi = self.preprocess_for_ocr(roi)
            # x_ths=2.0 helps merge words horizontally
            # mag_ratio=1.5 enlarges text for better recognition
            results = self.reader.readtext(processed_roi, detail=0, paragraph=True, x_ths=2.0, mag_ratio=1.5)
            
            if results:
                full_text = " ".join(results)
                
                full_text = full_text.title() 

                if re.search(r'[a-zA-ZğüşıöçĞÜŞİÖÇ]', full_text):
                    print(f"📜 READ: {full_text}")
                    # FORCE TURKISH as requested
                    self.voice.speak(f"{full_text}", lang='tr')
                else:
                    self.voice.speak(None, use_cache_key="too_short")
            else:
                self.voice.speak(None, use_cache_key="no_text")

        except Exception as e:
            print(f"❌ OCR Error: {e}")
            self.voice.speak(None, use_cache_key="error")

    def run(self):
        print("\n🚀 SYSTEM READY! (Resilient Mode)")
        print("👉 Press 'Space' to describe scene.")
        print("👉 Press 'r' to read text.")
        print("👉 Press 'c' to scan CURRENCY.")
        print("👉 Press 'f' to identify FACES (New!).")
        print("👉 Press 'q' to quit.\n")

        self.cap = None
        frame_count = 0
        current_faces = []

        while True:
            # --- Camera Reconnection Logic ---
            if self.cap is None or not self.cap.isOpened():
                try:
                    # Try to open camera
                    self.cap = cv2.VideoCapture(0)
                    if self.cap.isOpened():
                        self.cap.set(3, 640)
                        self.cap.set(4, 480)
                        print("✅ Camera Connected!")
                    else:
                        print("⚠️ Camera not found. Retrying in 1s...")
                        time.sleep(1)
                        continue
                except Exception as e:
                    print(f"❌ Camera Error: {e}")
                    time.sleep(1)
                    continue

            try:
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠️ Frame lost. Reconnecting...")
                    self.cap.release()
                    self.cap = None
                    time.sleep(0.5)
                    continue
            except Exception as e:
                print(f"❌ Read Error: {e}")
                self.cap = None
                continue
            
            display_frame = frame.copy()
            h, w = display_frame.shape[:2]

            frame_count += 1

            # --- Reload Faces Periodically (Every 300 frames ~ 10-15 sec) ---
            if frame_count % 300 == 0:
                print("🔄 Syncing with Database...")
                self._load_faces()
            
            # --- Object Detection ---
            if frame_count % 3 == 0:
                # OPTIMIZATION: Use imgsz=320 for speed if needed, or keeping it default 640
                results = self.model(frame, verbose=False, conf=0.35)
                self.last_results = results
            
            # Custom Drawing for Turkish Labels
            if hasattr(self, 'last_results'):
                # Draw boxes manually
                for r in self.last_results:
                    for box in r.boxes:
                        # Bounding Box
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Label
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        en_name = self.model.names[cls_id]
                        tr_name = TRANSLATION_DICT.get(en_name, en_name) # Fallback to English if not found
                        
                        label = f"{tr_name} {conf:.2f}"
                        # Text Background
                        (w_text, h_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(display_frame, (x1, y1 - 20), (x1 + w_text, y1), (0, 255, 0), -1)
                        # UTF-8 Support for Turkish Labels
                        display_frame = self._draw_text_utf8(display_frame, label, (x1, y1 - 20), (0, 0, 0), 16)

            # --- Face Recognition (DeepFace Facenet512) ---
            # Run every 5 frames to balance speed
            if frame_count % 5 == 0:
                # Import DeepFace here to allow lazy loading
                from deepface import DeepFace

                if self.face_cascade and len(self.known_names) > 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    # Detect faces using Haar Cascade (Fast)
                    faces_detected = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                    
                    current_faces_temp = [] # Temp list to avoid flickering empty
                    found_faces_list = []   # Temp list for drawing coords
                    
                    found_face = False
                    for (x, y, w, h) in faces_detected:
                        found_face = True
                        # Draw bounding box for every detected face
                        # Start with Unknown color
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                        
                        try:
                            # 1. Crop Face
                            face_roi = frame[y:y+h, x:x+w]
                            if face_roi.size == 0: continue
                            
                            # 2. Get Embedding (Facenet512)
                            # enforce_detection=False because we already cropped the face
                            embedding_objs = DeepFace.represent(
                                img_path=face_roi,
                                model_name='Facenet512',
                                enforce_detection=False,
                                detector_backend='opencv'
                            )
                            
                            if embedding_objs and len(embedding_objs) > 0:
                                current_embedding = embedding_objs[0]['embedding']
                                
                                # 3. Compare with known faces using Cosine Similarity
                                best_match_score = -1.0
                                best_match_name = "Bilinmeyen"
                                
                                for idx, known_enc in enumerate(self.known_encodings):
                                    score = self.cosine_similarity(current_embedding, known_enc)
                                    if score > best_match_score:
                                        best_match_score = score
                                        best_match_name = self.known_names[idx]
                                
                                # 4. Threshold (Around 0.4 for Facenet512 usually, but Cosine is usually higher is better)
                                # DeepFace cosine distance is usually (1 - cosine_similarity).
                                # But here we calculated explicit cosine similarity (-1 to 1).
                                # Good match is usually > 0.4 or 0.5 depending on the model.
                                # Let's try 0.4
                                if best_match_score > 0.4:
                                    # print(f"Face Match: {best_match_name} ({best_match_score:.2f})")
                                    # Store result for persistent drawing
                                    current_faces_temp.append(best_match_name)
                                    # Store (x, y, w, h, name, score)
                                    found_faces_list.append((x, y, w, h, best_match_name, best_match_score))
                                    
                        except Exception as e:
                            pass
                    
                    if found_face:
                         current_faces = current_faces_temp
                         self.last_faces = found_faces_list # Update persistent list

            # --- Draw Persisted Faces (Every Frame) ---
            if hasattr(self, 'last_faces'):
                for (x, y, w, h, name, score) in self.last_faces:
                     # Draw bounding box
                     cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                     # Draw Name Label
                     label = f"{name} ({score:.2f})"
                     display_frame = self._draw_text_utf8(display_frame, label, (x, y-25), (0, 255, 0), 18)



            # --- Draw Reading/Currency/Color Zone ---
            # Center of the screen
            start_x, start_y = int(w * 0.2), int(h * 0.3)
            end_x, end_y = int(w * 0.8), int(h * 0.7)
            # Blue Box Removed
            

            
            # --- Footer for Instructions (Fixed Bottom Bar) ---
            # Create a black strip at the bottom
            # --- Footer for Instructions (Fixed Bottom Bar) ---
            # Create a black strip at the bottom
            footer_height = 40
            # Ensure width matches the CURRENT display_frame width exactly
            current_h, current_w = display_frame.shape[:2]
            footer = np.zeros((footer_height, current_w, 3), dtype=np.uint8)
            
            overlay_text = "R:Oku C:Para F:Yüz M:Meyve Space:Tara"
            # Smaller font (14) and white text
            footer = self._draw_text_utf8(footer, overlay_text, (10, 10), (255, 255, 255), 14)
            
            # Combine Frame + Footer
            # No need for resize check if we use current_w
            final_display = np.vstack((display_frame, footer))

            cv2.imshow("Smart Glasses Pro", final_display)

            key = cv2.waitKey(1) & 0xFF
            
            # Case Insensitive Checks
            if key in [ord('q'), ord('Q')]:
                break
            elif key == ord(' '): # Describe (Space)
                if hasattr(self, 'last_results'):
                    desc = self.describe_scene(frame, self.last_results, current_faces)
                    print(f"🤖 AI: {desc}")
                    self.voice.speak(desc)
            elif key in [ord('r'), ord('R')]: # Read
                self.read_text(frame)
            elif key in [ord('c'), ord('C')]: # Currency
                self.identify_currency(frame)
            elif key in [ord('m'), ord('M')]: # Fruit/Veg
                self.identify_fruit_veg(frame)



            elif key in [ord('f'), ord('F')]: # Face Identity (Manual)
                print("👤 Manual Face Check...")
                if current_faces:
                    names = ", ".join(current_faces)
                    self.voice.speak(f"Bu {names}")
                else:
                    self.voice.speak("Tanıdık kimse yok.")

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = SmartGlassesAssistant()
    app.run()
