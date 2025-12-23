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
import sqlite3
from ultralytics import YOLO
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

# --------------------------------------------------------------------------------
# ⚠️ THIS FILE IS SPECIALLY PREPARED FOR RASPBERRY PI 5 + AI KIT (HAILO-8L)
# ⚠️ DO NOT RUN ON WINDOWS. IT EXPECTS .HEF FILES
# --------------------------------------------------------------------------------

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Translations
TRANSLATION_DICT = {
    "person": "kişi", "cell phone": "telefon", "book": "kitap",
    "laptop": "bilgisayar", "mouse": "fare", "keyboard": "klavye",
    "chair": "sandalye", "bottle": "şişe", "cup": "bardak",
    "table": "masa", "pen": "kalem", "tv": "televizyon",
    "remote": "kumanda", "spoon": "kaşık", "fork": "çatal",
    "knife": "bıçak"
}

# Static Audio Cache
AUDIO_CACHE = {
    "scanning": "cache_scanning.mp3",


    "no_text": "cache_no_text.mp3",
    "no_money": "cache_no_money.mp3",
    "error": "cache_error.mp3",
    "too_short": "cache_too_short.mp3",
    "no_face": "cache_no_face.mp3"
}

class VoiceManager:
    def __init__(self):
        self.queue = queue.Queue()
        self.is_speaking = False
        self.audio_enabled = False
        try:
            pygame.mixer.quit()
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self.audio_enabled = True
        except Exception as e:
            print(f"Audio Init Failed: {e}")
        self._ensure_cache()
        threading.Thread(target=self._worker, daemon=True).start()

    def _ensure_cache(self):
        if not os.path.exists("audio_cache"):
            os.makedirs("audio_cache")
        messages = {
            "scanning": "Okuyorum...",


            "no_text": "Yazı göremedim.",
            "no_money": "Para tanıyamadım.",
            "error": "Bir hata oluştu.",
            "too_short": "Yazı anlaşılamadı.",
            "no_face": "Tanıdık kimse yok."
        }
        for key, text in messages.items():
            path = os.path.join("audio_cache", f"{key}.mp3")
            if not os.path.exists(path):
                try:
                    tts = gTTS(text=text, lang='tr', slow=False)
                    tts.save(path)
                except: pass
            AUDIO_CACHE[key] = path

    def speak(self, text, lang='tr', use_cache_key=None):
        if not text and not use_cache_key: return
        if use_cache_key and use_cache_key in AUDIO_CACHE:
            path = AUDIO_CACHE[use_cache_key]
            if os.path.exists(path):
                self.queue.put(("__FILE__", path))
                return
        self.queue.put((text, lang))

    def stop(self):
        """Stops current playback and clears queue"""
        try:
            with self.queue.mutex:
                self.queue.queue.clear()
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
            self.is_speaking = False
            print("🛑 Audio Stopped by User")
        except Exception as e:
            print(f"Error stopping audio: {e}")

    def _worker(self):
        while True:
            data, lang = self.queue.get()
            if data:
                self.is_speaking = True
                try:
                    if self.audio_enabled:
                        file_to_play = None
                        if data == "__FILE__":
                            file_to_play = lang
                        else:
                            filename = f"temp_speech_{int(time.time())}.mp3"
                            tts = gTTS(text=data, lang=lang, slow=False)
                            tts.save(filename)
                            file_to_play = filename
                        
                        if file_to_play and os.path.exists(file_to_play):
                            pygame.mixer.music.load(file_to_play)
                            pygame.mixer.music.set_volume(1.0)
                            pygame.mixer.music.play()
                            while pygame.mixer.music.get_busy():
                                time.sleep(0.1)
                            pygame.mixer.music.unload()
                            if file_to_play.startswith("temp_speech_"):
                                try: os.remove(file_to_play)
                                except: pass
                except Exception as e:
                    print(f"Sound Error: {e}")
                finally:
                    self.is_speaking = False
            self.queue.task_done()





class SmartGlassesAssistant:
    def __init__(self):
        print("\n🚀 Initializing Smart Glasses (HAILO AI EDITION)...")
        self.voice = VoiceManager()
        self.reader = easyocr.Reader(['tr', 'en'], gpu=False) 

        # -----------------------------------------------------------
        # PC / WINDOWS MODE (Standard PyTorch)
        # -----------------------------------------------------------
        print("2️⃣  Loading YOLO (Standard CPU/GPU)...")
        self.model = YOLO('yolov8n.pt') 
        print("   ✅ Loaded yolov8n.pt")



        # DeepFace (CPU)
        try: from deepface import DeepFace
        except: pass
        self.known_encodings = []
        self.known_names = []
        try: self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except: self.face_cascade = None
        self._load_faces()
        


        self.cap = None

    def _draw_text_utf8(self, img, text, pos, color=(0, 255, 0), font_size=20):
        # Convert to PIL (RGB)
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        try:
            # Arial is standard on Windows, supports Turkish
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        # Color: OpenCV BGR -> PIL RGB
        if len(color) == 3:
            rgb_color = (color[2], color[1], color[0])
        else:
            rgb_color = (0, 255, 0)

        draw.text(pos, text, font=font, fill=rgb_color)
        # Convert back to OpenCV (BGR)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def _load_faces(self):
        # ... Same DB logic ...
        db_path = os.path.join("web_face_recognition", "instance", "face_recognition.db")
        if not os.path.exists(db_path): return
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name, encoding FROM face")
            rows = cursor.fetchall()
            self.known_encodings = []
            self.known_names = []
            for name, encoding_blob in rows:
                if encoding_blob:
                    try:
                        self.known_encodings.append(pickle.loads(encoding_blob))
                        self.known_names.append(name)
                    except: pass
            conn.close()
        except: pass

    def cosine_similarity(self, vec1, vec2):
        try:
            vec1 = np.array(vec1).flatten()
            vec2 = np.array(vec2).flatten()
            return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        except: return 0.0

    def preprocess_for_ocr(self, frame):
        # 1. Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2. Rescale (Zoom x2)
        scale = 2
        width = int(gray.shape[1] * scale)
        height = int(gray.shape[0] * scale)
        resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
        
        # 3. Simple Denoise
        denoised = cv2.fastNlMeansDenoising(resized, None, 10, 7, 21)
        
        # Return grayscale denoised (Let EasyOCR handle thresholding)
        return denoised

    def describe_scene(self, frame, results, face_names):
        detected_objects = []
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) > 0.4: 
                    en = self.model.names[int(box.cls[0])]
                    detected_objects.append(TRANSLATION_DICT.get(en, en))
        msg_parts = []
        if face_names:
            u = list(set(face_names))
            if "Bilinmeyen" in u and len(u) > 1: u.remove("Bilinmeyen")
            msg_parts.append(f"{', '.join(u)} görüyorum.")
        if detected_objects:
            from collections import Counter
            c = Counter(detected_objects)
            obj_desc = [f"{v} {k}" for k, v in c.most_common(3)]
            msg_parts.append(f"Burada {', '.join(obj_desc)} var.")
        return " ".join(msg_parts) if msg_parts else "Hiçbir şey göremiyorum."





    def read_text(self, frame):
        self.voice.speak(None, use_cache_key="scanning")
        try:
            h, w = frame.shape[:2]
            roi = frame[int(h*0.2):int(h*0.8), int(w*0.1):int(w*0.9)]
            
            # Use simplified preprocessing (Grayscale + Zoom only)
            processed_roi = self.preprocess_for_ocr(roi)
            
            # EasyOCR with Paragraph Mode
            # x_ths=1.0 is standard, >1.0 merges more aggressively.
            results = self.reader.readtext(processed_roi, detail=0, paragraph=True, 
                                         mag_ratio=2, 
                                         text_threshold=0.5, 
                                         low_text=0.3, 
                                         x_ths=2.0, y_ths=0.5)
            
            if results:
                # Results is already a list of merged lines/paragraphs thanks to paragraph=True
                txt = " ".join(results).strip()
                
                # Cleanup: Remove excessive single-char garbage if any
                # But keep short words like "ve", "is", "at"
                if len(txt) < 3:
                     self.voice.speak(None, use_cache_key="too_short")
                     return

                print(f"📖 OCR Read: {txt}")
                
                # Dynamic Language Detection
                try:
                    # langdetect supports many languages. We only care about EN vs TR.
                    detected_lang = detect(txt)
                except:
                    detected_lang = 'tr' 
                
                # STRICT RULE: Unless it is clearly English, speak Turkish.
                # This fixes "bad pronunciation" when it accidentally thinks Turkish is something else.
                speech_lang = 'en' if detected_lang == 'en' else 'tr'
                
                print(f"🌍 Detected: {detected_lang} -> Speaking: {speech_lang}")
                
                self.voice.speak(txt, lang=speech_lang)
                
            else: self.voice.speak(None, use_cache_key="no_text")
        except Exception as e: 
            print(f"OCR Error: {e}")
            self.voice.speak(None, use_cache_key="error")

    def run(self):
        # HAILO OPTIMIZATION: 640x640 is usually preferred for YOLOv8
        # Using 0 for the default Laptop Camera
        print("📷 Attempting to open Laptop Camera (Index 0)...")
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, 640); self.cap.set(4, 480)
        
        print("\n🚀 RASPBERRY PI 5 AI SYSTEM READY!")
        print("CONFIRM: Using specific keys... F:Face")

        frame_count = 0
        current_faces = []

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Error: Could not read frame from camera. Exiting...")
                break
            display = frame.copy()
            frame_count += 1
            if frame_count % 300 == 0: self._load_faces()

            # YOLO (HAILO)
            if frame_count % 3 == 0:
                self.last_results = self.model(frame, verbose=False, conf=0.35)

            # Draw
            if hasattr(self, 'last_results'):
                for r in self.last_results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cls = int(box.cls[0])
                        # Assuming English model names
                        en = self.model.names[cls]
                        tr = TRANSLATION_DICT.get(en, en)
                        # Use PIL for Turkish characters
                        # cv2.putText(display, f"{tr}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        display = self._draw_text_utf8(display, f"{tr}", (x1, y1 - 25), (0, 255, 0), 20)

            # Face (DeepFace CPU)
            if frame_count % 5 == 0: 
                from deepface import DeepFace
                if self.face_cascade:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                    temp_faces = []
                    for (x, y, w, h) in faces:
                        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 255), 2)
                        try:
                            # Use explicit model name if needed, assuming CPU allows it
                            embed = DeepFace.represent(frame[y:y+h, x:x+w], model_name='Facenet512', enforce_detection=False)[0]['embedding']
                            match_name, match_score = "Bilinmeyen", -1
                            for idx, enc in enumerate(self.known_encodings):
                                s = self.cosine_similarity(embed, enc)
                                if s > match_score: match_score, match_name = s, self.known_names[idx]
                            if match_score > 0.4:
                                temp_faces.append(match_name)
                                # cv2.putText(display, f"{match_name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                                display = self._draw_text_utf8(display, f"{match_name}", (x, y - 30), (0, 255, 0), 22)
                        except: pass
                    current_faces = temp_faces

            cv2.imshow("Hailo Glasses", display)
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q')]: break
            elif key == ord(' '): 
                if hasattr(self, 'last_results'): self.voice.speak(self.describe_scene(frame, self.last_results, current_faces))
            elif key in [ord('r'), ord('R')]: 
                if self.voice.is_speaking:
                    self.voice.stop()
                else:
                    self.read_text(frame)


            elif key in [ord('f'), ord('F')]: 
                if current_faces: self.voice.speak(f"Bu {', '.join(current_faces)}")
                else: self.voice.speak("Tanıdık kimse yok.")

        self.cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    app = SmartGlassesAssistant()
    app.run()
