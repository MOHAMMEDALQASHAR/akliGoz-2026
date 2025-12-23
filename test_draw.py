import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _draw_text_utf8(img, text, pos, color=(0, 255, 0), font_size=20):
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
        res = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return res
    except Exception as e:
        print(f"PIL Error: {e}")
        return img

# Init
w = 640
h = 480
footer_height = 40
footer = np.zeros((footer_height, w, 3), dtype=np.uint8)

print(f"Original footer shape: {footer.shape}")

overlay_text = "R:Oku C:Para F:Yüz M:Meyve Space:Tara"
# Simulate the call
footer_new = _draw_text_utf8(footer, overlay_text, (20, 10), (255, 255, 255), 18)

print(f"New footer shape: {footer_new.shape}")

if footer.shape != footer_new.shape:
    print("SHAPE MISMATCH DETECTED!")
else:
    print("Shapes match.")
