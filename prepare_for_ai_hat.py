from ultralytics import YOLO
import os

def export_models():
    print("🚀 Starting Model Export to ONNX...")
    print("   (This format is required before converting to AI Hat/Hailo)")

   
    print("\n📦 Exporting YOLOv8n (Objects)...")
    try:
        model = YOLO('yolov8n.pt')
      
        path = model.export(format='onnx', imgsz=640, opset=12) 
        print(f"✅ Export Success: {path}")
    except Exception as e:
        print(f"❌ Error exporting YOLOv8n: {e}")





if __name__ == '__main__':
    export_models()
