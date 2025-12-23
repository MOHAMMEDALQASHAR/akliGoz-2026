from ultralytics import YOLO

def check_classes(model_path):
    print(f"--- Checking {model_path} ---")
    try:
        model = YOLO(model_path)
        names = model.names
        print(f"Total Classes: {len(names)}")
        
        fruits = ["apple", "banana", "orange", "mango", "strawberry"]
        found = []
        for id, name in names.items():
            if any(f in name.lower() for f in fruits):
                print(f"Found: {id}: {name}")
                found.append(name)
        
        if not found:
            print("No requested fruits found.")
    except Exception as e:
        print(f"Error: {e}")

check_classes('yolov8n.pt')
check_classes('yolov8n-cls.pt')
