from web_face_recognition.app import app, db, User

with app.app_context():
    users = User.query.all()
    print("-" * 30)
    for u in users:
        print(f"User: {u.name} | Email: {u.email}")
    print("-" * 30)
