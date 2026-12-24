"""
Jalankan sekali untuk membuat akun admin pertama:
    python create_admin.py
"""
from wsgi import app
from app import db, siapkan_database
from app.models import Admin

with app.app_context():
    siapkan_database(app)
    username = input('Username admin: ').strip()
    password = input('Password admin: ').strip()

    if Admin.query.filter_by(username=username).first():
        print(f'Username "{username}" sudah ada.')
    else:
        admin = Admin(username=username)
        admin.set_password(password)
        db.session.add(admin)
        db.session.commit()
        print(f'Akun admin "{username}" berhasil dibuat!')
