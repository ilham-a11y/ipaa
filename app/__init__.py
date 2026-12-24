# app/__init__.py
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
import os

db           = SQLAlchemy()
login_manager = LoginManager()


def create_app():
    app = Flask(__name__, template_folder='templates', static_folder='static')
    app.config.from_object('config.Config')

    # Pastikan folder upload & model ada
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['MODEL_FOLDER'],  exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view    = 'admin.login'
    login_manager.login_message = 'Silakan login terlebih dahulu.'

    # Register blueprint
    from app.routes.main  import main_bp
    from app.routes.admin import admin_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(admin_bp, url_prefix='/admin')

    # Buat tabel jika belum ada
    with app.app_context():
        db.create_all()

    return app