# app/__init__.py
import logging
import os

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

db            = SQLAlchemy()
login_manager = LoginManager()

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_app():
    # Aset statis ada di public/static: di Vercel dilayani CDN,
    # di laptop dilayani Flask dari folder yang sama.
    app = Flask(
        __name__,
        template_folder='templates',
        static_folder=os.path.join(_ROOT, 'public', 'static'),
        static_url_path='/static',
    )
    app.config.from_object('config.Config')

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view    = 'admin.login'
    login_manager.login_message = 'Silakan login terlebih dahulu.'

    # Register blueprint
    from app.routes.main  import main_bp
    from app.routes.admin import admin_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(admin_bp, url_prefix='/admin')

    _daftarkan_pemeriksaan(app)
    return app


def siapkan_database(app):
    """Buat tabel yang belum ada, lalu admin pertama dari env bila tabel admin kosong."""
    from app.models import Admin

    db.create_all()

    username = app.config['ADMIN_USERNAME']
    password = app.config['ADMIN_PASSWORD']
    if username and password and Admin.query.first() is None:
        admin = Admin(username=username)
        admin.set_password(password)
        db.session.add(admin)
        try:
            db.session.commit()
        except IntegrityError:      # instance lain sudah lebih dulu membuatnya
            db.session.rollback()


def _daftarkan_pemeriksaan(app):
    siap = {'db': False}

    @app.before_request
    def _pastikan_siap():
        # Database disiapkan pada request pertama, bukan saat import, supaya
        # database yang sedang mati tidak membuat seluruh aplikasi gagal start.
        if siap['db'] or request.endpoint == 'static':
            return None
        if app.config['KONFIGURASI_KURANG']:
            return _halaman_belum_siap(kurang=app.config['KONFIGURASI_KURANG'])
        # Dicoba dua kali: bila dua instance start bersamaan, salah satunya bisa
        # gagal membuat tabel karena sudah dibuat yang lain.
        for _ in range(2):
            try:
                siapkan_database(app)
                siap['db'] = True
                return None
            except SQLAlchemyError as e:
                db.session.rollback()
                logging.error('[startup] Database belum bisa dipakai: %s', e)
        return _halaman_belum_siap(kurang=[])

    @app.errorhandler(413)
    def _terlalu_besar(_):
        flash(f"File terlalu besar. Maksimal {app.config['MAX_UPLOAD_MB']} MB.", 'danger')
        return redirect(url_for('admin.kelola'))


def _halaman_belum_siap(kurang):
    if '/api/' in request.path:
        return jsonify({'error': 'Server belum siap. Hubungi admin.'}), 503
    return render_template('belum_siap.html', kurang=kurang), 503
