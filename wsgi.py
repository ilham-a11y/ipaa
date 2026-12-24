# Entrypoint untuk Vercel (dan server WSGI lain).
from app import create_app

app = create_app()
