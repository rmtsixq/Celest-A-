from toi_web_app import app as dash_app

# Expose WSGI app for Vercel
app = dash_app.server
