from flask import Flask
import sys

from routes.ui_routes import ui_bp 
from routes.api_routes import api_bp 

app = Flask(__name__, template_folder='/templates', static_folder='/static')  # add template and static folder path

app.register_blueprint(ui_bp, url_prefix='/')
app.register_blueprint(api_bp, url_prefix='/api')

if __name__ == '__main__':
    # for local
    app.run(debug=True)

    # For production
    # host = "127.0.0.1"
    # port = 5000
    # if "--host" in sys.argv:
    #     host = sys.argv[sys.argv.index("--host")+1]
    # if "--port" in sys.argv:
    #     port = int(sys.argv[sys.argv.index("--port")+1])
    # app.run(debug=True, host=host, port=port)