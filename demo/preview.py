"""Shows the demo page on this computer:  python demo/preview.py   then open http://localhost:8765"""
import functools, os
from http.server import HTTPServer, SimpleHTTPRequestHandler
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
print("Preview ready: http://localhost:8765", flush=True)
HTTPServer(("127.0.0.1", 8765), functools.partial(SimpleHTTPRequestHandler, directory=ROOT)).serve_forever()
