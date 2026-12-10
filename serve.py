"""Serve the website locally and open it in the browser.

  python serve.py            # http://localhost:8000
  python serve.py --port 8080 --no-browser

Browsers only allow webcam access on localhost or HTTPS, so open the site through this server
rather than by double-clicking the HTML file.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
import webbrowser
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"

# Python's defaults miss or mislabel these; browsers refuse modules/wasm with the wrong type.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".task")


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm"}

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):  # only log errors
            super().log_message(fmt, *args)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    if not (WEB_DIR / "data" / "library.json").exists():
        raise SystemExit("web/data/library.json is missing: run `python build_library.py` "
                         "and then `python export_web.py` first.")

    handler = functools.partial(Handler, directory=str(WEB_DIR))
    server = http.server.ThreadingHTTPServer(("localhost", args.port), handler)
    url = f"http://localhost:{args.port}/"
    print(f"MoveMatch running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
