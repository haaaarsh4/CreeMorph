#!/usr/bin/env python3
"""Serve website/ at clean URLs; the .html form redirects to it."""

import functools
import http.server
import os
import sys
import urllib.parse

ROOT = os.path.dirname(os.path.abspath(__file__))


ALIASES = {"/record": "/future", "/record.html": "/future", "/index": "/"}


class CleanURLHandler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        split = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(split.path)  # /results%2Ehtml is /results.html
        if path.lower().endswith(".py"):
            self.send_error(404)
            return None
        target = self._canonical(path)
        if target is not None:
            if split.query:  # keep ?fresh=3 and friends across the redirect
                target += "?" + split.query
            self.send_response(301)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        return super().send_head()

    def _canonical(self, path):
        if path in ALIASES:
            return ALIASES[path]
        if path == "/index.html":
            return "/"
        if path.endswith(".html"):
            if os.path.isfile(os.path.join(ROOT, path.lstrip("/"))):
                return path[: -len(".html")]
            return None  # unknown page: answer 404 here rather than redirect to one
        if path.endswith("/") and path != "/":
            page = path.rstrip("/") + ".html"
            if os.path.isfile(os.path.join(ROOT, page.lstrip("/"))):
                return path.rstrip("/")
        return None

    def translate_path(self, path):
        resolved = super().translate_path(path)
        if not os.path.exists(resolved) and not os.path.splitext(resolved)[1]:
            page = resolved + ".html"
            if os.path.exists(page):
                return page
        return resolved

    def end_headers(self):
        tail = self.path.rsplit("/", 1)[-1]
        if tail == "" or "." not in tail or tail.endswith(".html"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def list_directory(self, path):
        # No directory listings: the folder tree is not part of the site.
        self.send_error(404)
        return None


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 4180
    handler = functools.partial(CleanURLHandler, directory=ROOT)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"serving {ROOT} at http://127.0.0.1:{port}/ (clean URLs)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
