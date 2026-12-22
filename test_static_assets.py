import unittest
from pathlib import Path
from unittest.mock import patch

from app import app


class StaticAssets(unittest.TestCase):
    def test_files_closed_before_server_writes(self):
        for name in ("js/hybim_core.js", "img/hybim-logo-emblem.webp", "css/hybim_enterprise.css"):
            path = Path(app.static_folder) / name
            handles = []

            def track_open(*args, **kwargs):
                handle = open(*args, **kwargs)
                handles.append(handle)
                return handle

            with self.subTest(name=name), app.test_request_context("/static/" + name):
                with patch("werkzeug.utils.open", track_open, create=True):
                    response = app.full_dispatch_request()
                with response:
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(handles and all(f.closed for f in handles))
                    self.assertEqual(response.get_data(), path.read_bytes())

    def test_static_http_semantics(self):
        client = app.test_client()
        url = "/static/js/hybim_core.js"
        with client.get(url) as response:
            tag = response.headers["ETag"]
            body = response.data
        with client.get(url, headers={"If-None-Match": tag}) as response:
            self.assertEqual(response.status_code, 304)
            self.assertEqual(response.data, b"")
        with client.head(url) as response:
            self.assertEqual(response.content_length, len(body))
            self.assertEqual(response.data, b"")
        with client.get(url, headers={"Range": "bytes=2-9"}) as response:
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.data, body[2:10])
