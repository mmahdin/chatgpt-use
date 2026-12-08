"""Offline tests of the visual helper; run with python3 -m unittest discover -s tests -p test_visual_capture.py."""
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

source = pathlib.Path(__file__).resolve().parents[1] / "src/cmd/visual_capture.py"
spec = importlib.util.spec_from_file_location("visual_capture", source)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class CaptureTests(unittest.TestCase):
    def test_loopback_only(self):
        for url in ("http://localhost:5173/", "https://127.0.0.1:8080/a", "http://[::1]:8000/", "http://LOCALHOST/"):
            with self.subTest(url=url):
                self.assertTrue(helper.local_url(url))
        for url in ("https://example.com", "file:///etc/passwd", "http://localhost.evil.com/", "http://localhost@evil.com/", "http://evil.com@localhost/", "http://127.0.0.2/", "http://localhost:99999/", "http://localhost\\@evil.com/", "http://localhost\n/", "http://localhost:bad/", "javascript:alert(1)"):
            with self.subTest(url=url):
                self.assertFalse(helper.local_url(url))
        self.assertTrue(helper.local_url("ws://localhost:5173/", ("ws", "wss")))
        self.assertFalse(helper.local_url("wss://evil.com/", ("ws", "wss")))

    def test_rejects_remote_before_playwright_import(self):
        with self.assertRaisesRegex(ValueError, "only HTTP"):
            helper.capture({"url": "https://example.com"})

    def test_capture_is_headless_and_closes(self):
        self.mock_capture(False)

    def test_failure_closes_browser_and_context(self):
        self.mock_capture(True)

    def mock_capture(self, fail):
        pw = MagicMock()
        browser = pw.chromium.launch.return_value
        context = browser.new_context.return_value
        page = context.new_page.return_value
        page.url = "http://localhost:5173/"
        page.goto.return_value.status = 200
        if fail:
            page.screenshot.side_effect = RuntimeError("capture failed")
        fake = types.ModuleType("playwright.sync_api")
        fake.sync_playwright = MagicMock()
        fake.sync_playwright.return_value.__enter__.return_value = pw
        request = {"url": page.url, "width": 800, "height": 600, "wait_ms": 0, "output": "shot.png"}
        with patch.dict(sys.modules, {"playwright.sync_api": fake}), patch.dict(helper.os.environ, {}, clear=True):
            if fail:
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    helper.capture(request)
            else:
                helper.capture(request)
        pw.chromium.launch.assert_called_once_with(headless=True, chromium_sandbox=True, timeout=12000)
        self.assertEqual(browser.new_context.call_args.kwargs["viewport"], {"width": 800, "height": 600})
        self.assertEqual(browser.new_context.call_args.kwargs["service_workers"], "block")
        page.screenshot.assert_called_once_with(path="shot.png", type="png", animations="disabled", timeout=10000)
        route = MagicMock()
        route.request.url = "https://external.example/"
        context.route.call_args.args[1](route)
        route.abort.assert_called_once()
        route.request.url = "http://localhost:5173/style.css"
        context.route.call_args.args[1](route)
        route.continue_.assert_called_once()
        context.close.assert_called_once()
        browser.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
