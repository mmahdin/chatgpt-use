"""One local screenshot. Invoked by the Rust controller, never model-provided code."""
import json
import os
import sys
from urllib.parse import urlsplit


def local_url(url, schemes=("http", "https")):
    if not isinstance(url, str) or any(ord(c) < 33 or c == "\\" for c in url):
        return False
    try:
        p = urlsplit(url)
        _ = p.port
        return (p.scheme in schemes and p.hostname in ("localhost", "127.0.0.1", "::1")
                and p.username is None and p.password is None)
    except ValueError:
        return False


def capture(request):
    url = request["url"]
    if not local_url(url):
        raise ValueError("only HTTP(S) localhost, 127.0.0.1 and [::1] URLs are supported")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        options = {"headless": True, "chromium_sandbox": True, "timeout": 12000}
        executable = os.environ.get("CGU_SCREENSHOT_CHROME")
        if executable:
            if not os.path.isabs(executable):
                raise ValueError("CGU_SCREENSHOT_CHROME must be an absolute executable path")
            options["executable_path"] = executable
        browser = pw.chromium.launch(**options)
        try:
            context = browser.new_context(
                viewport={"width": request["width"], "height": request["height"]},
                device_scale_factor=1, service_workers="block", accept_downloads=False,
            )
            try:
                # Best-effort application-level restriction, NOT a network sandbox.
                context.route("**/*", lambda route: route.continue_() if local_url(route.request.url) else route.abort())
                context.route_web_socket("**/*", lambda ws: ws.connect_to_server() if local_url(ws.url, ("ws", "wss")) else ws.close())
                page = context.new_page()
                response = page.goto(url, wait_until="domcontentloaded", timeout=15000)
                if not local_url(page.url):
                    raise RuntimeError("page navigated outside loopback")
                if response is not None and response.status >= 400:
                    raise RuntimeError(f"local page returned HTTP {response.status}")
                if request["wait_ms"]:
                    page.wait_for_timeout(request["wait_ms"])
                if not local_url(page.url):
                    raise RuntimeError("page navigated outside loopback")
                page.screenshot(path=request["output"], type="png", animations="disabled", timeout=10000)
                if not local_url(page.url):
                    raise RuntimeError("page navigated outside loopback during capture")
            finally:
                context.close()
        finally:
            browser.close()


if __name__ == "__main__":
    try:
        capture(json.loads(sys.argv[1]))
    except ImportError:
        print("Python Playwright >= 1.48 required; install in the CGU visual venv", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
