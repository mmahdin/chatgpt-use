"""Offline DOM and file-publishing tests for native image responses.

Chromium renders only about:blank fixture HTML and inline PNGs. The fetch
and location checks run with an injected, in-memory HTTP response and a
fake conversation identity; a Python fixture implements Web Crypto's hash
interface in this insecure about:blank context. No navigation or network.
Run: python3 -m unittest discover -s tests -p test_native_image.py
"""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
INSTALL_PATH = ROOT / 'src/cmd/native_image_install.py'
SPEC = importlib.util.spec_from_file_location('native_image_install', INSTALL_PATH)
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


def png(rgb=(20, 40, 60), n=320):
    def chunk(t, data):
        return struct.pack('!I', len(data)) + t + data + struct.pack('!I', zlib.crc32(t + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!IIBBBBB', n, n, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress((b'\0' + bytes(rgb) * n) * n)) + chunk(b'IEND', b''))


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.source = self.base / 'image.png'
        self.data = png()
        self.source.write_bytes(self.data)
        self.sha = hashlib.sha256(self.data).hexdigest()

    def test_exact_bytes_and_relative_path(self):
        result = installer.install(self.root, self.source, self.sha, 'public/images/hero.png')
        self.assertEqual(result['path'], 'public/images/hero.png')
        self.assertEqual((self.root / result['path']).read_bytes(), self.data)
        self.assertEqual(result['sha256'], self.sha)

    def test_existing_file_not_overwritten(self):
        dst = self.root / 'hero.png'
        dst.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            installer.install(self.root, self.source, self.sha, 'hero.png')
        self.assertEqual(dst.read_bytes(), b'old')
        self.assertEqual(list(self.root.iterdir()), [dst])

    def test_traversal_and_absolute_path_rejected(self):
        for path in ('../bad.png', '/tmp/bad.png', '.git/bad.png', 'x//bad.png', 'x/../bad.png'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                installer.install(self.root, self.source, self.sha, path)

    def test_symlink_parent_refused(self):
        (self.root / 'outside').symlink_to(self.base, target_is_directory=True)
        with self.assertRaises(OSError):
            installer.install(self.root, self.source, self.sha, 'outside/bad.png')
        self.assertFalse((self.base / 'bad.png').exists())

    def test_symlink_source_refused(self):
        link = self.base / 'link.png'
        link.symlink_to(self.source)
        with self.assertRaises(OSError):
            installer.install(self.root, link, self.sha, 'bad.png')

    def test_bad_hash_or_extension_refused(self):
        for sha, path in [('0' * 64, 'bad.png'), (self.sha, 'bad.jpg')]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                installer.install(self.root, self.source, sha, path)
        self.assertEqual(list(self.root.iterdir()), [])


try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipIf(sync_playwright is None, 'Playwright is not installed')
class DomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        browser_path = (os.environ.get('CGU_SCREENSHOT_CHROME') or shutil.which('chromium')
                        or shutil.which('google-chrome'))
        options = dict(headless=True, args=['--no-sandbox', '--disable-background-networking', '--disable-dev-shm-usage'])
        if browser_path:
            options['executable_path'] = browser_path
        try:
            cls.browser = cls.pw.chromium.launch(**options)
        except Exception as e:
            raise unittest.SkipTest(f'Offline Chromium not available: {e}')
        cls.addClassCleanup(cls.browser.close)
        source = (ROOT / 'src/channel.rs').read_text()
        cls.turn_helpers = source.split('macro_rules! js_turn_helpers {', 1)[1].split('r#"', 1)[1].split('"#', 1)[0]
        cls.probe_js = (ROOT / 'src/channel/native_image_probe.js').read_text()
        cls.fetch_js = (ROOT / 'src/channel/native_image_fetch.js').read_text()
        cls.read_js = (ROOT / 'src/channel/native_image_read.js').read_text()
        cls.cid = '11111111-2222-3333-4444-555555555555'
        cls.url = 'https://chatgpt.com/c/' + cls.cid
        cls.img = png()
        cls.img2 = png((61, 43, 26))

    def setUp(self):
        self.context = self.browser.new_context(service_workers='block')
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        # Any request that somehow escapes the in-memory fixture is refused.
        self.context.route('**/*', lambda r: r.abort())
        self.page.expose_function('fixtureSha256', lambda values: list(hashlib.sha256(bytes(values)).digest()))

    def html(self, markup):
        for name, image in [('a', self.img), ('b', self.img2)]:
            markup = markup.replace('/backend-api/estuary/content/' + name + '"',
                                    'data:image/png;base64,' + base64.b64encode(image).decode() + '"')
        self.page.set_content(markup)
        self.page.wait_for_function("[...document.images].filter(i=>i.hasAttribute('src')).every(i=>i.complete)")

    def state(self):
        return self.page.evaluate('(() => {' + self.turn_helpers + self.probe_js + '\nreturn __cguImagePublicState();})()')

    @staticmethod
    def card(src='a', extra=''):
        return '<div data-testid="generated-image-gallery" ' + extra + '><div data-testid="generated-image-preview"><img width="320" height="320" src="/backend-api/estuary/content/' + src + '"></div></div>'

    @staticmethod
    def group(key, contents):
        return '<div data-turn-key="' + key + '"><div data-user-message-bubble>request</div><h4 data-conversation-role="assistant">ChatGPT</h4>' + contents + '</div>'

    def test_only_latest_group_image_not_user_refs_or_sidebar(self):
        old = self.group('old', self.card('b'))
        ref = '<div data-user-message-bubble>' + self.card('b') + '</div>'
        new = '<div data-turn-key="new">' + ref + '<h4 data-conversation-role="assistant">ChatGPT</h4>' + self.card('a') + '</div>'
        self.html('<aside>' + self.card('b') + '</aside><main>' + old + new + '</main>')
        state = self.state()
        self.assertEqual(state['user_id'], 'group:new')
        self.assertEqual(state['cards'], 1)
        self.assertEqual(len(state['assets']), 1)
        self.assertEqual(state['assets'][0]['width'], 320)
        self.assertEqual(state['pending'], 0)

    def test_old_gallery_ignored_for_new_text_turn(self):
        self.html('<main>' + self.group('old', self.card()) + self.group('new', '<p>text answer</p>') + '</main>')
        self.assertEqual(self.state()['cards'], 0)
        self.assertEqual(self.state()['user_id'], 'group:new')

    def test_pending_gallery_not_ready(self):
        self.html('<main>' + self.group('new', '<div data-testid="generated-image-gallery" aria-busy="true"><div data-testid="generated-image-preview"></div></div>') + '</main>')
        self.assertEqual(self.state()['pending'], 1)
        self.assertEqual(self.state()['assets'], [])

    def test_legacy_card_outside_assistant_role(self):
        self.html('<main><article data-turn-id="u1"><div data-message-author-role="user">question</div></article><section data-testid="conversation-turn-2" data-turn-id="a2"><h4 data-message-author-role="assistant">ChatGPT</h4>' + self.card() + '</section></main>')
        self.assertEqual(self.state()['user_id'], 'u1')
        self.assertEqual(len(self.state()['assets']), 1)

    def test_multiple_previews_dedup_and_hidden_excluded(self):
        self.html('<main>' + self.group('new', self.card('a') + self.card('b') + self.card('a') + self.card('b', 'hidden')) + '</main>')
        self.assertEqual(len(self.state()['assets']), 2)
        self.assertEqual(self.state()['cards'], 3)

    def test_thumbnail_not_collected(self):
        self.html('<main>' + self.group('new', self.card('a').replace('</div></div>', '<img width="48" height="48" src="/backend-api/estuary/content/b"></div></div>')) + '</main>')
        self.assertEqual(len(self.state()['assets']), 1)

    def request(self, blob=False):
        # Override the read-only source property only after Chromium decoded
        # the inline image. This supplies a known source identity without a
        # navigation, real fetch, user cookies, or any internet access.
        url = ('blob:https://chatgpt.com/fixture' if blob else
               'https://chatgpt.com/backend-api/estuary/content/a')
        self.page.evaluate('url=>Object.defineProperty(document.querySelector("img"),"currentSrc",{get:()=>url,configurable:true})', url)
        return {'conversation': self.cid, 'user': 'group:new', 'assets': self.state()['assets'], 'index': 0, 'maxBytes': 32 * 1024 * 1024, 'token': 'fixture-token'}

    def fake_location(self):
        return 'const location={origin:"https://chatgpt.com",pathname:"/c/' + self.cid + '"};\n'

    def fetch(self, req):
        data = json.dumps(list(self.img))
        harness = self.fake_location() + """
          const fetch=async (url,options)=>{
            if(!['https://chatgpt.com/backend-api/estuary/content/a','blob:https://chatgpt.com/fixture'].includes(url)) throw Error('unexpected fixture URL');
            if(options.redirect!=='error') throw Error('unexpected redirect policy');
            if(options.credentials!==(url.startsWith('blob:')?'omit':'same-origin')) throw Error('unexpected credentials');
            return new Response(new Uint8Array(DATA),{headers:{'content-type':'image/png'}});
          };
          const crypto={subtle:{digest:async (name,bytes)=>{
            if(name!=='SHA-256') throw Error('wrong digest');
            return new Uint8Array(await window.fixtureSha256([...bytes])).buffer;
          }}};
        """.replace('DATA', data)
        return json.loads(self.page.evaluate('(async()=>{const req=' + json.dumps(req, sort_keys=True) + ';\n' + harness + self.turn_helpers + self.probe_js + self.fetch_js + '\n})()'))

    def chunk(self, req, end):
        r = {'conversation': self.cid, 'user': req['user'], 'token': req['token'], 'start': 0, 'end': end}
        return json.loads(self.page.evaluate('(()=>{const r=' + json.dumps(r) + ';\n' + self.fake_location() + self.read_js + '\n})()'))

    def test_fetch_exact_original_response_bytes_and_hash(self):
        self.html('<main>' + self.group('new', self.card()) + '</main>')
        req = self.request()
        out = self.fetch(req)
        self.assertTrue(out['ok'], out)
        self.assertEqual(out['sha256'], hashlib.sha256(self.img).hexdigest())
        self.assertEqual(base64.b64decode(self.chunk(req, out['bytes'])['b64']), self.img)
        self.assertFalse(self.chunk(req, out['bytes']+1)['ok'])

    def test_blob_source_exact_bytes(self):
        self.html('<main>' + self.group('new', '<div data-testid="generated-image-preview"><img width="320" height="320"></div>') + '</main>')
        self.page.evaluate('data=>{const b=Uint8Array.from(atob(data),c=>c.charCodeAt(0));document.querySelector("img").src=URL.createObjectURL(new Blob([b],{type:"image/png"}));}', base64.b64encode(self.img).decode())
        self.page.wait_for_function('document.querySelector("img").naturalWidth === 320')
        req = self.request(blob=True)
        out = self.fetch(req)
        self.assertTrue(out['ok'], out)
        self.assertEqual(base64.b64decode(self.chunk(req, out['bytes'])['b64']), self.img)

    def test_changed_turn_refuses_fetch(self):
        self.html('<main>' + self.group('new', self.card()) + '</main>')
        req = self.request()
        self.page.evaluate('document.querySelector("[data-turn-key]").setAttribute("data-turn-key","changed")')
        self.assertFalse(self.fetch(req)['ok'])

    def test_size_cap_refuses_fetch(self):
        self.html('<main>' + self.group('new', self.card()) + '</main>')
        req = self.request()
        req['maxBytes'] = 1
        self.assertFalse(self.fetch(req)['ok'])


if __name__ == '__main__':
    unittest.main()
