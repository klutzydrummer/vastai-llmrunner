"""API auth on :5000 (guard.py + init.sh Caddyfile): per-boot bearer token."""
import http.client,os,stat,sys,tempfile,threading,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
import guard

def req(port,method='GET',path='/props',headers=None):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
    c.request(method,path,headers=headers or {}); r=c.getresponse(); b=r.read()
    h=dict(r.getheaders()); c.close(); return r.status,h,b

class TokenFile(unittest.TestCase):
    def test_created_0600_64hex_and_reused(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(guard,'AUTH_TOKEN',None):
            p=os.path.join(d,'sub','api_token')
            self.assertEqual(guard.init_auth(p),p)
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode),0o600)
            t=open(p).read().strip(); self.assertRegex(t,r'^[0-9a-f]{64}$')
            self.assertEqual(guard.AUTH_TOKEN,t)
            guard.init_auth(p); self.assertEqual(guard.AUTH_TOKEN,t)
    def test_two_boots_differ(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(guard,'AUTH_TOKEN',None):
            guard.init_auth(os.path.join(d,'a')); a=guard.AUTH_TOKEN
            guard.init_auth(os.path.join(d,'b')); self.assertNotEqual(a,guard.AUTH_TOKEN)
    def test_loose_mode_tightened(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(guard,'AUTH_TOKEN',None):
            p=os.path.join(d,'t'); open(p,'w').write('a'*64); os.chmod(p,0o644)
            guard.init_auth(p); self.assertEqual(stat.S_IMODE(os.stat(p).st_mode),0o600)
    def test_short_token_refused(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(guard,'AUTH_TOKEN',None):
            p=os.path.join(d,'t'); open(p,'w').write('short')
            with self.assertRaises(SystemExit): guard.init_auth(p)

class TokenOk(unittest.TestCase):
    def test_compare(self):
        T='ab'*32
        with mock.patch.object(guard,'AUTH_TOKEN',T):
            self.assertTrue(guard.token_ok('Bearer '+T)); self.assertTrue(guard.token_ok('bearer '+T))
            for bad in (None,'',T,'Bearer','Bearer x','Bearer '+T[:-1],'Basic '+T,'Bearer '+T+'0'):
                self.assertFalse(guard.token_ok(bad),bad)
        with mock.patch.object(guard,'AUTH_TOKEN',None): self.assertTrue(guard.token_ok(None))  # unit-test mode
    def test_uses_constant_time_compare(self):
        with mock.patch.object(guard,'AUTH_TOKEN','c'*64),mock.patch.object(guard.hmac,'compare_digest',return_value=True) as m:
            self.assertTrue(guard.token_ok('Bearer zzz')); m.assert_called_once()

class Gate(unittest.TestCase):
    T='f0'*32
    @classmethod
    def setUpClass(cls):
        cls.srv=guard.ThreadedHTTPServer(('127.0.0.1',0),guard.G); cls.port=cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever,daemon=True).start()
    @classmethod
    def tearDownClass(cls): cls.srv.shutdown(); cls.srv.server_close()
    def setUp(self):
        p=mock.patch.object(guard,'AUTH_TOKEN',self.T); p.start(); self.addCleanup(p.stop)
        p=mock.patch.object(guard,'UPSTREAM_PORT',1); p.start(); self.addCleanup(p.stop)   # nothing upstream
    def test_no_header_401_empty(self):
        for m in ('GET','POST','PUT','DELETE'):
            for path in ('/props','/v1/models','/v1/chat/completions','/editor/','/terminal/ws','/__auth','/'):
                s,h,b=req(self.port,m,path); self.assertEqual((s,b),(401,b''),(m,path))
                self.assertEqual(h.get('WWW-Authenticate'),'Bearer')
    def test_wrong_token_401(self):
        self.assertEqual(req(self.port,'GET','/__auth',{'Authorization':'Bearer nope'})[0],401)
    def test_probe_ok(self):
        s,h,b=req(self.port,'GET','/__auth',{'Authorization':'Bearer '+self.T}); self.assertEqual((s,b),(204,b''))
    def test_good_token_reaches_upstream_path(self):
        # upstream is down: past the gate we get guard's 502, not 401
        s,_,_=req(self.port,'GET','/v1/models',{'Authorization':'Bearer '+self.T}); self.assertEqual(s,502)
    def test_cors_preflight_exempt_only_for_chat(self):
        h={'Origin':'http://localhost:8000','Access-Control-Request-Method':'POST'}
        self.assertEqual(req(self.port,'OPTIONS','/v1/chat/completions',h)[0],204)
        self.assertEqual(req(self.port,'OPTIONS','/editor/',h)[0],401)
        self.assertEqual(req(self.port,'OPTIONS','/v1/chat/completions',{})[0],401)   # not a preflight
    def test_open_when_not_initialised(self):
        with mock.patch.object(guard,'AUTH_TOKEN',None):
            self.assertEqual(req(self.port,'GET','/__auth')[0],204)

class Wiring(unittest.TestCase):
    sh=open(os.path.join(ROOT,'init.sh')).read()
    def test_caddy_forward_auth_before_routes(self):
        i=self.sh.index('forward_auth localhost:8081'); self.assertIn('uri /__auth',self.sh[i:i+80])
        for route in ('handle /terminal*','handle /editor*','handle /v1/embeddings*','handle /ui*','handle /logs*'):
            self.assertGreater(self.sh.index(route),i,route)
        self.assertIn('route {',self.sh[i-40:i])   # `route` keeps the literal order (forward_auth would sort after `handle`)
    def test_internal_listeners_loopback(self):
        self.assertIn('--listen 127.0.0.1:8080',self.sh); self.assertNotIn('0.0.0.0:8080',self.sh)
        ce=open(os.path.join(ROOT,'cfgedit.py')).read()
        self.assertIn("('127.0.0.1',5005)",ce); self.assertIn("'127.0.0.1', 5006",ce); self.assertNotIn('0.0.0.0',ce)
        g=open(os.path.join(ROOT,'guard.py')).read(); self.assertIn("GUARD_BIND','127.0.0.1'",g)
    def test_token_reset_each_boot_and_not_logged(self):
        self.assertIn('rm -f /app/api_token',self.sh)
        g=open(os.path.join(ROOT,'guard.py')).read()
        self.assertNotRegex(g,r"print\([^\n]*AUTH_TOKEN")

if __name__=='__main__': unittest.main()
