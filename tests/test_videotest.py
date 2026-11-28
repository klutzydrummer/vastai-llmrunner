"""tools/videotest/server.py: the OpenAI pass-through (any /v1/* path and
method, SSE streaming flushed per chunk) and the existing /models and /proxy
routes, against a fake upstream http.server. No network beyond loopback."""
import http.client,http.server,importlib.util,json,os,socket,sys,threading,time,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec=importlib.util.spec_from_file_location('videotest_server',os.path.join(ROOT,'tools','videotest','server.py'))
vt=importlib.util.module_from_spec(spec); spec.loader.exec_module(vt)

class Upstream:
    """Fake llama-swap: records requests, answers with a set status/body."""
    def __init__(self):
        outer=self; self.reqs=[]; self.status=200
        self.release=threading.Event()   # SSE: hold after the first chunk until set
        self.aborted=threading.Event()   # SSE: a write to the proxy failed
        self.finished=threading.Event()  # SSE: all chunks written
        self.body={'id':'c1','object':'chat.completion','choices':[{'index':0,'message':{'role':'assistant','content':'hi'},'finish_reason':'stop'}]}
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def _reply(self,obj):
                b=json.dumps(obj).encode()
                self.send_response(outer.status); self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_GET(self):
                outer.reqs.append(('GET',self.path,None,dict(self.headers)))
                self._reply({'object':'list','data':[{'id':'lfm3-omni-rp','object':'model'}]})
            def do_POST(self):
                n=int(self.headers.get('Content-Length') or 0)
                body=self.rfile.read(n)
                outer.reqs.append((self.command,self.path,body,dict(self.headers)))
                try: stream=json.loads(body).get('stream')
                except Exception: stream=False
                if stream: return self._sse()
                self._reply(outer.body)
            do_PUT=do_PATCH=do_DELETE=do_OPTIONS=do_POST
            def _sse(self):
                # Like llama-server: chunked text/event-stream, one event per chunk.
                self.protocol_version='HTTP/1.1'
                self.send_response(200); self.send_header('Content-Type','text/event-stream')
                self.send_header('Transfer-Encoding','chunked'); self.end_headers()
                def chunk(b):
                    self.wfile.write(b'%x\r\n%s\r\n'%(len(b),b)); self.wfile.flush()
                try:
                    chunk(b'data: {"n":0}\n\n')
                    if not outer.release.wait(10): return
                    for i in range(1,40):
                        time.sleep(0.02); chunk(b'data: {"n":%d}\n\n'%i)
                    chunk(b'data: [DONE]\n\n'); self.wfile.write(b'0\r\n\r\n'); self.wfile.flush()
                    outer.finished.set()
                except OSError:
                    outer.aborted.set()
                self.close_connection=True
        self.srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),H)
        threading.Thread(target=self.srv.serve_forever,daemon=True).start()
        self.base='http://127.0.0.1:%d/v1'%self.srv.server_address[1]

class PassThroughTest(unittest.TestCase):
    def setUp(self):
        self.up=Upstream()
        env=mock.patch.dict(os.environ,{'VIDEOTEST_BASE_HOME':self.up.base}); env.start(); self.addCleanup(env.stop)
        os.environ.pop('VIDEOTEST_KEY_HOME',None)
        self.srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),vt.Handler)
        threading.Thread(target=self.srv.serve_forever,daemon=True).start()
        for s in (self.srv,self.up.srv): self.addCleanup(s.server_close); self.addCleanup(s.shutdown)

    def call(self,method,path,obj=None):
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        b=None if obj is None else json.dumps(obj).encode()
        c.request(method,path,body=b,headers={'Content-Type':'application/json'} if b else {})
        r=c.getresponse(); data=json.loads(r.read()); c.close()
        return r.status,data

    def test_models(self):
        for p in ('/v1/models','/v1/models/'):
            st,d=self.call('GET',p)
            self.assertEqual(st,200); self.assertEqual(d['data'][0]['id'],'lfm3-omni-rp')
            self.assertEqual(self.up.reqs[-1][:2],('GET','/v1/models'))

    def test_chat_completions_forwarded_as_is(self):
        req={'model':'lfm3-omni-rp','messages':[{'role':'user','content':'hi'}],'stream':False}
        for p in ('/v1/chat/completions','/v1/chat/completions/'):
            st,d=self.call('POST',p,req)
            self.assertEqual(st,200); self.assertEqual(d['object'],'chat.completion')
            m,path,body,_=self.up.reqs[-1]
            self.assertEqual((m,path),('POST','/v1/chat/completions'))
            self.assertEqual(json.loads(body),req)

    def test_upstream_status_kept(self):
        self.up.status=503; self.up.body={'error':{'message':'loading'}}
        st,d=self.call('POST','/v1/chat/completions',{'model':'x','messages':[]})
        self.assertEqual(st,503); self.assertEqual(d['error']['message'],'loading')

    def open_stream(self):
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        c.request('POST','/v1/chat/completions',body=json.dumps({'model':'x','messages':[],'stream':True}),
                  headers={'Content-Type':'application/json'})
        return c,c.getresponse()

    def test_stream_first_chunk_before_upstream_finishes(self):
        c,r=self.open_stream()
        self.assertEqual(r.status,200)
        self.assertTrue(r.getheader('Content-Type').startswith('text/event-stream'))
        self.assertEqual(r.getheader('Cache-Control'),'no-cache')
        self.assertEqual(r.getheader('X-Accel-Buffering'),'no')
        self.assertEqual(r.getheader('Transfer-Encoding'),'chunked')
        first=r.read1(65536)
        # The upstream is still blocked on release, so this chunk was flushed early.
        self.assertIn(b'"n":0',first); self.assertFalse(self.up.finished.is_set())
        self.up.release.set()
        rest=r.read(); c.close()
        allb=first+rest
        self.assertTrue(allb.rstrip().endswith(b'data: [DONE]'))
        self.assertEqual(allb.count(b'data: '),41)
        self.assertTrue(self.up.finished.wait(5))

    def test_stream_client_disconnect_closes_upstream(self):
        c,r=self.open_stream()
        self.assertIn(b'"n":0',r.read1(65536))
        c.sock.shutdown(socket.SHUT_RDWR); c.close()
        self.up.release.set()
        # The proxy hits a write error and closes its upstream connection,
        # so the fake upstream's writes fail before it finishes all chunks.
        self.assertTrue(self.up.aborted.wait(5),'upstream connection not closed')
        self.assertFalse(self.up.finished.is_set())
        st,_=self.call('GET','/v1/models'); self.assertEqual(st,200)  # server still fine

    def test_stream_http10_client_gets_raw_body_and_close(self):
        self.up.release.set()
        b=json.dumps({'model':'x','messages':[],'stream':True}).encode()
        sk=socket.create_connection(('127.0.0.1',self.srv.server_address[1]),timeout=10)
        sk.sendall(b'POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s'%(len(b),b))
        out=b''
        while True:
            d=sk.recv(65536)
            if not d: break
            out+=d
        sk.close()
        head,_,body=out.partition(b'\r\n\r\n')
        self.assertNotIn(b'Transfer-Encoding',head); self.assertIn(b'Connection: close',head)
        self.assertTrue(body.startswith(b'data: {"n":0}')); self.assertTrue(body.rstrip().endswith(b'data: [DONE]'))

    def test_any_v1_path_and_method_forwarded(self):
        st,_=self.call('GET','/v1/embeddings/x?a=1&b=2'); self.assertEqual(st,200)
        self.assertEqual(self.up.reqs[-1][:2],('GET','/v1/embeddings/x?a=1&b=2'))
        for m in ('POST','PUT','PATCH','DELETE','OPTIONS'):
            st,_=self.call(m,'/v1/completions',{'prompt':'p'}); self.assertEqual(st,200,m)
            self.assertEqual(self.up.reqs[-1][:2],(m,'/v1/completions'))
            self.assertEqual(json.loads(self.up.reqs[-1][2]),{'prompt':'p'})
        st,_=self.call('DELETE','/v1/thing'); self.assertEqual(st,200)
        self.assertEqual(self.up.reqs[-1][:2],('DELETE','/v1/thing'))

    def test_v1_non_json_body_and_content_type_passed(self):
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        c.request('POST','/v1/audio/transcriptions',body=b'--b\r\nraw\r\n--b--',
                  headers={'Content-Type':'multipart/form-data; boundary=b','Authorization':'Bearer client'})
        r=c.getresponse(); r.read(); c.close(); self.assertEqual(r.status,200)
        m,path,body,h=self.up.reqs[-1]
        self.assertEqual((m,path,body),('POST','/v1/audio/transcriptions',b'--b\r\nraw\r\n--b--'))
        self.assertEqual(h['Content-Type'],'multipart/form-data; boundary=b')
        self.assertNotIn('Authorization',h)  # same as /proxy: key only from env

    def test_v1_key_from_env(self):
        with mock.patch.dict(os.environ,{'VIDEOTEST_KEY_HOME':'k1'}):
            self.call('GET','/v1/models')
        self.assertEqual(self.up.reqs[-1][3]['Authorization'],'Bearer k1')

    def test_v1_too_big_refused(self):
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        c.putrequest('POST','/v1/completions'); c.putheader('Content-Length',str(vt.MAX_BODY+1)); c.endheaders()
        r=c.getresponse(); self.assertEqual(r.status,413); r.read(); c.close()
        self.assertEqual(self.up.reqs,[])

    def test_bad_json_refused(self):
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        c.request('POST','/v1/chat/completions',body=b'{nope')
        r=c.getresponse(); self.assertEqual(r.status,400); r.read(); c.close()

    def test_legacy_routes_unchanged(self):
        st,_=self.call('GET','/models?endpoint=home'); self.assertEqual(st,200)
        st,d=self.call('POST','/proxy?endpoint=home',{'model':'x','messages':[]})
        self.assertEqual(st,200)
        self.assertEqual(self.up.reqs[-1][1],'/v1/chat/completions')
        st,_=self.call('GET','/other'); self.assertEqual(st,404)
        st,_=self.call('PUT','/proxy'); self.assertEqual(st,404)

class OverrideTest(unittest.TestCase):
    """endpoints.override.json beats VIDEOTEST_BASE_HOME; read per request."""
    def setUp(self):
        import tempfile
        self.env_up=Upstream(); self.ov_up=Upstream()
        env=mock.patch.dict(os.environ,{'VIDEOTEST_BASE_HOME':self.env_up.base}); env.start(); self.addCleanup(env.stop)
        os.environ.pop('VIDEOTEST_KEY_HOME',None)
        td=tempfile.TemporaryDirectory(); self.addCleanup(td.cleanup)
        self.ov=os.path.join(td.name,'endpoints.override.json')
        p=mock.patch.object(vt,'OVERRIDE_FILE',self.ov); p.start(); self.addCleanup(p.stop)
        self.srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),vt.Handler)
        threading.Thread(target=self.srv.serve_forever,daemon=True).start()
        for s in (self.srv,self.env_up.srv,self.ov_up.srv): self.addCleanup(s.server_close); self.addCleanup(s.shutdown)
    call=PassThroughTest.call
    def write(self,text):
        with open(self.ov,'w') as f: f.write(text)
    def chat(self):
        return self.call('POST','/v1/chat/completions',{'model':'x','messages':[]})

    def test_no_file_uses_env_base(self):
        st,_=self.chat(); self.assertEqual(st,200)
        self.assertEqual(len(self.env_up.reqs),1); self.assertEqual(self.ov_up.reqs,[])

    def test_file_beats_env(self):
        self.write(json.dumps({'home':{'base':self.ov_up.base}}))
        st,_=self.chat(); self.assertEqual(st,200)
        self.assertEqual(self.ov_up.reqs[-1][:2],('POST','/v1/chat/completions'))
        self.assertEqual(self.env_up.reqs,[])

    def test_file_deleted_mid_run_goes_back_to_env(self):
        self.write(json.dumps({'home':{'base':self.ov_up.base}}))
        self.chat(); self.assertEqual(len(self.ov_up.reqs),1)
        os.remove(self.ov)
        st,_=self.chat(); self.assertEqual(st,200)
        self.assertEqual(len(self.env_up.reqs),1); self.assertEqual(len(self.ov_up.reqs),1)

    def test_invalid_file_errors_without_fallback(self):
        for text in ('{nope',json.dumps({'home':{'base':'ftp://x/v1'}}),json.dumps(['x'])):
            self.write(text)
            with mock.patch.object(sys,'stderr') as err:
                st,d=self.chat()
                st2,_=self.call('GET','/v1/models')
            self.assertEqual((st,st2),(502,502),text)
            self.assertIn('endpoints.override.json invalid',d['error']['message'])
            logged=''.join(c.args[0] for c in err.write.call_args_list)
            self.assertIn('endpoints.override.json invalid',logged); self.assertNotIn(text,logged)
        self.assertEqual(self.env_up.reqs,[]); self.assertEqual(self.ov_up.reqs,[])

    def test_sse_streams_through_override(self):
        self.write(json.dumps({'home':{'base':self.ov_up.base}}))
        c=http.client.HTTPConnection('127.0.0.1',self.srv.server_address[1],timeout=10)
        c.request('POST','/v1/chat/completions',body=json.dumps({'model':'x','messages':[],'stream':True}),
                  headers={'Content-Type':'application/json'})
        r=c.getresponse(); self.assertEqual(r.status,200)
        self.assertTrue(r.getheader('Content-Type').startswith('text/event-stream'))
        first=r.read1(65536)
        self.assertIn(b'"n":0',first); self.assertFalse(self.ov_up.finished.is_set())
        self.ov_up.release.set()
        allb=first+r.read(); c.close()
        self.assertEqual(allb.count(b'data: '),41); self.assertTrue(allb.rstrip().endswith(b'data: [DONE]'))
        self.assertEqual(self.env_up.reqs,[])

if __name__=='__main__': unittest.main()
