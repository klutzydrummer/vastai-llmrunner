"""Synthesised /props, /slots, /v1/internal/model/info carry real values from
serve_status.json under one `runner` key (guard.py runner_info/synth/with_runner)."""
import ast,http.client,json,os,sys,tempfile,threading,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
import guard
SRC=open(os.path.join(ROOT,'serve.py')).read()
NS={}
for n in ast.parse(SRC).body:
    if isinstance(n,ast.FunctionDef) and n.name=='quant_from_name': exec(compile(ast.Module([n],[]),'serve.py','exec'),NS)

STATUS={'status':'ready','model':'Lunar-Huntress-0.2.Q6_K.gguf','ctx':65536,'par':2,'n_ctx_per_slot':32768,
        'n_ctx_train':262144,'vram_mb':44000,'vram_total_mb':49140,'vrams_mb':[49140],'gpus':['NVIDIA RTX A6000'],
        'cache_type_k':'q8_0','cache_type_v':'q8_0','flash_attn':'on','quant':'Q6_K','vision':True,
        'gpu_layers':99,'batch':4096,'ubatch':2240}

class Quant(unittest.TestCase):
    def test_names(self):
        q=NS['quant_from_name']
        for n,e in (('Lunar-Huntress-0.2.Q6_K.gguf','Q6_K'),('TheDrummer_Artemis-31B-v1.2-Q8_0.gguf','Q8_0'),
                    ('x-IQ4_XS.gguf','IQ4_XS'),('m-bf16.gguf','BF16'),('model.Q4_K_M.gguf','Q4_K_M'),('plain.gguf','')):
            self.assertEqual(q(n),e,n)

class Info(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory(); self.addCleanup(self.d.cleanup)
        self.f=os.path.join(self.d.name,'st.json'); open(self.f,'w').write(json.dumps(STATUS))
        p=mock.patch.object(guard,'STATUS',self.f); p.start(); self.addCleanup(p.stop)
    def test_runner_block(self):
        r=guard.runner_info()
        self.assertEqual(r,{'vram_mb':49140,'vram_mb_per_gpu':[49140],'vram_planned_mb':44000,'gpu':['NVIDIA RTX A6000'],
            'cache_type_k':'q8_0','cache_type_v':'q8_0','flash_attn':'on','quant':'Q6_K','vision':True,'gpu_layers':99,
            'batch':4096,'ubatch':2240,'slots':2,'n_ctx_total':65536,'n_ctx_per_slot':32768,'n_ctx_train':262144,'status':'ready'})
    def test_props_keeps_llamacpp_fields(self):
        b=json.loads(guard.synth('/props'))
        self.assertEqual((b['total_slots'],b['default_generation_settings']['n_ctx'],b['modalities']),
                         (2,32768,{'vision':True,'audio':False}))
        self.assertIn('chat_template',b); self.assertEqual(b['runner']['n_ctx_per_slot'],32768)
    def test_model_info_and_slots(self):
        b=json.loads(guard.synth('/v1/internal/model/info'))
        self.assertEqual((b['n_ctx'],b['n_ctx_train']),(65536,262144)); self.assertEqual(b['runner']['quant'],'Q6_K')
        s=json.loads(guard.synth('/slots')); self.assertEqual([x['n_ctx'] for x in s],[32768,32768])
    def test_old_status_without_new_keys(self):
        open(self.f,'w').write(json.dumps({'ctx':4096,'par':1,'model':'m'}))
        r=json.loads(guard.synth('/props'))['runner']
        self.assertEqual(r,{'vision':False,'slots':1,'n_ctx_total':4096,'n_ctx_per_slot':4096})
    def test_no_status_no_synth(self):
        os.remove(self.f); self.assertIsNone(guard.synth('/props')); self.assertIsNone(guard.runner_info())
    def test_with_runner_injects_into_upstream_json(self):
        raw=json.dumps({'total_slots':2,'chat_template':'real','modalities':{'vision':True}}).encode()
        d=json.loads(guard.with_runner('/props',raw))
        self.assertEqual(d['chat_template'],'real'); self.assertEqual(d['runner']['vram_mb'],49140)
        self.assertEqual(guard.with_runner('/slots',b'[]'),b'[]')
        self.assertEqual(guard.with_runner('/props',b'not json'),b'not json')
        self.assertEqual(guard.with_runner('/props',b'[1]'),b'[1]')

class Http(unittest.TestCase):
    """End to end: upstream down -> synthesised; upstream 200 -> real body plus runner."""
    up_ok=True
    def test_served(self):
        d=tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        f=os.path.join(d.name,'st.json'); open(f,'w').write(json.dumps(STATUS))
        up=http.server.HTTPServer(('127.0.0.1',0),type('U',(http.server.BaseHTTPRequestHandler,),{
            'log_message':lambda *a:None,
            'do_GET':lambda s:(s.send_response(200 if self.up_ok else 503),s.send_header('Content-Type','application/json'),s.end_headers(),
                                s.wfile.write(json.dumps({'total_slots':9,'chat_template':'real'}).encode()))}))
        threading.Thread(target=up.serve_forever,daemon=True).start(); self.addCleanup(up.shutdown)
        g=guard.ThreadedHTTPServer(('127.0.0.1',0),guard.G); threading.Thread(target=g.serve_forever,daemon=True).start(); self.addCleanup(g.shutdown)
        def get(path):
            c=http.client.HTTPConnection('127.0.0.1',g.server_port,timeout=5); c.request('GET',path); r=c.getresponse()
            return r.status,json.loads(r.read())
        guard._cache.clear()
        with mock.patch.object(guard,'STATUS',f),mock.patch.object(guard,'UPSTREAM_PORT',up.server_port):
            s,b=get('/props'); self.assertEqual((s,b['chat_template'],b['total_slots'],b['runner']['gpu']),(200,'real',9,['NVIDIA RTX A6000']))
        guard._cache.clear()
        self.up_ok=False   # llama-swap answers 503 while no model is loaded: guard synthesises
        with mock.patch.object(guard,'STATUS',f),mock.patch.object(guard,'UPSTREAM_PORT',up.server_port):
            s,b=get('/props'); self.assertEqual((s,b['total_slots'],b['runner']['cache_type_k']),(200,2,'q8_0'))
        guard._cache.clear()
import http.server
if __name__=='__main__': unittest.main()
