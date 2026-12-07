from http.server import HTTPServer,BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import hmac,http.client,json,os,re,secrets,stat,time,urllib.parse

UPSTREAM_HOST='localhost'
UPSTREAM_PORT=8080
GEN_PATHS={'/v1/chat/completions','/v1/completions'}
INFO_PATHS={'/v1/internal/model/info','/props','/slots'}
STATUS='/tmp/serve_status.json'
DEFAULT_MODEL=os.environ.get('DEFAULT_MODEL','')
DEFAULT_MODEL_FILE='/app/default_model'
REGISTRY_DEFAULT_FILE='/app/registry_default'   # written by cfginit from models.json "default"
MODELS_PATH='/v1/models'
# When on, /v1/models advertises only the model that is actually active
# (running, else the configured default) instead of every entry in config.yaml.
# Clients like SillyTavern then can't pick a model that would trigger a swap.
EXPOSE_ACTIVE_ONLY_FILE='/app/expose_active_only'
TRUTHY={'1','true','yes','on'}
_cache={}
# ── API auth ──────────────────────────────────────────────────────────────────
# Every request needs `Authorization: Bearer <token>`. The token is random per
# boot (32 bytes of os.urandom, hex), kept in a root-0600 file and fetched by
# the operator over ssh (`ssh -p <port> root@<host> cat /app/api_token`); it is
# never in the repo, the env or the logs. Caddy (:5000) asks guard `/__auth`
# (forward_auth) before routing ANYTHING, editor and terminal included, and
# guard checks again on its own port. AUTH_TOKEN stays None (open) only when
# the module is imported without init_auth(), as the unit tests do; __main__
# always calls it. No path is open: nothing (deadman, init.sh, RTR) needs one,
# they all talk to llama-swap or RTR on loopback directly. Only a CORS
# preflight (a browser sends none of its headers on it) is answered without
# the token; it carries no data and the real POST still needs the token.
TOKEN_FILE=os.environ.get('API_TOKEN_FILE','/app/api_token')
AUTH_PATH='/__auth'
AUTH_TOKEN=None

def init_auth(path=None):
    """Create the token file (0600, O_EXCL, so an existing one is reused) and
    load it into AUTH_TOKEN. Returns the path; never prints the token."""
    global AUTH_TOKEN
    path=path or TOKEN_FILE
    d=os.path.dirname(path)
    if d: os.makedirs(d,exist_ok=True)
    try:
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as f: f.write(secrets.token_hex(32)+'\n')
    except FileExistsError: pass
    os.chmod(path,stat.S_IRUSR|stat.S_IWUSR)
    tok=open(path).read().strip()
    if len(tok)<64: raise SystemExit('api token file is too short; refusing to start')
    AUTH_TOKEN=tok
    return path

def token_ok(header):
    """Constant-time check of an Authorization header value."""
    if AUTH_TOKEN is None: return True
    h=header or ''
    if h[:7].lower()!='bearer ': return False
    return hmac.compare_digest(h[7:].strip().encode(),AUTH_TOKEN.encode())
# Media routing (spec-v2 §1.2): chat requests for the pseudo-model below go to
# RTR (rtr.py, loopback only). While RTR swaps the RP out for a media model,
# other generation requests wait here, up to SWAP_HOLD_S, then get a 503.
MEDIA_MODEL='media-dossier'
RTR_HOST='127.0.0.1'
RTR_PORT=int(os.environ.get('RTR_PORT') or 8082)
RTR_TIMEOUT_S=float(os.environ.get('RTR_TIMEOUT_S') or 1800)  # a swap plus a long clip
SWAP_HOLD_S=float(os.environ.get('SWAP_HOLD_S') or 600)
SWAP_POLL_S=0.25
# CORS for media-dossier requests sent straight from a browser (the SillyTavern
# extension). Default: ANY origin is allowed (user decision; to be secured
# later, see docs/known-issues.md). The request's Origin is echoed back with
# Vary: Origin; no Access-Control-Allow-Credentials is ever sent. Setting
# RTR_CORS_ORIGINS (comma-separated exact origins, "*" = any) restricts it to
# that list; loopback origins (localhost, *.localhost, 127.0.0.1, [::1], any
# port, http/https/tauri) stay allowed then too: they are the same machine.
RTR_CORS_ORIGINS=os.environ.get('RTR_CORS_ORIGINS','')
CORS_LOOPBACK={'localhost','127.0.0.1','::1'}

def cors_allowed(origin):
    if not origin: return False
    allow={o.strip().rstrip('/') for o in RTR_CORS_ORIGINS.split(',') if o.strip()}
    if not allow or '*' in allow or origin.rstrip('/') in allow: return True
    try: u=urllib.parse.urlsplit(origin); host=(u.hostname or '').lower()
    except ValueError: return False
    return u.scheme in ('http','https','tauri') and (host in CORS_LOOPBACK or host.endswith('.localhost'))

def cors_headers(origin,req_headers=None):
    """Response headers for an allowed origin; [] when it is not allowed."""
    if not cors_allowed(origin): return []
    return [('Access-Control-Allow-Origin',origin),('Vary','Origin'),
            ('Access-Control-Allow-Methods','POST, OPTIONS'),
            ('Access-Control-Allow-Headers',req_headers or 'Content-Type, Authorization'),
            ('Access-Control-Expose-Headers','Retry-After'),('Access-Control-Max-Age','600')]

def get_default_model():
    try:
        v=open(DEFAULT_MODEL_FILE).read().strip()
        if v: return v
    except: pass
    if DEFAULT_MODEL: return DEFAULT_MODEL
    try: return open(REGISTRY_DEFAULT_FILE).read().strip()
    except: return ''

def expose_active_only():
    try:
        v=open(EXPOSE_ACTIVE_ONLY_FILE).read().strip()
        if v: return v.lower() in TRUTHY
    except: pass
    # on unless EXPOSE_ACTIVE_ONLY is set to something falsy
    return (os.environ.get('EXPOSE_ACTIVE_ONLY','').strip().lower() or '1') in TRUTHY

def filter_models(raw,active):
    """Keep only the active model in an OpenAI /v1/models listing.
    Returns None (leave the upstream body alone) if it can't be applied."""
    try:
        d=json.loads(raw)
        items=d.get('data')
        if not isinstance(items,list): return None
        keep=[m for m in items if isinstance(m,dict) and m.get('id')==active]
        if not keep: return None
        d['data']=keep
        return json.dumps(d).encode()
    except: return None

class ThreadedHTTPServer(ThreadingMixIn,HTTPServer):
    daemon_threads=True

def parse_running(d):
    """Model ids from a llama-swap /running body, in its order.
    v277: {"running":[{"model":id,"state":"ready"|"starting"|"stopping",...}]};
    models that are stopping are left out. Older shapes (a bare string, or a
    dict keyed by model id) still work."""
    if not isinstance(d,dict) or not d: return []
    v=d.get('running')
    if isinstance(v,list):
        return [x['model'] for x in v if isinstance(x,dict) and isinstance(x.get('model'),str)
                and x['model'] and x.get('state')!='stopping']
    if v and isinstance(v,str): return [v]
    return [k for k in d if k!='running']

def get_running_list():
    try:
        c=http.client.HTTPConnection(UPSTREAM_HOST,UPSTREAM_PORT,timeout=3)
        try:
            c.request('GET','/running'); r=c.getresponse()
            if r.status==200: return parse_running(json.loads(r.read()))
        finally: c.close()
    except: pass
    return []

def get_running():
    """The running RP: an '@co' variant first (a media model may be loaded
    beside it), else the first running model."""
    ids=get_running_list()
    return next((m for m in ids if '@co' in m),ids[0] if ids else None)

def get_known_ids():
    """Every model id llama-swap is configured with (its unfiltered /v1/models);
    an empty set when it cannot be read."""
    try:
        c=http.client.HTTPConnection(UPSTREAM_HOST,UPSTREAM_PORT,timeout=3)
        try:
            c.request('GET',MODELS_PATH); r=c.getresponse()
            if r.status==200:
                d=json.loads(r.read()).get('data')
                return {m['id'] for m in d if isinstance(m,dict) and isinstance(m.get('id'),str)}
        finally: c.close()
    except: pass
    return set()

_VARIANT=re.compile(r'(@co|-nomtp|-text)$')
def family(mid):
    """The base id of a cfginit variant: '<name>@co', '<name>-nomtp' and
    '<name>-text' run the same weights as '<name>'."""
    return _VARIANT.sub('',mid or '')

def resolve_model(req_model):
    """Return the model ID that should actually be used for this request, or
    None when the request must wait (see below).
    - the requested id is running: keep it;
    - something else runs: rewrite to the running RP (an '@co' variant first)
      when the requested id is empty, unknown to llama-swap (a stale or
      placeholder id) or a variant of the same model; when it is a DIFFERENT
      known model, return None: guard holds the request for it and never lets
      another model answer it (Run 3: a Gemma@co chat was answered by Qwen);
    - nothing runs: DEFAULT_MODEL, else the requested id as-is (unchanged)."""
    ids=get_running_list()
    if req_model and req_model in ids: return req_model
    running=next((m for m in ids if '@co' in m),ids[0] if ids else None)
    if running:
        if req_model and family(req_model)!=family(running) and req_model in get_known_ids():
            return None
        return running
    return get_default_model() or req_model

def rtr_swapping():
    """True while RTR has the RP unloaded. False when RTR is unreachable, so a
    missing RTR never blocks normal chat."""
    try:
        c=http.client.HTTPConnection(RTR_HOST,RTR_PORT,timeout=2)
        try:
            c.request('GET','/rtr/state'); r=c.getresponse()
            return r.status==200 and json.loads(r.read()).get('swapping') is True
        finally: c.close()
    except: return False

def wait_swap(limit=None):
    """Block while a media swap runs. True when clear, False after `limit` s."""
    end=time.time()+(SWAP_HOLD_S if limit is None else limit)
    while rtr_swapping():
        if time.time()>=end: return False
        time.sleep(SWAP_POLL_S)
    return True

def wait_model(req_model,end):
    """resolve_model, polled until it names a model or `end` (time.time()) passes.
    Returns the target, or None after the hold ran out."""
    while True:
        t=resolve_model(req_model)
        if t is not None or time.time()>=end: return t
        time.sleep(SWAP_POLL_S)

def load_props():
    try: return json.loads(open(STATUS).read())
    except: return {}

def runner_info(p=None):
    """The `runner` block: what the llama.cpp API does not say, read from
    serve.py's /tmp/serve_status.json (None keys are dropped). Contract in
    README "Runner info in /props". vram_mb is the detected TOTAL of all GPUs;
    vram_planned_mb is what the plan expects to use."""
    p=load_props() if p is None else p
    if not p: return None
    ctx=p.get('ctx',4096); par=p.get('par',1) or 1
    per=p.get('n_ctx_per_slot',ctx//par)
    r={'vram_mb':p.get('vram_total_mb'),'vram_mb_per_gpu':p.get('vrams_mb'),
       'vram_planned_mb':p.get('vram_mb'),'gpu':p.get('gpus'),
       'cache_type_k':p.get('cache_type_k'),'cache_type_v':p.get('cache_type_v'),
       'flash_attn':p.get('flash_attn'),'quant':p.get('quant'),'vision':bool(p.get('vision')),
       'gpu_layers':p.get('gpu_layers'),'batch':p.get('batch'),'ubatch':p.get('ubatch'),
       'slots':par,'n_ctx_total':ctx,'n_ctx_per_slot':per,'n_ctx_train':p.get('n_ctx_train'),
       'status':p.get('status')}
    return {k:v for k,v in r.items() if v is not None}

def with_runner(path,raw):
    """raw JSON body of an upstream /props or model/info answer with the
    `runner` key added; the body unchanged when it is not a JSON object or
    there is no status yet. /slots is a list, so it has no room for it."""
    if path=='/slots': return raw
    try:
        d=json.loads(raw); r=runner_info()
        if not isinstance(d,dict) or not r: return raw
        d['runner']=r; return json.dumps(d).encode()
    except Exception: return raw

def synth(path):
    p=load_props()
    if not p: return None
    ctx=p.get('ctx',4096); par=p.get('par',1)
    per=p.get('n_ctx_per_slot',ctx//par); train=p.get('n_ctx_train',ctx)
    mid=p.get('model','')
    if path=='/slots':
        body=[{'id':i,'is_processing':False,'n_ctx':per,'model':mid,
               'prompt':'','n_predict':-1,
               'next_token':{'has_next_token':False,'n_remain':0,'n_decoded':0,
                             'stopped_eos':False,'stopped_limit':False,
                             'stopped_word':False,'stopping_word':''}}\
              for i in range(par)]
    elif path=='/props':
        body={'total_slots':par,'model_path':mid,'chat_template':'',
              'modalities':{'vision':bool(p.get('vision')),'audio':False},
              'default_generation_settings':{'n_ctx':per}}
    else:
        body={'id':mid,'object':'model','owned_by':'llamacpp',
              'n_ctx':ctx,'n_ctx_train':train,
              'meta':{'n_ctx_train':train,'n_ctx':ctx}}
    r=runner_info(p)
    if r and path!='/slots': body['runner']=r
    return json.dumps(body).encode()

class G(BaseHTTPRequestHandler):
    _cors=()   # CORS headers added to every response of this request (media route only)
    def end_headers(self):
        for k,v in self._cors: self.send_header(k,v)
        super().end_headers()
    def parse_request(self):
        # the auth gate: runs before any do_* handler, for every method and path
        if not super().parse_request(): return False
        if self.command=='OPTIONS' and self.path.split('?')[0] in GEN_PATHS \
           and self.headers.get('Access-Control-Request-Method'): return True
        if token_ok(self.headers.get('Authorization')): return True
        self.send_response(401); self.send_header('WWW-Authenticate','Bearer')
        self.send_header('Content-Length','0'); self.send_header('Connection','close')
        super().end_headers(); self.close_connection=True
        return False
    def log_message(self,fmt,*a):
        print(f'[guard] {self.address_string()} {fmt%a}',flush=True)
    def buf_send(self,status,hdrs,body):
        self.send_response(status)
        for k,v in hdrs:
            if k.lower() not in ('transfer-encoding','content-length'): self.send_header(k,v)
        self.send_header('Content-Length',len(body)); self.end_headers(); self.wfile.write(body)
    def forward(self,body=None,host=None,port=None,timeout=600,down=None):
        path=self.path.split('?')[0]
        hdrs={k:v for k,v in self.headers.items()
              if k.lower() not in ('host','content-length','transfer-encoding')}
        if body is not None: hdrs['Content-Length']=str(len(body))
        try:
            c=http.client.HTTPConnection(host or UPSTREAM_HOST,port or UPSTREAM_PORT,timeout=timeout)
            if down:
                try: c.connect()
                except OSError as e:
                    print(f'[guard] {host}:{port} unreachable: {e}',flush=True); return down()
            c.request(self.command,self.path,body=body,headers=hdrs)
            r=c.getresponse()
            if path==MODELS_PATH and self.command=='GET':
                raw=r.read()
                if r.status==200 and expose_active_only():
                    active=get_running() or get_default_model()
                    if active:
                        filtered=filter_models(raw,active)
                        if filtered is not None:
                            print(f'[guard] /v1/models limited to {active!r}',flush=True)
                            raw=filtered
                self.buf_send(r.status,r.getheaders(),raw); c.close(); return
            if path in INFO_PATHS:
                raw=r.read()
                if r.status==200:
                    _cache[path]=(r.status,list(r.getheaders()),raw)
                    self.buf_send(r.status,r.getheaders(),with_runner(path,raw))
                else:
                    if path in _cache:
                        s,h,b=_cache[path]; self.buf_send(s,h,with_runner(path,b))
                    else:
                        sv=synth(path)
                        if sv: self.buf_send(200,[('Content-Type','application/json')],sv)
                        else: self.send_response(r.status); self.end_headers()
                c.close(); return
            self.send_response(r.status)
            for k,v in r.getheaders():
                if k.lower()!='transfer-encoding': self.send_header(k,v)
            self.end_headers()
            while True:
                chunk=r.read(8192)
                if not chunk: break
                self.wfile.write(chunk); self.wfile.flush()
            c.close()
        except Exception as e:
            print(f'[guard] error: {e}',flush=True)
            try: self.send_error(502,str(e))
            except: pass
    def read_body(self):
        return self.rfile.read(int(self.headers.get('Content-Length',0)))
    def do_GET(self):
        if self.path.split('?')[0]==AUTH_PATH:   # Caddy forward_auth probe: the gate already passed
            self.send_response(204); self.send_header('Content-Length','0'); self.end_headers(); return
        self.forward()
    def do_OPTIONS(self):
        # CORS preflight for the media route. Its path is the chat path, so any
        # preflight there from an allowed origin is answered here; others go upstream.
        h=self.headers
        if self.path.split('?')[0] in GEN_PATHS and h.get('Access-Control-Request-Method'):
            cors=cors_headers(h.get('Origin'),h.get('Access-Control-Request-Headers'))
            if cors:
                self._cors=cors; self.send_response(204)
                self.send_header('Content-Length','0'); self.end_headers(); return
        self.forward()
    def do_DELETE(self): self.forward()
    def do_PUT(self):    self.forward(self.read_body())
    def send_busy(self):
        b=json.dumps({'error':{'message':'media swap in progress','type':'unavailable_error','code':503}}).encode()
        self.buf_send(503,[('Content-Type','application/json'),('Retry-After','10')],b)
    def send_unavailable(self,model):
        b=json.dumps({'error':{'message':f'requested model not available: {model!r} is not running '
                               f'(another model is loaded); waited {SWAP_HOLD_S:g}s',
                               'type':'model_not_available','code':503,'model':model}}).encode()
        self.buf_send(503,[('Content-Type','application/json'),('Retry-After','10')],b)
    def send_rtr_down(self):
        # #13: RTR not listening (init.sh's watchdog restarts it): OpenAI-style JSON, not an HTML 502
        b=json.dumps({'error':{'message':'media router unavailable','type':'service_unavailable'}}).encode()
        self.buf_send(503,[('Content-Type','application/json'),('Retry-After','10')],b)
    def do_POST(self):
        body=self.read_body()
        if self.path.split('?')[0] in GEN_PATHS:
            try: data=json.loads(body)
            except: data=None
            if isinstance(data,dict) and data.get('model')==MEDIA_MODEL:
                print(f'[guard] {MEDIA_MODEL} -> rtr :{RTR_PORT}',flush=True)
                self._cors=cors_headers(self.headers.get('Origin'))
                return self.forward(body,RTR_HOST,RTR_PORT,RTR_TIMEOUT_S,down=self.send_rtr_down)
            end=time.time()+SWAP_HOLD_S   # one hold limit covers both waits
            if not wait_swap(max(0,end-time.time())):
                print(f'[guard] held {SWAP_HOLD_S:g}s for a media swap; 503',flush=True)
                return self.send_busy()
            try:
                req=data.get('model','')
                target=wait_model(req,end)
                if target is None:
                    print(f'[guard] {req!r} not running (another model is); held {SWAP_HOLD_S:g}s; 503',flush=True)
                    return self.send_unavailable(req)
                if target and req!=target:
                    print(f'[guard] rewrote model {req!r} → {target!r}',flush=True)
                    data['model']=target; body=json.dumps(data).encode()
            except: pass
        self.forward(body)

if __name__=='__main__':
    print(f'[guard] api token file: {init_auth()} (root 0600)',flush=True)
    print('[guard] starting on 127.0.0.1:8081',flush=True)
    ThreadedHTTPServer((os.environ.get('GUARD_BIND','127.0.0.1'),8081),G).serve_forever()
