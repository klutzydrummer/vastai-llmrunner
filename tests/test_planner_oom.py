"""Run 2b planner fixes in serve.py: the default cap on auto ctx/slots and the
OOM retry. serve.py runs at import, so the helpers are pulled out by name (as
in test_kv_budget) and the retry is driven against tools/fakeserve's
fake_llama_server, which exits with llama-server's OOM text when asked to. No
GPU, no network beyond loopback."""
import ast,contextlib,http.client,io,os,signal,subprocess as sp,sys,tempfile,textwrap,threading,time,unittest
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE=os.path.join(ROOT,'serve.py')
SRC=open(SERVE).read()
FAKE=os.path.join(ROOT,'tools','fakeserve','fake_llama_server.py')
FUNCS=('auto_budget_cap','plan_slots','oom_shrink','retune_args','_pdeathsig','supervise','batch_cap')
CONSTS=('OOM_PATTERNS','READY_PATTERNS','OOM_MAX_ATTEMPTS','OOM_MIN_CTX','BATCH_CAP','MIN_SLOT_CTX')

def load(status):
    """serve.py's helpers in a fresh namespace; write_status appends to `status`."""
    ns={'sp':sp,'sys':sys,'time':time,'os':os,'MAX_SLOTS':8,'write_status':lambda d:status.append(dict(d))}
    for n in ast.parse(SRC).body:
        if isinstance(n,ast.Assign) and any(getattr(t,'id',None) in CONSTS for t in n.targets) \
           or isinstance(n,ast.FunctionDef) and n.name in FUNCS:
            exec(compile(ast.Module([n],[]),'serve.py','exec'),ns)
    return ns
NS=load([])
cap=NS['auto_budget_cap'];plan=NS['plan_slots']

def auto_plan(budget,train,mode='clamp',want=0,explicit_ctx=False,ctx_cap=4194304,slots_cap=2):
    b,_note=cap(budget,train,explicit_ctx,want,ctx_cap,slots_cap,mode)
    n,per,*_=plan(b,train,mode,want)
    return n,per,n*per

class DefaultCap(unittest.TestCase):
    # Run 2b [M], A6000 49140 MiB, CTX_OVERFLOW=yarn on the box: Gemma 12B auto
    # 8 x 419,584 = 3,356,672; Pantheon+MTP auto 4 x 291,072 = 1,164,288.
    GEMMA=(3356672,131072); PANTHEON=(1164288,262144)
    def test_before_numbers_no_longer_split(self):
        # Run 2b's auto split these into 8 x 419,584 and 4 x 291,072; yarn auto
        # is now one slot of the whole budget (F1 option A), clamp still fills
        # trained-length slots when the caps are off
        self.assertEqual(auto_plan(*self.GEMMA,'yarn',ctx_cap=0,slots_cap=0),(1,3356672,3356672))
        self.assertEqual(auto_plan(*self.PANTHEON,'yarn',ctx_cap=0,slots_cap=0),(1,1164288,1164288))
        self.assertEqual(auto_plan(*self.GEMMA,'clamp',ctx_cap=0,slots_cap=0),(8,131072,1048576))
    def test_gemma_capped(self):
        # the flat 131,072 cap is gone (Run 3); PARALLEL=auto still stops at
        # AUTO_SLOTS_CAP=2 trained-length slots
        self.assertEqual(auto_plan(*self.GEMMA,'yarn'),(1,3356672,3356672))   # yarn: no slot cap
        n,per,ctx=auto_plan(*self.GEMMA,'clamp')
        self.assertEqual((n,per,ctx),(2,131072,262144)); self.assertLess(ctx,3356672)
    def test_pantheon_mtp_capped(self):
        self.assertEqual(auto_plan(*self.PANTHEON,'yarn'),(1,1164288,1164288))
        self.assertEqual(auto_plan(*self.PANTHEON,'clamp'),(2,262144,524288))
    def test_old_flat_cap_still_settable(self):
        self.assertEqual(auto_plan(*self.GEMMA,'yarn',ctx_cap=131072),(1,131072,131072))
    def test_slots_cap_on_short_trained_models(self):
        # 32k-trained model with a big budget: auto would fill 8 slots; cap = 2
        self.assertEqual(auto_plan(1048576,32768,ctx_cap=0,slots_cap=0)[0],8)
        self.assertEqual(auto_plan(1048576,32768),(2,32768,65536))
        self.assertEqual(auto_plan(1048576,32768,slots_cap=1),(1,32768,32768))
    def test_small_budget_untouched(self):
        self.assertEqual(cap(65536,131072,False,0,131072,2),(65536,''))
        self.assertEqual(auto_plan(65536,131072),(1,65536,65536))
    def test_explicit_ctx_size_wins(self):
        self.assertEqual(cap(3356672,131072,True,0,131072,2),(3356672,''))
        self.assertEqual(auto_plan(*self.GEMMA,'yarn',explicit_ctx=True),(1,3356672,3356672))
        self.assertEqual(auto_plan(*self.GEMMA,'clamp',explicit_ctx=True),(8,131072,1048576))
    def test_explicit_parallel_wins_over_slot_cap(self):
        # PARALLEL=4 (or the slider): 4 slots honoured inside the ctx cap
        # clamp: the count is honoured, bounded to 4 x trained (no forced 8 slots)
        self.assertEqual(auto_plan(1048576,32768,want=4),(4,32768,131072))
        self.assertIn('4 slots x trained 32768',cap(1048576,32768,False,4,4194304,2,'clamp')[1])
        # yarn: the whole budget split across the asked slots
        self.assertEqual(auto_plan(*self.GEMMA,'yarn',want=4),(4,839168,3356672))
        self.assertEqual(auto_plan(*self.GEMMA,'yarn',want=1),(1,3356672,3356672))
    def test_caps_off(self):
        self.assertEqual(cap(3356672,131072,False,0,0,0),(3356672,''))
    def test_note_names_the_cap(self):
        self.assertIn('AUTO_CTX_CAP=131072',cap(3356672,131072,False,0,131072,2)[1])
        self.assertIn('AUTO_SLOTS_CAP=2',cap(1048576,32768,False,0,0,2)[1])
    def test_wired_into_serve(self):
        self.assertIn("AUTO_CTX_CAP=_int_setting('AUTO_CTX_CAP',4194304,0,1<<30)",SRC)
        self.assertIn('want,AUTO_CTX_CAP,AUTO_SLOTS_CAP,co)',SRC)
        self.assertIn("AUTO_SLOTS_CAP=_int_setting('AUTO_SLOTS_CAP',2,0,64)",SRC)
        a=SRC.index('ctx_budget,cap_note=auto_budget_cap(')
        self.assertLess(SRC.index('if not co_ctx_ok(ctx_budget,pco):'),a)   # @co check sees the raw budget
        self.assertLess(a,SRC.index('par,per,slots_min,slots_max,slots_auto=plan_slots(ctx_budget'))

class Shrink(unittest.TestCase):
    def test_halves_with_floor(self):
        s=NS['oom_shrink']
        self.assertEqual(s(131072,2),(65536,1)); self.assertEqual(s(65536,1),(32768,1))
        self.assertEqual(s(12000,1),(8192,1)); self.assertIsNone(s(8192,1))
        self.assertEqual(s(4096,2),(4096,1)); self.assertIsNone(s(4096,1))   # below the floor: ctx kept
        self.assertEqual(s(3356672,8),(1678336,4))
        # the VRAM-filling auto ctx (Gemma 12B on an A6000) still halves
        self.assertEqual(s(1636864,1),(818432,1)); self.assertEqual(s(818432,1),(409088,1))
    def test_retune_args(self):
        r=NS['retune_args']
        a=['--model','m','--ctx-size','3356672','--batch-size','4096','--parallel','8',
           '--rope-scaling','yarn','--rope-scale','3.2012','--yarn-orig-ctx','131072','--port','1']
        out=r(a,1678336,4,4096,131072,True)
        self.assertEqual(out[out.index('--ctx-size')+1],'1678336'); self.assertEqual(out[out.index('--parallel')+1],'4')
        self.assertEqual(out[out.index('--rope-scale')+1],'3.2012'); self.assertEqual(out.count('--rope-scaling'),1)
        out=r(a,131072,1,4096,131072,True)                      # a slot fits the trained ctx: no YaRN
        self.assertNotIn('--rope-scaling',out); self.assertNotIn('--yarn-orig-ctx',out)
        self.assertEqual(out[-2:],['--port','1'])
        out=r(['--ctx-size','16384','--batch-size','4096','--parallel','1'],8192,1,4096,0,False)
        self.assertEqual(out,['--ctx-size','8192','--batch-size','4096','--parallel','1'])
        out=r(['--ctx-size','16384','--batch-size','16384','--parallel','1'],8192,1,16384,0,False)
        self.assertEqual(out[out.index('--batch-size')+1],'8192')   # batch never above ctx

def health(port):
    try:
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=2); c.request('GET','/health')
        return c.getresponse().status
    except OSError: return None

class OomRetry(unittest.TestCase):
    def run_sup(self,oom_above,ctx=131072,par=2,kind='cuda',attempts=3,binary=None,args=None):
        status=[];ns=load(status);state={}
        args=args or [FAKE,'--port','0','--ctx-size',str(ctx),'--batch-size','4096','--parallel',str(par),
                      '--oom-above-ctx',str(oom_above),'--oom-kind',kind]
        def shrink(c,p):
            nxt=ns['oom_shrink'](c,p)
            return None if nxt is None else (*nxt,ns['retune_args'](state['args'],nxt[0],nxt[1],4096,0,False))
        state['args']=args
        out=io.StringIO();res={}
        def go():
            res['rc']=ns['supervise'](binary or sys.executable,args,ctx,par,{'status':'loading','model':'m'},shrink,attempts,state,False)
        with contextlib.redirect_stdout(out):
            t=threading.Thread(target=go,daemon=True); t.start()
            deadline=time.time()+20
            while time.time()<deadline and t.is_alive() and not state.get('ready'): time.sleep(0.05)
            if state.get('ready'):
                ls=[l for l in out.getvalue().splitlines() if l.startswith('listening ')]
                if ls: res['health']=health(int(ls[0].rsplit(':',1)[1]))
                try: state['child'].terminate()
                except OSError: pass
            t.join(20)
        self.assertFalse(t.is_alive())
        return res,status,state,out.getvalue()
    def test_retry_then_healthy(self):
        res,status,state,log=self.run_sup(oom_above=70000)
        self.assertEqual(res['health'],200)
        self.assertEqual((state['attempt'],state['ctx'],state['par']),(2,65536,1))
        self.assertIn('[serve] OOM at ctx=131072 par=2; retry 2/3 at ctx=65536 par=1',log)
        self.assertIn('cudaMalloc failed: out of memory',log)            # llama-server output relayed
        last=status[-1]; self.assertEqual((last['status'],last['oom_retries'],last['ctx'],last['par']),('loading',1,65536,1))
        self.assertIn('--ctx-size 65536',last['cmd'])
    def test_mtp_context_oom_retried(self):
        res,status,state,log=self.run_sup(oom_above=40000,kind='mtp')
        self.assertEqual(res['health'],200); self.assertIn('failed to create MTP context',log)
        self.assertEqual((state['attempt'],state['ctx']),(3,32768)); self.assertEqual(status[-1]['oom_retries'],2)
    def test_compute_buffer_oom_retried(self):
        res,_s,state,_l=self.run_sup(oom_above=70000,kind='compute')
        self.assertEqual((res['health'],state['attempt']),(200,2))
    def test_clear_failure_after_third(self):
        res,status,state,log=self.run_sup(oom_above=1000)
        self.assertNotIn('health',res); self.assertEqual(res['rc'],1); self.assertEqual(state['attempt'],3)
        self.assertEqual(log.count('[serve] OOM at'),2)
        self.assertIn('retry 3/3 at ctx=32768 par=1',log)
        last=status[-1]
        self.assertEqual((last['status'],last['oom_retries'],last['ctx'],last['par']),('error',2,32768,1))
        self.assertIn('after 3 attempt(s)',last['error'])
        self.assertIn('planned ctx=131072 par=2, last tried ctx=32768 par=1',last['error'])
        self.assertIn('ran out of VRAM',last['error']); self.assertIn('OOM_MAX_ATTEMPTS=3',last['error'])
    def test_filled_ctx_retried_at_half(self):
        res,status,state,log=self.run_sup(oom_above=1000000,ctx=1636864,par=1)
        self.assertEqual(res['health'],200)
        self.assertEqual((state['attempt'],state['ctx'],state['par']),(2,818432,1))
        self.assertIn('[serve] OOM at ctx=1636864 par=1; retry 2/3 at ctx=818432 par=1',log)
    def test_floor_stops_early(self):
        res,status,state,log=self.run_sup(oom_above=1000,ctx=8192,par=1)
        self.assertEqual((res['rc'],state['attempt']),(1,1)); self.assertEqual(status[-1]['status'],'error')
    def test_no_oom_no_retry(self):
        res,status,state,log=self.run_sup(oom_above=0)
        self.assertEqual((res['health'],state['attempt']),(200,1)); self.assertNotIn('[serve] OOM',log)
    def test_other_failure_not_retried(self):
        res,_s,state,log=self.run_sup(0,args=['-c','print("error: unknown model"); raise SystemExit(3)'])
        self.assertEqual((res['rc'],state['attempt']),(3,1))
    def test_oom_after_ready_not_retried(self):
        code='print("main: server is listening on http://127.0.0.1:1",flush=True); print("cudaMalloc failed: out of memory"); raise SystemExit(1)'
        res,_s,state,log=self.run_sup(0,args=['-c',code])
        self.assertEqual((res['rc'],state['attempt']),(1,1)); self.assertNotIn('[serve] OOM',log)

DRIVER=textwrap.dedent('''
    import sys; sys.path.insert(0,%r)
    from test_planner_oom import load
    ns=load([]); fake,ctx=sys.argv[1],int(sys.argv[2])
    args=[fake,'--port','0','--ctx-size',str(ctx),'--parallel','1','--oom-above-ctx','40000']
    shrink=lambda c,p:(lambda n:None if n is None else (*n,ns['retune_args'](args,n[0],n[1],4096,0,False)))(ns['oom_shrink'](c,p))
    sys.exit(ns['supervise'](sys.executable,args,ctx,1,{},shrink))
''')%os.path.dirname(os.path.abspath(__file__))

class Contract(unittest.TestCase):
    """llama-swap's view: one process that serves on the port and stops with it."""
    def start(self):
        p=sp.Popen([sys.executable,'-c',DRIVER,FAKE,'65536'],stdout=sp.PIPE,text=True)
        port=None;deadline=time.time()+20
        while time.time()<deadline:
            line=p.stdout.readline()
            if not line: break
            if line.startswith('listening '): port=int(line.rsplit(':',1)[1]); break
        self.assertIsNotNone(port); self.assertEqual(health(port),200)
        return p,port
    def gone(self,port):
        deadline=time.time()+10
        while time.time()<deadline and health(port) is not None: time.sleep(0.1)
        return health(port) is None
    def test_sigterm_forwarded(self):
        p,port=self.start()
        p.send_signal(signal.SIGTERM); rc=p.wait(15); p.stdout.close()
        self.assertNotEqual(rc,None); self.assertTrue(self.gone(port))
    def test_sigkill_takes_child_down(self):
        p,port=self.start()
        p.kill(); p.wait(15); p.stdout.close()
        self.assertTrue(self.gone(port))   # PR_SET_PDEATHSIG

if __name__=='__main__': unittest.main()
