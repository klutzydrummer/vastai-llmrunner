"""Run 3 RTR/guard fixes (Fold 24), on the P4 fakes: loopback only, no GPU.

RTR: a coexist extract falls back to swap only on a load failure or OOM; a 4xx
(context exceeded) returns a clear error and leaves the RP alone.
guard: a chat naming a known model that is not running, while a different
model runs, is held up to SWAP_HOLD_S and then gets a 503; it is never
answered by the other model. Stale/unknown ids are still rewritten.
"""
import os,sys,threading,time,unittest
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from unittest import mock
from test_rtr import Base,GuardBase,call,media_req,RP,CO,MM,rtr,guard

class RtrNoSwapOn4xx(Base):
    def coexist_mm_running(self):
        """CO and MM both loaded: plan is coexist ('media model already loaded')."""
        self.ls.unload(RP)
        call(self.ls.port,'POST','/v1/chat/completions',{'model':CO,'max_tokens':1,'messages':[]})
        call(self.ls.port,'GET',f'/upstream/{MM}/health')
        self.assertEqual(sorted(self.ls.running()),sorted([CO,MM]))
        return len(self.ls.events())
    def new_events(self,n0,*kinds):
        return [e for e in self.ls.events() if e['seq']>n0 and e['ev'] in kinds]
    def test_coexist_context_exceeded_no_swap(self):
        n0=self.coexist_mm_running(); self.ls.control({'model':MM,'mode':'ctx_exceeded'})
        code,b=self.run_req(); res=b['rtr']
        self.assertEqual(code,400,b)
        e=b['error']
        self.assertEqual((e['type'],e['step'],e['prompt_tokens'],e['n_ctx']),('context_exceeded','extract',12315,8192))
        self.assertIn('context exceeded',e['message']); self.assertIn('12315',e['message'])
        self.assertEqual((res['status'],res['mode'],res['error_type'],res['upstream_status']),
                         ('failed','coexist','context_exceeded',400))
        self.assertNotIn('coexist_error',res); self.assertNotIn('rp_reload',res)
        self.assertEqual(self.new_events(n0,'unload','evict','load_start'),[])   # RP untouched, nothing loaded
        self.assertEqual(len(self.seq('request',MM,path='/v1/chat/completions')),1)  # no retry
        self.assertEqual(sorted(self.ls.running()),sorted([CO,MM]))
        self.assertEqual(self.router.state(),{'swapping':False,'busy':False,'since':None})
    def test_coexist_other_4xx_no_swap(self):
        n0=self.coexist_mm_running()
        orig=self.router.ls
        def ls(method,path,body=None,timeout=60):
            if path=='/v1/chat/completions' and (body or {}).get('model')==MM:
                return 413,{'error':{'code':413,'message':'payload too large'}}
            return orig(method,path,body,timeout)
        self.router.ls=ls
        code,b=self.run_req(); res=b['rtr']
        self.assertEqual((code,b['error']['type'],res['error_type'],res['mode']),(502,'rtr_error','client_error','coexist'))
        self.assertEqual(self.new_events(n0,'unload','evict','load_start'),[])
    def test_coexist_generic_500_no_swap(self):
        """Provisional: a 500 without OOM text is not something a swap fixes."""
        n0=self.coexist_mm_running(); self.ls.control({'model':MM,'modes':['error500']})
        code,b=self.run_req(); res=b['rtr']
        self.assertEqual((code,res['error_type'],res['mode']),(502,'upstream_error','coexist'))
        self.assertEqual(self.new_events(n0,'unload','evict','load_start'),[])
    def test_coexist_oom_still_swaps(self):
        n0=self.coexist_mm_running(); self.ls.control({'model':MM,'modes':['oom']})
        code,b=self.run_req(); res=b['rtr']
        self.assertEqual((code,res['status'],res['mode']),(200,'ok','swap'),res)
        self.assertIn('out of memory',res['coexist_error'])
        self.assertEqual(len(self.seq('unload',CO)),1); self.assert_rp_back(CO)
    def test_swap_mode_context_exceeded_restores_rp_once(self):
        self.ls.control({'model':MM,'mode':'ctx_exceeded'})
        code,b=self.run_req(); res=b['rtr']
        self.assertEqual((code,b['error']['type'],res['mode'],res['step']),(400,'context_exceeded','swap','extract'))
        self.assertEqual(len(self.seq('request',MM,path='/v1/chat/completions')),1)  # no retry
        self.assertEqual(len(self.seq('unload',RP)),1); self.assertEqual(len(self.seq('load_start',MM)),1)
        self.assertTrue(res['rp_reload']['ok']); self.assert_rp_back()
    def test_b2_context_exceeded_keeps_media_rp(self):
        self.ls.control({'model':MM,'mode':'ctx_exceeded'})
        code,b=self.run_req(media_req(rp_model=MM)); res=b['rtr']
        self.assertEqual((code,res['error_type']),(400,'context_exceeded'))
        self.assertEqual(res['rp_reload'],{'ok':True,'attempts':0,'kept':True})
        self.assertEqual(self.seq('request',MM,max_tokens=1),[]); self.assertIn(MM,self.ls.running())
    def test_classify(self):
        E=rtr.StepError
        self.assertEqual(rtr.classify(E('extract','x',400,{'error':{'type':'exceed_context_size_error',
                                                                   'n_prompt_tokens':9,'n_ctx':8}})),
                         ('context_exceeded',{'prompt_tokens':9,'n_ctx':8}))
        self.assertEqual(rtr.classify(E('extract','HTTP 400: request (5 tokens) exceeds the available context size (4 tokens)',400)),
                         ('context_exceeded',{'prompt_tokens':5,'n_ctx':4}))
        self.assertEqual(rtr.classify(E('extract','HTTP 400: bad',400))[0],'client_error')
        self.assertEqual(rtr.classify(E('extract','HTTP 502: fake: upstream m failed to start',502))[0],'load_or_oom')
        self.assertEqual(rtr.classify(E('extract','HTTP 503: Loading model',503))[0],'load_or_oom')
        self.assertEqual(rtr.classify(E('extract','HTTP 500: cudaMalloc failed',500))[0],'load_or_oom')
        self.assertEqual(rtr.classify(E('extract','HTTP 500: fake internal error',500))[0],'upstream_error')
        self.assertEqual(rtr.classify(E('extract','reply has no choices[0].message.content'))[0],'upstream_error')

class GuardNoCrossModel(GuardBase):
    def chat(self,model,out):
        out.append(call(self.gp,'POST','/v1/chat/completions',
                        {'model':model,'max_tokens':5,'messages':[{'role':'user','content':'hi'}]}))
    def test_run3_co_requested_only_media_running_503(self):
        """Run 3: Gemma@co asked for while only Qwen runs -> hold, then 503; Qwen never answers."""
        self.ls.unload(RP); call(self.ls.port,'GET',f'/upstream/{MM}/health')
        with mock.patch.object(guard,'SWAP_HOLD_S',0.3):
            out=[]; t0=time.time(); self.chat(CO,out); dt=time.time()-t0
        code,b,h=out[0]
        self.assertEqual(code,503,b); self.assertEqual(b['error']['type'],'model_not_available')
        self.assertIn('requested model not available',b['error']['message']); self.assertEqual(b['error']['model'],CO)
        self.assertIn('Retry-After',h); self.assertGreaterEqual(dt,0.3); self.assertLess(dt,1.5)
        self.assertEqual([e for e in self.ls.events('request') if e.get('max_tokens')==5],[])
        self.assertEqual(self.ls.running(),[MM])
    def test_hold_then_forward_when_model_comes_up(self):
        out=[]; t=threading.Thread(target=self.chat,args=(MM,out)); t.start()
        time.sleep(0.2); self.assertEqual(out,[])                       # held while RP runs
        call(self.ls.port,'GET',f'/upstream/{MM}/health')                # MM comes up
        t.join(20)
        self.assertEqual((out[0][0],out[0][1]['model']),(200,MM))
        self.assertEqual([e['model'] for e in self.ls.events('request') if e.get('max_tokens')==5],[MM])
    def test_stale_unknown_id_still_rewritten(self):
        out=[]; self.chat('old-model-p4',out)
        self.assertEqual((out[0][0],out[0][1]['model']),(200,RP))
    def test_variant_of_running_model_rewritten(self):
        """'rp-Q8' asked for while 'rp-Q8@co' runs: same weights, rewritten."""
        self.ls.unload(RP); call(self.ls.port,'POST','/v1/chat/completions',{'model':CO,'max_tokens':1,'messages':[]})
        out=[]; self.chat(RP,out); self.assertEqual((out[0][0],out[0][1]['model']),(200,CO))
        self.assertEqual(guard.family('x@co'),'x'); self.assertEqual(guard.family('x-text'),'x')
    def test_nothing_running_unchanged(self):
        self.ls.unload(RP)
        self.assertEqual(guard.resolve_model(MM),MM)                     # as-is (no DEFAULT_MODEL)
        self.assertEqual(guard.resolve_model('unknown'),'unknown')
    def test_resolve_model_refuses_other_known(self):
        self.assertIsNone(guard.resolve_model(MM))
        self.assertEqual(guard.resolve_model(''),RP)

if __name__=='__main__': unittest.main()
