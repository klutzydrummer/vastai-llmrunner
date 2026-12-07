"""VRAM-filling auto ctx (user decision after Run 3, 2026-11-28). serve.py runs
at import, so its planner block (from the reserve maths to the ctx_budget line)
is exec'd on a fake box: Gemma 4 12B heretic Q8_0 geometry (read from the real
GGUF header, 2026-11-28), its real file sizes, and an A6000's 49,140 MiB. The
results are checked against the Run 3 sweep [M]: VRAM used = 14,157 MiB +
20.516 MiB per 1k ctx, loaded fine up to ctx 1,703,936 at one slot. No GPU, no
network."""
import ast,io,contextlib,math,os,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC=open(os.path.join(ROOT,'serve.py')).read()
NS={'math':math,'os':os,'OOM_MIN_CTX':8192}
for n in ast.parse(SRC).body:
    if isinstance(n,ast.FunctionDef) and n.name in ('kv_layout','kv_ctx_budget','draft_compute_bytes','co_ctx_ok',
                                                    'auto_budget_cap','plan_slots','oom_shrink','tensor_split','offload_plan','uncalib_factor','choose_cache_type'):
        exec(compile(ast.Module([n],[]),'serve.py','exec'),NS)
NS.update(EB={'f16':2.0,'q8_0':1.0625,'q4_0':0.5},MIN_KV_MB=2048,UNCALIB_KV_FACTOR=2.4,MAX_SLOTS=8,MIN_SLOT_CTX=2048,CO_MIN_RP_CTX=16384)
a=SRC.index('ndev=max(len(vrams),1);rem=');b=SRC.index('\n',SRC.index('ctx_budget=int(os.environ.get'))
BLOCK=SRC[a:b]
MIB=1048576
A6000=49140
CALIB=20.52            # models.json kv_mib_per_1k for the 12B
TRAIN=131072
# Run 3 [M] fit: two endpoints 262,144 -> 19,409 and 1,703,936 -> 48,295 MiB
SLOPE=(48295-19409)/((1703936-262144)/1024); FIXED=19409-262144/1024*SLOPE
QWEN_Q4_MB=46434-25973  # what Qwen3-Omni Q4 added beside Gemma @co [M]
CO_Q4=25155             # cfginit CO_RESERVE_MB for Qwen Q4 at media ctx 49152 (need_mm 24,131 + 1024)
CO_Q4_8K=22707          # the same at the old media ctx 8192
QWEN_KV_GROWTH=2448-408 # Qwen q8_0 KV 49152 vs the measured 8192 (GGUF maths [U])

def measured_used(ctx): return FIXED+ctx/1024*SLOPE

def gemma12b_meta():
    pat=([True]*5+[False])*8            # 40 SWA + 8 full layers
    return {'gemma4.attention.head_count_kv':[8 if s else 1 for s in pat],
            'gemma4.attention.sliding_window_pattern':pat,
            'gemma4.attention.key_length':512,'gemma4.attention.value_length':512,
            'gemma4.attention.key_length_swa':256,'gemma4.attention.value_length_swa':256,
            'gemma4.attention.sliding_window':1024}

def budget(vram=A6000,reserve=0,env=None,ct='q8_0',ctv='q8_0',draft=True):
    """ctx_budget from serve.py's own block on the fake box."""
    ns=dict(NS,vrams=[vram],tv=vram,wm=12669645440/MIB*1.05,pm2=175115840/MIB*1.02,
            pdraft=465109248/MIB*1.05 if draft else 0,pembed=0.0,pco=reserve,cf=0.12,
            nh=16,ffn=15360,mmp='',meta=gemma12b_meta(),arch='gemma4',nl=48,nkv=48,nk=8,hd=240,
            eb=1.0625,ct='q8_0' if ct=='auto' else ct,ctv='q8_0' if ctv=='auto' else ctv,ct_auto=(ct=='auto'))
    e={'KV_MIB_PER_1K':str(CALIB),'CTX_SIZE':'0','UBATCH_SIZE':'0','SWA_FULL':'0'};e.update(env or {})
    with mock.patch.dict(os.environ,e),contextlib.redirect_stdout(io.StringIO()): exec(BLOCK,ns)
    return ns

def plan(b,mode='yarn',want=0,explicit=False,ctx_cap=4194304,slots_cap=2):
    b2,note=NS['auto_budget_cap'](b,TRAIN,explicit,want,ctx_cap,slots_cap,mode)
    n,per,*_=NS['plan_slots'](b2,TRAIN,mode,want)
    return n,per,n*per,note

class Calibration(unittest.TestCase):
    def test_planner_maths_vs_measured(self):
        full,win,n_swa=NS['kv_layout'](gemma12b_meta(),'gemma4',48,240,8)
        self.assertEqual((full,win,n_swa),(8192,163840,1024))      # GGUF header, 2026-11-28
        own=full*1.0625*1024/MIB
        self.assertAlmostEqual(own,8.5,2)
        self.assertAlmostEqual(SLOPE,20.52,1)
        self.assertGreater(SLOPE/own,2.3)                          # gap far above 10%: table needed
    def test_registry_value(self):
        import json
        with open(os.path.join(ROOT,'models.json')) as f: m=json.load(f)['models']['gemma-4-12B-it-heretic-Q8_0']
        self.assertEqual(m['kv_mib_per_1k'],CALIB)

class Fill(unittest.TestCase):
    def test_a6000_near_measured_limit(self):
        ns=budget(); ctx=ns['ctx_budget']
        n,per,total,_=plan(ctx,want=1)
        self.assertEqual((n,total),(1,ctx))
        self.assertLessEqual(ctx,1703936)                          # inside what loaded [M]
        self.assertGreater(ctx,1500000)                            # was 131,072 under the old cap
        free=A6000-measured_used(ctx)
        self.assertGreaterEqual(free,1024); self.assertLess(free,3072)
        print(f'\nfill on A6000: ctx={ctx} measured-model free={free:.0f} MiB')
    def test_kv_room(self):
        f=budget()['fill_kv_mb']
        self.assertEqual(f(49140,14000,0),49140*0.97-14000)
        self.assertEqual(f(8192,1000,0),8192-1024-1000)            # small card: the 1 GiB floor binds
        self.assertEqual(f(49140,14000,40000),0.0)
    def test_coexist_reserve_respected(self):
        ns=budget(reserve=CO_Q4); ctx=ns['ctx_budget']
        self.assertTrue(NS['co_ctx_ok'](ctx,CO_Q4))
        self.assertGreater(ctx,400000); self.assertLess(ctx,budget()['ctx_budget'])
        free=A6000-measured_used(ctx)-QWEN_Q4_MB
        self.assertGreaterEqual(free,1024)                          # pair keeps 1 GiB (Run 3: 589,824 left 2,117)
        self.assertGreaterEqual(A6000-measured_used(ctx),CO_Q4)    # RTR's coexist check still passes
    def test_coexist_media_ctx_48k(self):
        # Gemma@co beside Qwen Q4 at media ctx 49152: the larger reserve costs the RP ~81k ctx vs the 8k reserve (~41k more than 32k did)
        ctx=budget(reserve=CO_Q4)['ctx_budget']; ctx8=budget(reserve=CO_Q4_8K)['ctx_budget']
        self.assertEqual((ctx,ctx8),(422400,503808))
        self.assertEqual(plan(ctx,want=1)[:3],(1,ctx,ctx))
        free=A6000-measured_used(ctx)-QWEN_Q4_MB-QWEN_KV_GROWTH
        self.assertGreaterEqual(free,1024)                          # pair with Qwen at 48k keeps > 1 GiB (~4.0 GiB)
        print(f'\nGemma@co beside Qwen Q4 @48k on A6000: ctx={ctx} pair free={free:.0f} MiB')
    def test_run3_phone_ctx_no_longer_coexists(self):
        # Provisional fork: the hand-set phone ctx 589,824 left 23,167 MiB free with Gemma alone [M],
        # under the new RTR need 24,339, so RTR would swap at that ctx
        self.assertLess(A6000-25973,CO_Q4); self.assertGreaterEqual(A6000-25973,CO_Q4_8K)
    def test_uncalibrated_uses_own_maths(self):
        ns=budget(env={'KV_MIB_PER_1K':''})
        # Gemma 4 without a measured cost: GGUF maths / UNCALIB_KV_FACTOR (UNVERIFIED for 31B)
        own=NS['kv_ctx_budget'](ns['kv_bytes']/2.4,ns['kv_lay'],1.0625,ns['ub'],48,48,8,240)//512*512
        self.assertEqual(ns['ctx_budget'],own)
        raw=budget(env={'KV_MIB_PER_1K':'','KV_FACTOR':'1'})
        self.assertGreater(raw['ctx_budget'],own)                   # factor off: raw maths undercounts, OOM retry is the backstop
    def test_calibration_only_at_its_cache_type(self):
        self.assertEqual(budget(ct='f16',ctv='f16')['kv_mib_1k'],0.0)
        self.assertEqual(budget(env={'KV_MIB_PER_1K':'junk'})['kv_mib_1k'],0.0)
        self.assertEqual(budget(env={'KV_MIB_PER_1K':'-3'})['kv_mib_1k'],0.0)
        self.assertEqual(budget()['kv_mib_1k'],CALIB)
    def test_ceiling(self):
        ns=budget(vram=4*81920); ctx=ns['ctx_budget']
        self.assertGreater(ctx,4194304)
        n,per,total,note=plan(ctx,want=1)
        self.assertEqual(total,4194304); self.assertIn('AUTO_CTX_CAP=4194304',note)
    def test_explicit_ctx_size_wins(self):
        ns=budget(env={'CTX_SIZE':'32768'})
        self.assertEqual(ns['ctx_budget'],32768)
        self.assertEqual(plan(32768,want=1,explicit=True)[:3],(1,32768,32768))
    def test_slots(self):
        ctx=budget()['ctx_budget']
        self.assertEqual(plan(ctx,'clamp')[:3],(2,TRAIN,2*TRAIN))  # clamp auto: AUTO_SLOTS_CAP=2 x trained
        n,per,total,_=plan(ctx,want=2)                              # PARALLEL=2, yarn: budget split
        self.assertEqual(n,2); self.assertEqual(per,ctx//2//256*256)
        self.assertEqual(plan(ctx,'clamp',want=1)[:3],(1,TRAIN,TRAIN))   # clamp: count honoured, no 8 slots
        self.assertEqual(plan(ctx,'clamp',slots_cap=0)[0],8)       # clamp, slot cap off: up to MAX_SLOTS
        self.assertEqual(plan(ctx,slots_cap=0)[:3],(1,ctx,ctx))     # yarn auto ignores the slot cap
    def test_auto_fills_without_parallel(self):
        # PARALLEL=auto (no explicit count) under yarn, the models.json default:
        # one slot taking the whole fill (F1 option A)
        ctx=budget()['ctx_budget']
        n,per,total,note=plan(ctx)
        self.assertEqual((n,per,total,note),(1,ctx,ctx,''))
        self.assertGreater(total,1500000)
        self.assertGreaterEqual(A6000-measured_used(total),1024)
        self.assertEqual(NS['plan_slots'](ctx,TRAIN,'yarn')[4],1)   # slots_auto
    def test_oom_retry_halves_filled_ctx(self):
        ctx=budget()['ctx_budget']; s=NS['oom_shrink']
        self.assertEqual(s(ctx,1),(ctx//2//256*256,1))

G31_META={'gemma4.attention.head_count_kv':8,'gemma4.attention.key_length':128,'gemma4.attention.value_length':128}
def multi31b(vrams,mm=1200,draft=500,env=None):
    """Planner block on a fake multi-GPU box with a 31B-like model: 60 layers, 32
    heads, ffn 21504, Q6_K ~25.2 GB (geometry from the task brief, not a real
    GGUF header: kv_layout falls to the flat/uniform maths), no kv_mib_per_1k."""
    ns=dict(NS,vrams=vrams,tv=sum(vrams),wm=25200*1e6/MIB*1.05,pm2=mm*1.02,pdraft=draft*1.05,pembed=0.0,pco=0.0,cf=0.12,ct_auto=False,
            nh=32,ffn=21504,mmp='',meta=G31_META,arch='gemma4',nl=60,nkv=60,nk=8,hd=128,eb=1.0625,ct='q8_0',ctv='q8_0')
    e={'KV_MIB_PER_1K':'','CTX_SIZE':'0','UBATCH_SIZE':'0','SWA_FULL':'0'};e.update(env or {})
    out=io.StringIO()
    with mock.patch.dict(os.environ,e),contextlib.redirect_stdout(out): exec(BLOCK,ns)
    ns['log']=out.getvalue();return ns

class MultiGpu(unittest.TestCase):
    V=[11264]*4
    def test_31b_four_cards_ctx_small_and_fits_each_card(self):
        ns=multi31b(self.V); ctx=ns['ctx_budget']
        print(f'\n31B on 4x11264: planned ctx={ctx}')
        self.assertLessEqual(ctx,400000); self.assertGreater(ctx,0)
        self.assertIn('uncalibrated safety factor',ns['log'])
        # per-card estimate: even weight share + KV (planner's own undercounting maths x2.4) + compute + CUDA ctx
        fixed=ns['wm']+ns['pm2']+ns['pdraft']+ns['compute_total']/MIB
        kv_mib=ns['kv_bytes']/MIB/NS_FACTOR
        per_card=(fixed+kv_mib)/4+512
        self.assertLessEqual(per_card,self.V[0]*0.97-0)
    def test_single_card_unchanged(self):
        # the fill itself is unchanged; the Gemma 4 factor now applies on one card too (UNVERIFIED for 31B)
        ns=multi31b([49140])
        self.assertEqual(ns['kv_bytes'],ns['fill_kv_mb'](49140,ns['wm']+ns['pm2']+ns['pdraft']+ns['compute_total']/MIB,0)*MIB)
        self.assertAlmostEqual(ns['kv_bytes_uncal'],ns['kv_bytes']/NS_FACTOR)
    def test_multi_fill_formula(self):
        f=multi31b(self.V)['fill_kv_mb_multi']
        self.assertEqual(f(self.V,1000,0),4*(11264-1024)-4*512-1000)
        self.assertEqual(f([100000],0,0),100000*0.97-512)
        self.assertEqual(f([8192]*2,0,0),2*(8192-1024)-2*512)
        self.assertEqual(f(self.V,10**6,0),0.0)
    def test_split_gpu0_reduced_with_mmproj_or_draft(self):
        ts=NS['tensor_split']
        s=ts(self.V,1200*1.02+500*1.05+300)
        self.assertLess(s[0],0.25); self.assertAlmostEqual(sum(s),1.0)
        self.assertEqual(ts(self.V,0),[v/sum(self.V) for v in self.V])
        self.assertEqual(ts([24576,12288],0),[24576/36864,12288/36864])
        self.assertGreater(ts([100,100],10**6)[0],0)               # clamped, stays positive

NS_FACTOR=2.4
if __name__=='__main__': unittest.main()
