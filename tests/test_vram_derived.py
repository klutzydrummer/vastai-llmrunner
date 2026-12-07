"""VRAM-derived cache type, flash attention, partial offload, batch cap (serve.py).
Pure helpers pulled out by name, plus the planner block on a fake box. No GPU.
Thresholds are policy, UNVERIFIED: these tests pin the logic, not measurements."""
import ast,contextlib,io,math,os,sys,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,'tests'))
SRC=open(os.path.join(ROOT,'serve.py')).read()
NS={'math':math,'os':os,'BATCH_CAP':4096,'sp':None}
for n in ast.parse(SRC).body:
    if isinstance(n,ast.FunctionDef) and n.name in ('batch_cap','offload_plan','choose_cache_type','flash_attn_args','uncalib_factor'):
        exec(compile(ast.Module([n],[]),'serve.py','exec'),NS)
NS.update(UNCALIB_KV_FACTOR=2.4)
import test_fill_vram as F

class Batch(unittest.TestCase):
    def test_tiers(self):
        b=NS['batch_cap']
        self.assertEqual(b(10**6,512,49140),4096); self.assertEqual(b(10**6,512,24000),4096)
        self.assertEqual(b(10**6,512,16000),2048); self.assertEqual(b(10**6,512,8000),1024)
        self.assertEqual(b(10**6,2240,8000),2240)       # never below ubatch
        self.assertEqual(b(1000,512,49140),1000)        # never above ctx
        self.assertEqual(b(10**6,512),4096)             # unknown VRAM: old behaviour

class Cache(unittest.TestCase):
    def test_choice(self):
        c=NS['choose_cache_type']
        self.assertEqual(c(lambda t:{'f16':100000,'q8_0':200000,'q4_0':400000}[t],65536,24576),'f16')
        self.assertEqual(c(lambda t:{'f16':30000,'q8_0':60000,'q4_0':120000}[t],65536,24576),'q8_0')
        self.assertEqual(c(lambda t:{'f16':5000,'q8_0':10000,'q4_0':20000}[t],65536,24576),'q4_0')
    def test_auto_on_fake_box(self):
        # the real block: Gemma 12B geometry, A6000 -> lots of room -> f16; 12 GiB -> tight
        ns=F.budget(vram=49140,env={'KV_MIB_PER_1K':''},ct='auto',ctv='auto')
        self.assertEqual((ns['ct'],ns['ctv']),('f16','f16'))
    def test_auto_small_card_quantises(self):
        ns=F.budget(vram=16000,env={'KV_MIB_PER_1K':'','CACHE_F16_MIN_CTX':'10000000'},ct='auto',ctv='auto')
        self.assertIn(ns['ct'],('q8_0','q4_0')); self.assertEqual(ns['ct'],ns['ctv'])
        ns=F.budget(vram=16000,env={'KV_MIB_PER_1K':'','CACHE_F16_MIN_CTX':'10000000','CACHE_Q8_MIN_CTX':'10000000'},ct='auto',ctv='auto')
        self.assertEqual(ns['ct'],'q4_0')
    def test_explicit_type_untouched(self):
        ns=F.budget(ct='q8_0',ctv='q8_0'); self.assertEqual(ns['ct'],'q8_0')
    def test_calibration_kept_when_auto_picks_q8(self):
        ns=F.budget(vram=16000,env={'CACHE_F16_MIN_CTX':'10000000'},ct='auto',ctv='auto')
        if ns['ct']=='q8_0': self.assertEqual(ns['kv_mib_1k'],F.CALIB)
        else: self.assertEqual(ns['kv_mib_1k'],0.0)

class Flash(unittest.TestCase):
    NEW='  -fa,   --flash-attn [on|off|auto]   set Flash Attention use'
    OLD='  -fa, --flash-attn                   enable Flash Attention'
    def fa(self,h,mode,ctv): return NS['flash_attn_args'](h,mode,ctv)
    def test_quantised_v_forces_on(self):
        self.assertEqual(self.fa(self.NEW,'','q8_0')[0],['--flash-attn','on'])
        self.assertEqual(self.fa(self.NEW,'auto','q4_0')[0],['--flash-attn','on'])
        self.assertEqual(self.fa(self.OLD,'','q8_0')[0],['--flash-attn'])
    def test_f16_passes_nothing_unless_asked(self):
        self.assertEqual(self.fa(self.NEW,'','f16')[0],[])
        self.assertEqual(self.fa(self.NEW,'on','f16')[0],['--flash-attn','on'])
        self.assertEqual(self.fa(self.NEW,'off','f16')[0],['--flash-attn','off'])
        self.assertEqual(self.fa(self.OLD,'off','f16')[0],[])
    def test_no_flag_in_binary_and_bad_value(self):
        a,m=self.fa('usage: nothing','','q8_0'); self.assertEqual(a,[]); self.assertIn('no --flash-attn',m)
        self.assertEqual(self.fa(self.NEW,'bogus','f16')[0],[])

class Offload(unittest.TestCase):
    def test_fits(self): self.assertEqual(NS['offload_plan'](60,25000,3000,45000,2048),(99,1.0))
    def test_partial(self):
        n,f=NS['offload_plan'](60,40000,3000,30000,2048)    # room 24952
        self.assertEqual(n,int(60*24952/40000)); self.assertAlmostEqual(f,24952/40000)
    def test_nothing_fits(self): self.assertEqual(NS['offload_plan'](60,40000,30000,30000,2048),(0,0.0))
    def test_block_partial_offload_keeps_ctx(self):
        # 12B weights on an 8 GiB card: the old plan floored ctx at 512; now it offloads part
        ns=F.budget(vram=8192,env={'KV_MIB_PER_1K':''})
        self.assertLess(ns['gpu_frac'],1.0); self.assertGreater(int(ns['gpu_layers_arg']),0); self.assertLess(int(ns['gpu_layers_arg']),48)
        self.assertGreater(ns['ctx_budget'],512)
    def test_block_fits_keeps_99_and_env_wins(self):
        self.assertEqual(F.budget()['gpu_layers_arg'],'99')
        self.assertEqual(F.budget(env={'GPU_LAYERS':'20'})['gpu_layers_arg'],'20')
        self.assertEqual(F.budget(env={'GPU_LAYERS':'20'})['gpu_frac'],1.0)

class Factor(unittest.TestCase):
    def test_factor(self):
        f=NS['uncalib_factor']
        self.assertEqual(f('gemma4',1,''),2.4); self.assertEqual(f('llama',1,''),1.0); self.assertEqual(f('llama',2,''),2.4)
        self.assertEqual(f('gemma4',1,'1'),1.0); self.assertEqual(f('gemma4',1,'3.5'),3.5); self.assertEqual(f('gemma4',1,'junk'),2.4)

class FakeHelp(unittest.TestCase):
    """serve.py reads --help from the binary; the fake server prints a current-shaped one."""
    def test_flag_form_from_fake_help(self):
        import subprocess as sp
        FAKE=os.path.join(ROOT,'tools','fakeserve','fake_llama_server.py')
        h=sp.run([sys.executable,FAKE,'--help'],capture_output=True,text=True,timeout=20).stdout
        self.assertIn('--flash-attn',h)
        self.assertEqual(NS['flash_attn_args'](h,'','q8_0')[0],['--flash-attn','on'])

if __name__=='__main__': unittest.main()
