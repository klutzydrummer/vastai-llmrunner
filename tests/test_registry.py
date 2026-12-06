"""Registry (models.json) tests: validation, precedence, fallback. Pure file/env, no network."""
import copy,json,os,re,sys,tempfile,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
import cfginit

A='Alpha-Q8_0'; B='Beta-Q8_0'
REG={'defaults':{'cache_type':'q8_0','gpu_layers':99},
     'presets':{'both':[A,B]},
     'models':{A:{'url':'https://huggingface.co/o/r/resolve/main/Alpha-Q8_0.gguf','mmproj':'https://huggingface.co/o/r/resolve/main/mm.gguf','ctx_size':32768,'note':'n'},
               B:{'url':'https://huggingface.co/o/r/resolve/main/Beta-Q8_0.gguf','cache_type_k':'f16','no_mtp':True}}}

class Base(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.mkdtemp()
        self.reg=os.path.join(self.d,'models.json'); self.good=os.path.join(self.d,'good.json'); self.params=os.path.join(self.d,'params.json')
        for k,v in (('REGISTRY_FILE',self.reg),('REGISTRY_GOOD',self.good),('PARAMS_FILE',self.params)):
            p=mock.patch.object(cfginit,k,v); p.start(); self.addCleanup(p.stop)
        p=mock.patch.dict(os.environ,{'MODELS':A,'MODEL_URL':'https://example.com/env.gguf'}); p.start(); self.addCleanup(p.stop)
    def write(self,reg): json.dump(reg,open(self.reg,'w'))
    def errs(self,reg,sel=None): return cfginit.validate_registry(reg,sel)
    def mut(self,f):
        r=copy.deepcopy(REG); f(r); return r

class Validate(Base):
    def test_valid(self): self.assertEqual(self.errs(REG,[A,'both']),[])
    def test_unknown_id(self): self.assertTrue(any('unknown id' in e for e in self.errs(REG,['nope'])))
    def test_missing_url(self): self.assertTrue(any('missing url' in e for e in self.errs(self.mut(lambda r:r['models'][A].pop('url')))))
    def test_non_https(self): self.assertTrue(self.errs(self.mut(lambda r:r['models'][A].update(url='http://x/Alpha-Q8_0.gguf'))))
    def test_url_credentials(self): self.assertTrue(self.errs(self.mut(lambda r:r['models'][A].update(mmproj='https://x/mm.gguf?token=abc'))))
    def test_bad_cache_type(self): self.assertTrue(self.errs(self.mut(lambda r:r['models'][A].update(cache_type_k='q9'))))
    def test_unknown_key(self): self.assertTrue(self.errs(self.mut(lambda r:r['models'][A].update(bogus=1))))
    def test_secret_field(self):
        for k in ('hf_token','HF_TOKEN','api_key','secret'):
            self.assertTrue(any('secret-like' in e for e in self.errs(self.mut(lambda r:r['models'][A].update({k:'x'})))),k)
        self.assertTrue(self.errs(self.mut(lambda r:r.update(cloudflare_token='x'))))
        self.assertTrue(self.errs(self.mut(lambda r:r['defaults'].update(hf_token='x'))))
    def test_token_count_knob_allowed(self): self.assertEqual(self.errs(self.mut(lambda r:r['defaults'].update(image_min_tokens=1024))),[])
    def test_id_must_match_stem(self): self.assertTrue(self.errs(self.mut(lambda r:r['models'][A].update(url='https://x/other.gguf'))))

MD={'kind':'omni-media','coexist':True,'ctx':8192,'weights_bytes':1846240768,'mmproj_bytes':506842528,'overhead_mb':1024}
class Media(Base):
    def mreg(self,**kw): return self.mut(lambda r:r['models'][B].update(media=dict(MD,**kw)))
    def test_valid(self): self.assertEqual(self.errs(self.mreg()),[])
    def test_bad_values(self):
        for kw in ({'kind':'audio'},{'coexist':'yes'},{'ctx':0},{'ctx':1024},{'weights_bytes':True},{'overhead_mb':-1},
                   {'kv_elems_per_token':0},{'bogus':1}):
            self.assertTrue(any('.media' in e for e in self.errs(self.mreg(**kw))),kw)
    def test_missing(self):
        for k in ('kind','coexist','weights_bytes'):
            r=self.mreg(); del r['models'][B]['media'][k]
            self.assertTrue(any(f'missing {k}' in e for e in self.errs(r)),k)
        self.assertTrue(self.errs(self.mut(lambda r:r['models'][B].update(media=[1]))))
    def test_row_carries_media(self):
        self.write(self.mreg())
        with mock.patch.dict(os.environ,{'MODELS':'both'}): rows=cfginit.load_registry()
        self.assertNotIn('media',rows[0]); self.assertEqual(rows[1]['media'],dict(MD,cache_type_k='f16',cache_type_v='q8_0'))
    def test_ctx_optional_defaults_media_ctx(self):
        r=self.mreg(); del r['models'][B]['media']['ctx']
        self.assertEqual(self.errs(r),[])
        self.assertEqual(self.errs(self.mut(lambda r:r['defaults'].update(media_ctx=16384))),[])
        for v in (0,1024,'16384',True): self.assertTrue(self.errs(self.mut(lambda r:r['defaults'].update(media_ctx=v))),v)
        r['defaults']['media_ctx']=16384; self.write(r)
        with mock.patch.dict(os.environ,{'MODELS':'both'}): rows=cfginit.load_registry()
        self.assertEqual(rows[1]['media']['ctx'],16384)                 # defaults.media_ctx fills a missing media.ctx
        self.assertNotIn('MEDIA_CTX',rows[0]['env']); self.assertNotIn('MEDIA_CTX',rows[1]['env'])

QM={'kind':'omni-media','coexist':True,'kv_elems_per_token':49152,'weights_bytes':18557053952,'mmproj_bytes':1325020128,'overhead_mb':1811}
class MediaCtx(unittest.TestCase):
    """Run 3 fix: media ctx 32768 by default (a 12,315-token dossier hit 8192); need_mm holds its KV."""
    def setUp(self):
        p=mock.patch.dict(os.environ,{}); p.start(); self.addCleanup(p.stop)
        for k in ('MEDIA_CTX','CACHE_TYPE_K','CACHE_TYPE_V'): os.environ.pop(k,None)
    def test_default_and_overrides(self):
        self.assertEqual(cfginit.MEDIA_CTX_DEFAULT,32768); self.assertEqual(cfginit.media_ctx(QM),32768)
        self.assertEqual(cfginit.media_ctx(dict(QM,ctx=16384)),16384)
        with mock.patch.dict(os.environ,{'MEDIA_CTX':'24576'}):
            self.assertEqual(cfginit.media_ctx(QM),24576)
            self.assertEqual(cfginit.media_ctx(dict(QM,ctx=16384)),16384)    # per-model wins over the env
        for bad in ('junk','1024','-1'):
            with mock.patch.dict(os.environ,{'MEDIA_CTX':bad}),mock.patch('sys.stdout'):
                self.assertEqual(cfginit.media_ctx(QM),32768,bad)
    def test_kv_gguf_maths(self):
        # 2 x 48 layers x 4 KV heads x 128 head_dim, q8_0 (34 bytes per 32): 51 MiB per 1k ctx
        self.assertEqual(cfginit.media_kv_mb(QM),1632.0)
        self.assertEqual(cfginit.media_kv_mb(dict(QM,ctx=8192)),408.0)
        self.assertEqual(cfginit.media_kv_mb(dict(QM,cache_type_k='f16',cache_type_v='f16')),3072.0)
        with mock.patch.dict(os.environ,{'CACHE_TYPE_K':'f16','CACHE_TYPE_V':'f16'}): self.assertEqual(cfginit.media_kv_mb(QM),3072.0)
        self.assertEqual(cfginit.media_kv_mb(dict(QM,cache_type_k='bf16')),(2.0+1.0625)/2*49152*32768/1048576)  # unknown: f16 size
        self.assertEqual(cfginit.media_kv_mb({k:v for k,v in QM.items() if k!='kv_elems_per_token'}),0.0)
    def test_reserve_grows_by_kv(self):
        old=cfginit.need_mm_mb({k:v for k,v in QM.items() if k!='kv_elems_per_token'})
        self.assertEqual(old,21683)                                        # the Run 2b/3 need at ctx 8192
        self.assertEqual(cfginit.need_mm_mb(QM),21683+1632)                # 23,315; reserve 24,339
        self.assertEqual(cfginit.need_mm_mb(dict(QM,ctx=16384)),21683+816)

class Load(Base):
    def test_valid_load_and_good_copy(self):
        self.write(REG)
        rows=cfginit.load_registry()
        self.assertEqual([r['model_url'] for r in rows],[REG['models'][A]['url']])
        self.assertEqual(rows[0]['env'],{'CACHE_TYPE_K':'q8_0','CACHE_TYPE_V':'q8_0','GPU_LAYERS':'99','CTX_SIZE':'32768'})
        self.assertTrue(os.path.exists(self.good))
    def test_preset_and_no_mtp(self):
        self.write(REG)
        with mock.patch.dict(os.environ,{'MODELS':'both'}): rows=cfginit.load_registry()
        self.assertEqual(len(rows),2); self.assertEqual(rows[1]['env']['NO_MTP'],'1'); self.assertEqual(rows[1]['env']['CACHE_TYPE_K'],'f16')
    def test_unset_models_is_noop(self):
        self.write(REG)
        with mock.patch.dict(os.environ,{'MODELS':''}): self.assertIsNone(cfginit.load_registry())
    def test_fallback_last_good(self):
        self.write(REG); cfginit.load_registry()
        open(self.reg,'w').write('{ not json')
        self.assertEqual(cfginit.load_registry()[0]['model_url'],REG['models'][A]['url'])
        os.remove(self.reg); self.assertIsNotNone(cfginit.load_registry())
    def test_invalid_fresh_falls_back_to_good(self):
        self.write(REG); cfginit.load_registry()
        self.write(self.mut(lambda r:r['models'][A].update(hf_token='x')))
        self.assertIsNotNone(cfginit.load_registry())
    def test_fallback_env(self):
        self.write(self.mut(lambda r:r['models'][A].pop('url')))  # invalid, no good copy
        self.assertIsNone(cfginit.load_registry())
        p,src=cfginit.load_params(with_source=True)
        self.assertEqual(src,'env'); self.assertEqual(p['models'][0]['model_url'],'https://example.com/env.gguf')

class Precedence(Base):
    def saved(self): json.dump({'models':[{'model_url':'https://example.com/saved.gguf'}],'settings':{'GPU_LAYERS':'7','CACHE_TYPE_K':'f16'}},open(self.params,'w'))
    def test_registry_beats_params_and_env(self):
        self.write(REG); self.saved()
        p,src=cfginit.load_params(with_source=True)
        self.assertEqual(src,'registry'); self.assertEqual(p['models'][0]['model_url'],REG['models'][A]['url'])
        cfg,found=cfginit.build_config(p)
        self.assertNotIn('saved.gguf',cfg); self.assertNotIn('env.gguf',cfg)
        self.assertIn('"CACHE_TYPE_K=q8_0"',cfg); self.assertNotIn('CACHE_TYPE_K=f16',cfg)  # not re-masked by params settings
        self.assertIn('"GPU_LAYERS=99"',cfg); self.assertNotIn('GPU_LAYERS=7',cfg)
        self.assertIn("'Alpha-Q8_0-nomtp':",cfg)  # ids stay compatible
    def test_models_unset_params_win(self):
        self.write(REG); self.saved()
        with mock.patch.dict(os.environ,{'MODELS':''}):
            p,src=cfginit.load_params(with_source=True)
        self.assertEqual(src,self.params); self.assertEqual(p['models'][0]['model_url'],'https://example.com/saved.gguf')
        self.assertIn('GPU_LAYERS=7',cfginit.build_config(p)[0])
    def test_models_unset_env(self):
        with mock.patch.dict(os.environ,{'MODELS':''}):
            self.assertEqual(cfginit.load_params(with_source=True)[1],'env')

class RegistryDefault(Base):
    """Top-level "default": validated, written to REGISTRY_DEFAULT_FILE, ranked below the
    /app/default_model edit and the DEFAULT_MODEL env (guard.get_default_model)."""
    def setUp(self):
        super().setUp()
        self.rdf=os.path.join(self.d,'registry_default'); self.dmf=os.path.join(self.d,'default_model')
        p=mock.patch.object(cfginit,'REGISTRY_DEFAULT_FILE',self.rdf); p.start(); self.addCleanup(p.stop)
        import guard
        self.guard=guard
        for k,v in (('REGISTRY_DEFAULT_FILE',self.rdf),('DEFAULT_MODEL_FILE',self.dmf),('DEFAULT_MODEL','')):
            p=mock.patch.object(guard,k,v); p.start(); self.addCleanup(p.stop)
    def boot(self,reg):
        self.write(reg); cfginit.load_params(); cfginit.write_registry_default()
    def withdef(self,d): return self.mut(lambda r:r.update(default=d))
    def test_validates(self):
        self.assertEqual(self.errs(self.withdef(B),[A]),[])
        self.assertTrue(self.errs(self.withdef('nope'))); self.assertTrue(self.errs(self.withdef(5)))
    def test_shipped_registry_valid(self):
        reg=json.load(open(os.path.join(ROOT,'models.json')))
        self.assertEqual(reg['default'],'Lunar-Huntress-0.2.Q6_K'); self.assertEqual(self.errs(reg,['all']),[])
    def test_used_when_active_and_unset(self):
        self.boot(self.withdef(A)); self.assertEqual(open(self.rdf).read(),A)
        self.assertEqual(self.guard.get_default_model(),A)
    def test_env_wins(self):
        self.boot(self.withdef(A)); self.guard.DEFAULT_MODEL=B
        self.assertEqual(self.guard.get_default_model(),B)
    def test_edited_file_wins_and_not_clobbered(self):
        open(self.dmf,'w').write(B); self.boot(self.withdef(A))
        self.assertEqual(open(self.dmf).read(),B); self.assertEqual(self.guard.get_default_model(),B)
    def test_not_in_active_list_ignored_with_log(self):
        reg=self.withdef(B)   # B is valid but MODELS=A only
        with mock.patch('builtins.print') as pr: self.boot(reg)
        self.assertFalse(os.path.exists(self.rdf)); self.assertEqual(self.guard.get_default_model(),'')
        self.assertTrue(any('ignoring' in str(c) for c in pr.call_args_list))
    def test_invalid_default_does_not_crash(self):
        self.boot(self.withdef('nope')); self.assertFalse(os.path.exists(self.rdf))
    def test_models_unset_unchanged(self):
        open(self.rdf,'w').write('stale')
        with mock.patch.dict(os.environ,{'MODELS':''}): self.boot(self.withdef(A))
        self.assertFalse(os.path.exists(self.rdf)); self.assertEqual(self.guard.get_default_model(),'')

class Repo(unittest.TestCase):
    def test_repo_models_json_validates(self):
        reg=json.load(open(os.path.join(ROOT,'models.json')))
        self.assertEqual(cfginit.validate_registry(reg,list(reg['models'])+list(reg['presets'])),[])
        for mid,m in reg['models'].items(): self.assertTrue(m.get('note'),mid)
    def test_repo_media_entries(self):
        reg=json.load(open(os.path.join(ROOT,'models.json')));M=reg['models']
        co={k:v['media']['coexist'] for k,v in M.items() if 'media' in v}
        self.assertEqual(co,{'Qwen3-Omni-30B-A3B-Instruct-Q8_0':False,'Qwen3-Omni-30B-A3B-Instruct-Q4_K_M':True,
                             'LFM3-Omni-2B-Q8_0':True,'LFM3-Omni-2B-RP-Q8_0':True})   # F3=a: Q8 swaps; Q20a: Q4 sets
        with mock.patch.dict(os.environ,{}):
            for k in ('MEDIA_CTX','CACHE_TYPE_K','CACHE_TYPE_V'): os.environ.pop(k,None)
            self.assertEqual(cfginit.need_mm_mb(M['Qwen3-Omni-30B-A3B-Instruct-Q4_K_M']['media']),24131)   # 21,683 + 2,448 KV at 48k
            self.assertEqual(cfginit.need_mm_mb(M['Qwen3-Omni-30B-A3B-Instruct-Q8_0']['media']),38077)   # 37,261 at 32k + 816
        self.assertAlmostEqual(cfginit.need_mm_mb(M['LFM3-Omni-2B-Q8_0']['media']),3366,delta=1)
    def test_init_sh_fetches_models_json(self):
        src=open(os.path.join(ROOT,'init.sh')).read()
        self.assertTrue(re.search(r'for f in [^;]*\bmodels\.json\b[^;]*; do',src))
        self.assertIn('${REPO_REF:-main}',src)
    def test_editor_updates_models_json(self):
        self.assertIn("'models.json'",open(os.path.join(ROOT,'cfgedit.py')).read())

if __name__=='__main__': unittest.main()
