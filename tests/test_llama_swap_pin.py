"""T-F9: llama-swap pin and matrix routing keys. Pure file/subprocess, no network."""
import json,os,re,subprocess,sys,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
import cfginit
INIT=os.path.join(ROOT,'init.sh')
FIX=os.path.join(ROOT,'tests','fixtures','llama-swap-v277-routing-matrix.yaml')

def key_paths(text):
    """Dotted key paths of a block-style YAML mapping (no PyYAML on the box)."""
    paths,stack=set(),[]
    for line in text.splitlines():
        m=re.match(r'^( *)([A-Za-z0-9_.+-]+):(?:\s|$)',line)
        if not m or line.lstrip().startswith('#'): continue
        ind=len(m.group(1))
        while stack and stack[-1][0]>=ind: stack.pop()
        stack.append((ind,m.group(2))); paths.add('.'.join(k for _,k in stack))
    return paths

def pinned_tag(env=None):
    """Run init.sh's pin line in a clean shell and print LLAMA_SWAP_TAG."""
    line=next(l for l in open(INIT) if l.startswith('LLAMA_SWAP_TAG='))
    return subprocess.run(['bash','-c',line+'printf %s "$LLAMA_SWAP_TAG"'],env=env or {},capture_output=True,text=True,check=True).stdout

class MatrixKeys(unittest.TestCase):
    text=open(FIX).read()
    paths=key_paths(text)
    def test_fixture_names_pinned_tag(self):
        self.assertIn('/mostlygeek/llama-swap/%s/'%pinned_tag(),self.text)
    def test_router_use(self):
        self.assertIn('routing.router.use',self.paths)
        self.assertRegex(self.text,r'valid values:.*\bmatrix\b')
    def test_matrix_settings(self):
        for k in ('vars','evict_costs','sets'): self.assertIn('routing.router.settings.matrix.'+k,self.paths)
    def test_parser_nests(self):
        self.assertIn('routing.router.settings.matrix.sets.standard',self.paths)
        self.assertNotIn('routing.matrix',self.paths)

REPO=json.load(open(os.path.join(ROOT,'models.json')))
RP='gemma-4-12B-it-heretic-Q8_0';Q8='Qwen3-Omni-30B-A3B-Instruct-Q8_0';Q4='Qwen3-Omni-30B-A3B-Instruct-Q4_K_M'
LB='LFM3-Omni-2B-Q8_0';LR='LFM3-Omni-2B-RP-Q8_0'
def cfg(total_mb,ids=(RP,Q8,Q4,LB,LR)):
    rows=cfginit._registry_rows(REPO,list(ids))
    with mock.patch.dict(os.environ,{'VRAM_MB':''}),mock.patch.object(cfginit.subprocess,'run',side_effect=FileNotFoundError):
        return cfginit.build_config({'models':rows,'settings':{}},total_mb)[0]
def routing(text):
    """vars {name: id} and sets {name: [tokens]} of cfginit's routing block."""
    blk=text[text.index('\nrouting:'):] if '\nrouting:' in text else ''
    vars_=dict(re.findall(r"^          ([a-z0-9]+): '(.+)'$",blk,re.M))
    sets={k:re.findall(r'[A-Za-z0-9.@_-]+',v) for k,v in re.findall(r'^          (\w+): "(.*)"$',blk,re.M)}
    return vars_,sets

class CfginitMatrix(unittest.TestCase):
    """T-F9: cfginit's matrix block uses the pinned example's key paths and
    emits sets only for pairs that pass the static 2.3 check."""
    def test_key_paths_match_fixture(self):
        out=key_paths(cfg(49140));fix=MatrixKeys.paths
        for k in ('routing.router.use','routing.router.settings.matrix.vars',
                  'routing.router.settings.matrix.evict_costs','routing.router.settings.matrix.sets'):
            self.assertIn(k,out); self.assertIn(k,fix)
        # every routing key except the user-named leaves exists in the fixture
        for k in out:
            if k.startswith('routing.') and k.count('.')<=4: self.assertIn(k,fix,k)
        self.assertIn('    use: matrix',cfg(49140))
    def test_var_names_and_tokens(self):
        vars_,sets=routing(cfg(49140))
        for v in vars_: self.assertRegex(v,r'^[A-Za-z0-9.-]{1,32}$')
        for toks in sets.values(): self.assertTrue(set(toks)<=set(vars_),toks)   # no raw ids with @ or _
    def test_a6000_pairs(self):
        text=cfg(49140);vars_,sets=routing(text)
        self.assertEqual(sorted(vars_.values()),sorted([RP+'@co',Q4,LB,LR]))       # Q8 never coexists (F3=a)
        self.assertEqual(len(sets),1); toks=next(iter(sets.values()))
        self.assertEqual({vars_[t] for t in toks},{RP+'@co',Q4,LB,LR})
        self.assertIn('"CO_RESERVE_MB=%d"'%(cfginit.need_mm_mb(REPO['models'][Q4]['media'])+1024),text)  # Q18a: max need_mm + margin
        self.assertEqual(text.count("@co':"),1)
    def test_24gb_drops_q4(self):
        text=cfg(24576);vars_,_s=routing(text)
        self.assertNotIn(Q4,vars_.values()); self.assertIn(LB,vars_.values())
        self.assertIn('"CO_RESERVE_MB=%d"'%(cfginit.need_mm_mb(REPO['models'][LB]['media'])+1024),text)
    def test_no_sets_without_vram_or_media(self):
        for text in (cfg(None),cfg(49140,(RP,)),cfg(49140,(RP,Q8)),cfg(4096)):   # 4 GB: even LFM3 (3366+1024) misses 88%
            self.assertNotIn('routing:',text); self.assertNotIn('@co',text); self.assertNotIn('CO_RESERVE_MB',text)
    def test_media_entries_fixed_ctx_one_slot(self):
        text=cfg(49140);blk=text[text.index("  '%s':"%Q4):text.index("  '%s':"%LB)]
        self.assertIn('"CTX_SIZE=49152"',blk); self.assertIn('"PARALLEL=1"',blk)       # Qwen media.ctx 49152 (B1)
        self.assertIn('"CTX_SIZE=8192"',block(text,LB))                              # LFM3 keeps its own media.ctx
        self.assertNotIn('MEDIA_CTX',text)
        self.assertNotIn("%s-text'"%Q4,text); self.assertNotIn("%s@co'"%Q4,text)

def block(text,mid):
    i=text.index("  '%s':"%mid); j=text.find("\n  '",i+1)
    return text[i:j if j>0 else len(text)]

class CoReserveMargin(unittest.TestCase):
    """Run 2b fix: the @co reserve carries the RTR's 1024 MiB margin."""
    def test_margin_constants_agree(self):
        sys.path.insert(0,ROOT); import rtr
        self.assertEqual(cfginit.CO_MARGIN_MB,rtr.CO_MARGIN_MB); self.assertEqual(cfginit.CO_MARGIN_MB,1024)
    def test_reserve_is_need_plus_margin(self):
        need=cfginit.need_mm_mb(REPO['models'][Q4]['media'])
        self.assertEqual(need,21683+2448)   # Run 2b's 21,683 (no margin) + Qwen KV at ctx 49152, q8_0
        self.assertIn('"CO_RESERVE_MB=25155"',block(cfg(49140),RP+'@co'))
    def test_media_ctx_env_and_defaults(self):
        reg0=json.loads(json.dumps(REPO))
        for q in (Q4,Q8): del reg0['models'][q]['media']['ctx']      # Qwen's own media.ctx would win over the env
        with mock.patch.dict(os.environ,{'MEDIA_CTX':'16384'}):
            t=cfginit.build_config({'models':cfginit._registry_rows(reg0,[RP,Q8,Q4,LB,LR]),'settings':{}},49140)[0]; self.assertIn('"CTX_SIZE=16384"',block(t,Q4)); self.assertIn('"CO_RESERVE_MB=23523"',block(t,RP+'@co'))
        reg=json.loads(json.dumps(REPO)); reg['defaults']['media_ctx']=24576; del reg['models'][Q4]['media']['ctx']
        rows=cfginit._registry_rows(reg,[RP,Q4])
        with mock.patch.dict(os.environ,{'VRAM_MB':''}):
            t=cfginit.build_config({'models':rows,'settings':{}},49140)[0]
        self.assertIn('"CTX_SIZE=24576"',block(t,Q4)); self.assertIn('"CO_RESERVE_MB=%d"'%(21683+1224+1024),block(t,RP+'@co'))
        self.assertNotIn('MEDIA_CTX',t)

class ParallelPrecedence(unittest.TestCase):
    """Run 2b fix: an explicit container PARALLEL wins over per-model auto."""
    def text(self,env,rows_env=None):
        rows=cfginit._registry_rows(REPO,[RP,Q4])
        if rows_env: rows[0]['env'].update(rows_env)
        with mock.patch.dict(os.environ,dict({'VRAM_MB':''},**env)),mock.patch.object(cfginit.subprocess,'run',side_effect=FileNotFoundError):
            return cfginit.build_config({'models':rows,'settings':{}},49140)[0]
    def test_default_auto(self):
        with mock.patch.dict(os.environ,{}): os.environ.pop('PARALLEL',None); t=self.text({})
        self.assertIn('"PARALLEL=auto"',block(t,RP)); self.assertIn('"PARALLEL=auto"',block(t,RP+'@co'))
    def test_container_parallel_wins(self):
        t=self.text({'PARALLEL':'1'})
        for mid in (RP,RP+'-nomtp',RP+'-text',RP+'@co'):
            b=block(t,mid); self.assertIn('"PARALLEL=1"',b); self.assertNotIn('PARALLEL=auto',b)
        self.assertIn('"PARALLEL=1"',block(self.text({'PARALLEL':'2'}),Q4))   # media stays one slot
    def test_container_auto_or_junk_is_auto(self):
        for v in ('auto','','0','x'): self.assertIn('"PARALLEL=auto"',block(self.text({'PARALLEL':v}),RP),v)
    def test_model_parallel_wins_over_container(self):
        t=self.text({'PARALLEL':'1'},{'PARALLEL':'3'})
        b=block(t,RP); self.assertIn('"PARALLEL=3"',b); self.assertEqual(b.count('PARALLEL='),1)
    def test_registry_knobs(self):
        reg={'models':{RP:dict(REPO['models'][RP],parallel=2,auto_ctx_cap=65536,auto_slots_cap=1)}}
        self.assertEqual(cfginit.validate_registry(reg),[])
        env=cfginit._registry_rows(reg,[RP])[0]['env']
        self.assertEqual((env['PARALLEL'],env['AUTO_CTX_CAP'],env['AUTO_SLOTS_CAP']),('2','65536','1'))
        bad={'models':{RP:dict(REPO['models'][RP],parallel=-1,auto_ctx_cap='big')}}
        self.assertEqual(len(cfginit.validate_registry(bad)),2)
    def test_kv_calibration_knob(self):
        reg={'models':{RP:dict(REPO['models'][RP],kv_mib_per_1k=20.52)}}
        self.assertEqual(cfginit.validate_registry(reg),[])
        self.assertEqual(cfginit._registry_rows(reg,[RP])[0]['env']['KV_MIB_PER_1K'],'20.52')
        for v in (0,-1,'20',True):
            self.assertEqual(len(cfginit.validate_registry({'models':{RP:dict(REPO['models'][RP],kv_mib_per_1k=v)}})),1,v)
        # measured per model: not allowed in defaults
        self.assertEqual(len(cfginit.validate_registry(dict(reg,defaults={'kv_mib_per_1k':20}))),1)

class InitPin(unittest.TestCase):
    src=open(INIT).read()
    def test_bash_syntax(self): subprocess.run(['bash','-n',INIT],check=True)
    def test_default_is_exact_tag(self): self.assertRegex(pinned_tag(),r'^v\d+$')
    def test_env_override_wins(self): self.assertEqual(pinned_tag({'LLAMA_SWAP_TAG':'v1'}),'v1')
    def test_download_passes_tag(self):
        m=re.search(r'download_bin llama-swap \\\n(?:.*\\\n)*.*"\$LLAMA_SWAP_TAG"',self.src)
        self.assertTrue(m,'download_bin llama-swap must pass "$LLAMA_SWAP_TAG"')
    def test_pin_skips_latest_lookup(self):
        body=self.src[self.src.index('download_bin(){'):]
        self.assertRegex(body,r'if \[ -n "\$pin" \] && \[ "\$pin" != latest \]; then\n\s+tag="\$pin"')
    def test_version_logged_without_abort(self):
        self.assertRegex(self.src,r'if swver=\$\(timeout 10 llama-swap --version')

if __name__=='__main__': unittest.main()

class ImageTokenOverride(unittest.TestCase):
    """B1: per-model image_min/max_tokens (Qwen 576, ~576 vision tok/s frames); others keep defaults 1024."""
    def test_models_json_values(self):
        for q in (Q8,Q4):
            self.assertEqual((REPO['models'][q]['image_min_tokens'],REPO['models'][q]['image_max_tokens']),(576,576))
            self.assertEqual(REPO['models'][q]['media']['ctx'],49152)
        self.assertEqual((REPO['defaults']['image_min_tokens'],REPO['defaults']['image_max_tokens']),(1024,1024))
        self.assertEqual(cfginit.validate_registry(REPO,list(REPO['models'])),[])
        self.assertEqual(cfginit.MEDIA_CTX_DEFAULT,32768)
    def test_emitted_in_config(self):
        t=cfg(49140)
        for q in (Q4,Q8):
            self.assertIn('"IMAGE_MIN_TOKENS=576"',block(t,q)); self.assertIn('"IMAGE_MAX_TOKENS=576"',block(t,q))
            self.assertIn('"CTX_SIZE=49152"',block(t,q))
        for m in (RP,LB,LR):
            self.assertIn('"IMAGE_MIN_TOKENS=1024"',block(t,m)); self.assertIn('"IMAGE_MAX_TOKENS=1024"',block(t,m))
            self.assertNotIn('=576"',block(t,m))
    def test_need_mm_and_reserve(self):
        self.assertEqual(cfginit.media_kv_mb(REPO['models'][Q4]['media']),2448.0)
        self.assertEqual(cfginit.need_mm_mb(REPO['models'][Q4]['media']),24131)
        self.assertEqual(cfginit.need_mm_mb(REPO['models'][Q8]['media']),38077)
        self.assertIn('"CO_RESERVE_MB=25155"',block(cfg(49140),RP+'@co'))
    def test_bad_value_rejected(self):
        reg=json.loads(json.dumps(REPO)); reg['models'][Q4]['image_max_tokens']='576'
        self.assertTrue(cfginit.validate_registry(reg,[Q4]))
