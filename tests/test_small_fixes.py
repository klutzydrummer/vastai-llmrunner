"""G2 small fixes: ssh self-heal in init.sh, HF_TOKEN kept out of config.yaml,
RTR llama_build under LD_LIBRARY_PATH."""
import json,os,stat,subprocess,sys,tempfile,unittest
from unittest import mock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,'tools','fakeserve')); sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,'tests'))
import cfginit,rtr
from test_downloads import load_serve

TOKEN='hf_FAKEtoken0123456789'

class SshSelfHeal(unittest.TestCase):
    def setUp(self):
        self.sh=open(os.path.join(ROOT,'init.sh')).read()
        f=self.sh[self.sh.index('ssh_selfheal(){'):]; self.fn=f[:f.index('\n}\n')+3]
    def test_runs_first(self):
        call=self.sh.index('\nssh_selfheal\n')
        for later in ('case "$(uname -m)"','die "unsupported','\nmain\n','update_scripts ||'):
            self.assertLess(call,self.sh.index(later),later)
    def test_every_step_guarded(self):
        for cmd in ('chmod 755 "$r"','mkdir -p "$r/.ssh"','chmod 700 "$r/.ssh"',
                    'chmod 600 "$r/.ssh/authorized_keys"','chown -R root:root "$r/.ssh"'):
            line=[l for l in self.fn.splitlines() if cmd in l]; self.assertEqual(len(line),1,cmd)
            self.assertTrue(line[0].rstrip().endswith('|| true'),cmd)
    def run_fn(self,root):
        return subprocess.run(['bash','-c','set -euo pipefail\n'+self.fn+'ssh_selfheal\necho ok'],
                              env=dict(os.environ,SSH_SELFHEAL_ROOT=root),capture_output=True,text=True)
    def test_fixes_modes(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d,'.ssh')); k=os.path.join(d,'.ssh','authorized_keys')
            open(k,'w').write('ssh-ed25519 AAAA x\n')
            os.chmod(k,0o666); os.chmod(os.path.join(d,'.ssh'),0o777); os.chmod(d,0o777)
            r=self.run_fn(d)   # not root here: chown fails and must not abort
            self.assertEqual((r.returncode,r.stdout.strip()),(0,'ok'),r.stderr)
            mode=lambda p: stat.S_IMODE(os.stat(p).st_mode)
            self.assertEqual((mode(d),mode(os.path.join(d,'.ssh')),mode(k)),(0o755,0o700,0o600))
    def test_missing_key_and_dir_never_abort(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.run_fn(os.path.join(d,'nope'))
            self.assertEqual((r.returncode,r.stdout.strip()),(0,'ok'),r.stderr)

class HfTokenOutOfConfig(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.mkdtemp(); self.tok=os.path.join(self.d,'hf_token'); self.params=os.path.join(self.d,'params.json')
        for k,v in (('PARAMS_FILE',self.params),('HF_TOKEN_FILE',self.tok),('REGISTRY_FILE',os.path.join(self.d,'none.json'))):
            p=mock.patch.object(cfginit,k,v); p.start(); self.addCleanup(p.stop)
        e=mock.patch.dict(os.environ,{},clear=False); e.start(); self.addCleanup(e.stop)
        for k in ('MODELS','IMAGE_MODELS','HF_TOKEN','MODEL_URL_2'): os.environ.pop(k,None)
        os.environ['MODEL_URL']='https://h.co/a/m-Q8_0.gguf'; os.environ['MMPROJ_URL']='https://h.co/a/mmproj.gguf'
    def gen(self):
        p=cfginit.load_params(); cfg,_n=cfginit.build_config(p); cfginit.write_secrets(p); return cfg
    def mode(self,p): return stat.S_IMODE(os.stat(p).st_mode)
    def test_env_token_not_in_config(self):
        os.environ['HF_TOKEN']=TOKEN; os.environ['DOWNLOADER']='hf'
        cfg=self.gen()
        self.assertNotIn(TOKEN,cfg); self.assertNotIn('HF_TOKEN',cfg)
        self.assertIn('"DOWNLOADER=hf"',cfg)                                   # other settings still pass
        self.assertEqual(open(self.tok).read().strip(),TOKEN); self.assertEqual(self.mode(self.tok),0o600)
    def test_params_json_token_not_in_config(self):
        cfginit.save_params({'models':[{'model_url':'https://h.co/a/m-Q8_0.gguf'}],'settings':{'HF_TOKEN':TOKEN}})
        self.assertEqual(self.mode(self.params),0o600)                          # params.json carries it, so 0600
        cfg=self.gen(); self.assertNotIn(TOKEN,cfg)
        self.assertEqual(open(self.tok).read().strip(),TOKEN)
    def test_ui_token_beats_env(self):
        os.environ['HF_TOKEN']='hf_env'
        cfginit.save_params({'models':[{'model_url':'https://h.co/a/m-Q8_0.gguf'}],'settings':{'HF_TOKEN':TOKEN}})
        self.gen(); self.assertEqual(open(self.tok).read().strip(),TOKEN)
    def test_no_token_no_file(self):
        open(self.tok,'w').write('stale\n')
        cfg=self.gen(); self.assertFalse(os.path.exists(self.tok)); self.assertNotIn('HF_TOKEN',cfg)
        self.gen()                                                              # absent file: still fine
    def test_serve_sees_token(self):
        os.environ['HF_TOKEN']=TOKEN; self.gen(); del os.environ['HF_TOKEN']
        ns=load_serve(self.d,{'HF_TOKEN_FILE':self.tok}); self.assertEqual(ns['HF_TOKEN'],TOKEN)
    def test_serve_env_fallback_and_none(self):
        ns=load_serve(self.d,{'HF_TOKEN_FILE':self.tok,'HF_TOKEN':'hf_inherited'}); self.assertEqual(ns['HF_TOKEN'],'hf_inherited')
        ns=load_serve(self.d,{'HF_TOKEN_FILE':self.tok}); self.assertEqual(ns['HF_TOKEN'],'')
    def test_embed_sees_token(self):
        import embed
        cfginit.write_secrets({'settings':{'HF_TOKEN':TOKEN}})
        with mock.patch.dict(os.environ,{'HF_TOKEN_FILE':self.tok}): self.assertEqual(embed.hf_token(),TOKEN)
    def test_cfgedit_writes_secrets(self):
        src=open(os.path.join(ROOT,'cfgedit.py')).read()
        self.assertEqual(src.count('cfginit.write_secrets(params)'),2)        # /params and /params/reset

class LlamaBuild(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rtr.parse_build('version: 1.1.0-dev (build 12826, commit 8e23278c7)'),'b12826 (8e23278c7)')
        self.assertEqual(rtr.parse_build('version: 9999 (build 77)'),'b77')
        for t in ('',None,'error while loading shared libraries: libllama-server-impl.so','version: 9999 (fake)'):
            self.assertIsNone(rtr.parse_build(t))
    def test_env_prepends_dir(self):
        self.assertEqual(rtr.build_env('/app/llama-server',{'LD_LIBRARY_PATH':'/usr/local/cuda/lib64'})['LD_LIBRARY_PATH'],
                         '/app:/usr/local/cuda/lib64')
        self.assertEqual(rtr.build_env('/app/llama-server',{})['LD_LIBRARY_PATH'],'/app')
    def wrapper(self,d):
        exe=os.path.join(d,'llama-server')
        open(exe,'w').write(f'#!/bin/sh\nFAKE_REQUIRE_LIBDIR={d} exec {sys.executable} '
                            f'{os.path.join(ROOT,"tools","fakeserve","fake_llama_server.py")} "$@"\n')
        os.chmod(exe,0o755); return exe
    def test_fake_needs_libdir_and_rtr_sets_it(self):
        with tempfile.TemporaryDirectory() as d:
            exe=self.wrapper(d); env=dict(os.environ); env.pop('LD_LIBRARY_PATH',None)
            r=subprocess.run([exe,'--version'],capture_output=True,text=True,env=env)
            self.assertEqual(r.returncode,127); self.assertIn('libllama-server-impl.so',r.stderr)  # the Run 2b null
            with mock.patch.dict(os.environ,{'LD_LIBRARY_PATH':'/keep/me'}):
                self.assertEqual(rtr.llama_build(exe),'b12826 (8e23278c7)')
    def test_failure_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            exe=os.path.join(d,'llama-server'); open(exe,'w').write('#!/bin/sh\necho "version: x (build 5)"\nexit 3\n'); os.chmod(exe,0o755)
            self.assertIsNone(rtr.llama_build(exe))
            self.assertIsNone(rtr.llama_build(os.path.join(d,'missing')))

if __name__=='__main__': unittest.main()
