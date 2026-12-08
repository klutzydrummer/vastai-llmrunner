"""autorent against a fake vastai (tools/autorent/fakevast.py)."""
import io, json, os, stat, subprocess, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AR = os.path.join(ROOT, 'tools', 'autorent')
FAKE = os.path.join(AR, 'fakevast.py')
FARM = os.path.join(AR, 'fakearm.sh')

def mkd():
    base = os.path.expanduser('~/.cache/vast-runners-pirp')
    try:
        os.makedirs(base, exist_ok=True)
    except OSError:
        base = None  # unwritable (sandbox): system temp, like the repo's other tests
    return tempfile.mkdtemp(prefix='autorent-', dir=base)

def offer(i, dph, cost=0.01, rel=0.99):
    return {'id': i, 'dph_total': dph, 'inet_down_cost': cost, 'reliability2': rel,
            'gpu_name': 'A40', 'geolocation': 'X'}

GOOD_INST = {'extra_env': {'FOO': '1'}, 'inet_down_cost': 0.01, 'public_ipaddr': '1.2.3.4',
             'ports': {'22/tcp': [{'HostPort': '1234'}], '5000/tcp': [{'HostPort': '40000'}],
                       '5005/tcp': [{'HostPort': '40005'}]}}
PROFILE = '''query = "gpu_ram>=44"
storage_gb = 45
download_gb = 10
deadman_minutes = 60
cap_usd = %s
template_hash = "H"
disk = 45
label = "t"
poll_minutes = 0.001
window_hours = %s
extra_usd = 0.01
env = "%s"
'''

class T(unittest.TestCase):
    def setUp(self):
        self.d = mkd()

    def run_ar(self, scn, cap=1.0, window=0.0005, env='-e FOO=1', args=('--port-wait-seconds', '0', '--gate-window', '0.3', '--gate-interval', '0.1'), **extra):
        scn.setdefault('instance', GOOD_INST)
        json.dump(scn, open(self.d + '/scn.json', 'w'))
        prof = self.d + '/p.toml'
        open(prof, 'w').write(PROFILE % (cap, window, env))
        e = dict(os.environ, FAKE_DIR=self.d, VASTAI=sys.executable + ' ' + FAKE, ARM_DEADMAN=FARM, **extra)
        r = subprocess.run([sys.executable, os.path.join(AR, 'autorent.py'), '--profile', prof,
                            '--out', self.d + '/state.json', *args], capture_output=True, text=True, env=e)
        self.out = r.stdout + r.stderr
        return r.returncode

    def calls(self):
        return open(self.d + '/calls').read()

    def test_pick_cheapest(self):
        rc = self.run_ar({'offers': [[offer(1, 0.5), offer(2, 0.2), offer(3, 0.2, rel=0.999)]]})
        self.assertEqual(rc, 0, self.out)
        self.assertIn('create instance 3 ', self.calls())  # tie: higher reliability
        st = json.load(open(self.d + '/state.json'))
        self.assertEqual(st['id'], 777); self.assertEqual(st['offer_id'], 3)
        self.assertEqual(stat.S_IMODE(os.stat(self.d + '/state.json').st_mode), 0o600)
        self.assertEqual(st['ssh_port'], '1234'); self.assertEqual(st['ssh_host'], '1.2.3.4')
        self.assertEqual(st['port_5000'], '40000'); self.assertEqual(st['port_5005'], '40005')
        arm = open(self.d + '/arm').read().splitlines()
        self.assertEqual(arm[0], '777 +60 vast-deadman'); self.assertTrue(arm[1].endswith('vast-deadman2'))

    def test_create_output_never_logged(self):
        self.run_ar({'offers': [[offer(1, 0.2)]]})
        self.assertNotIn('SECRETAPIKEY123', self.out)
        self.assertNotIn('SECRETAPIKEY123', open(self.d + '/state.json').read())

    def test_dry_run(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]]}, args=('--dry-run',))
        self.assertEqual(rc, 0, self.out)
        self.assertIn('CHOICE', self.out); self.assertNotIn('create instance', self.calls())

    def test_cap_problem_polls(self):
        rc = self.run_ar({'offers': [[offer(1, 5.0)], [offer(1, 3.0)], [offer(1, 4.0)]]}, cap=0.4, window=0.0003)
        self.assertEqual(rc, 3)
        self.assertRegex(self.out, r'CAP-PROBLEM: cheapest worst-case \$\d')
        self.assertGreaterEqual(self.calls().count('search offers'), 2)
        self.assertNotIn('create instance', self.calls())

    def test_template_gate(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'tpl_env': '-e HF_TOKEN=abc123 -e A=1'})
        self.assertEqual(rc, 4); self.assertNotIn('abc123', self.out)
        self.assertNotIn('create instance', self.calls())

    def test_profile_env_gate(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]]}, env='-e my_secret=zzz')
        self.assertEqual(rc, 4); self.assertNotIn('zzz', self.out)

    def test_post_create_token_destroys(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'instance': dict(GOOD_INST, extra_env=[['CLOUDFLARE_TOKEN', 'v4lue'], ['A', 'b']])})
        self.assertEqual(rc, 5); self.assertIn('destroy instance 777 -y', self.calls())
        self.assertNotIn('v4lue', self.out)
        self.assertIn('CLOUDFLARE_TOKEN', self.out)

    def test_dcost_mismatch_destroys(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'instance': dict(GOOD_INST, inet_down_cost=0.5)})
        self.assertEqual(rc, 6); self.assertIn('destroy instance 777 -y', self.calls())

    def test_arm_fail_destroys(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]]}, FAKE_ARM_FAIL='1')
        self.assertEqual(rc, 7); self.assertIn('destroy instance 777 -y', self.calls())
        self.assertFalse(os.path.exists(self.d + '/state.json'))

    def test_garbage_show_instance_destroys(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'instance_raw': 'not json {{'})
        self.assertNotEqual(rc, 0); self.assertIn('destroy instance 777 -y', self.calls())
        self.assertFalse(os.path.exists(self.d + '/arm'))

    def test_unexpected_exception_destroys(self):
        rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'instance': {'extra_env': {'A': '1'}, 'inet_down_cost': 'x'}})
        self.assertNotEqual(rc, 0); self.assertIn('destroy instance 777 -y', self.calls())

    def test_missing_extra_env_destroys(self):
        for inst in (dict(GOOD_INST, extra_env=None), dict(GOOD_INST, extra_env={}), {'inet_down_cost': 0.01}):
            if os.path.exists(self.d + '/calls'): os.remove(self.d + '/calls')
            if os.path.exists(self.d + '/gone'): os.remove(self.d + '/gone')
            rc = self.run_ar({'offers': [[offer(1, 0.2)]], 'instance': inst})
            self.assertEqual(rc, 5, self.out); self.assertIn('destroy instance 777 -y', self.calls())
            self.assertGreater(self.calls().count('show instance 777'), 2)  # re-queried

    def test_backup_deadman_time(self):
        import datetime
        sys.path.insert(0, AR); import autorent
        t0 = datetime.datetime(2026, 12, 8, 10, 0, 0, tzinfo=datetime.timezone.utc)
        cmds = []
        orig = subprocess.run
        autorent.subprocess.run = lambda c, **k: (cmds.append((c[-2:], k['env'].get('UNIT_PREFIX'))), subprocess.CompletedProcess(c, 0))[1]
        try:
            self.assertTrue(autorent.arm(5, {'deadman_minutes': 35, 'deadman2_extra_minutes': 2}, t0))
        finally:
            autorent.subprocess.run = orig
        self.assertEqual(cmds, [(['5', '+35'], None), (['5', '2026-12-08 10:37:00'], 'vast-deadman2')])

class Tpl(unittest.TestCase):
    def test_make_notoken(self):
        d = mkd()
        json.dump({'tpl_env': '-p 22:22 -e HF_TOKEN=sekret1 -e A=1 -e Cloudflare_Key=sekret2', 'offers': [[]]}, open(d + '/scn.json', 'w'))
        e = dict(os.environ, FAKE_DIR=d, VASTAI=sys.executable + ' ' + FAKE)
        r = subprocess.run([sys.executable, os.path.join(AR, 'make-notoken-template.py'), 'H', 'new'],
                           capture_output=True, text=True, env=e)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('NEWHASH', r.stdout); self.assertNotIn('sekret', r.stdout + r.stderr)
        calls = open(d + '/calls').read()
        self.assertNotIn('--private', calls); self.assertNotIn('--public', calls); self.assertNotIn('LOGINPASS', calls); self.assertNotIn('HF_TOKEN', calls); self.assertIn('A=1', calls)
        self.assertNotIn('destroy', calls)





class Tpl2(unittest.TestCase):
    def run_tpl(self, scn):
        d = mkd(); json.dump(scn, open(d + '/scn.json', 'w'))
        e = dict(os.environ, FAKE_DIR=d, VASTAI=sys.executable + ' ' + FAKE)
        r = subprocess.run([sys.executable, os.path.join(AR, 'make-notoken-template.py'), 'H', 'new'],
                           capture_output=True, text=True, env=e)
        return r, open(d + '/calls').read()

    def test_args_str_refused(self):
        r, calls = self.run_tpl({'tpl_extra': {'args_str': '--foo'}})
        self.assertNotEqual(r.returncode, 0); self.assertNotIn('create template', calls)

    def test_hash_fallback_no_secret_leak(self):
        r, calls = self.run_tpl({'create_tpl_resp': {'success': True}})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn('LOGINPASS', r.stdout + r.stderr)

if __name__ == '__main__':
    unittest.main()
