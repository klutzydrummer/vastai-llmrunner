#!/usr/bin/env python3
"""Unattended "cheapest offer under the cap" renter for llmrunner. Stdlib only.

Exit codes: 0 ok, 2 usage/profile, 3 cap problem, 4 pre-create gate,
5 post-create env gate, 6 inet_down_cost mismatch, 7 dead-man arm failed.
Never prints/logs create output (it holds instance_api_key) or env values.
"""
import argparse, datetime, json, os, re, shlex, subprocess, sys, time, tomllib

SECRET_RE = re.compile(r'TOKEN|KEY|SECRET|PASS', re.I)
HERE = os.path.dirname(os.path.abspath(__file__))
ARM = os.environ.get('ARM_DEADMAN') or os.path.join(HERE, '..', 'deadman', 'arm-deadman.sh')


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(msg); self.code = code; self.msg = msg


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def vast(*args, check=True):
    """Run vastai; return stdout. Failure messages never include stdout."""
    cmd = shlex.split(os.environ.get('VASTAI', 'vastai')) + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise Fail(2, 'vastai %s failed (rc=%d)' % (' '.join(args[:2]), p.returncode))
    return p.stdout


def vjson(*args):
    try:
        return json.loads(vast(*args))
    except json.JSONDecodeError:
        raise Fail(2, 'vastai %s: unparseable output' % ' '.join(args[:2]))


def env_names(env):
    """Key NAMES from a '-e A=B -p ..' string, or a dict/list form."""
    if isinstance(env, dict):
        return sorted(env)
    if isinstance(env, list):
        return sorted(str(e[0]) if isinstance(e, (list, tuple)) else str(e).split('=', 1)[0] for e in env)
    toks = shlex.split(env or '')
    names = []
    for i, t in enumerate(toks):
        if t == '-e' and i + 1 < len(toks):
            names.append(toks[i + 1].split('=', 1)[0])
        elif t.startswith('-e') and len(t) > 2 and not t.startswith('--'):
            names.append(t[2:].split('=', 1)[0])
    return sorted(names)


def bad_names(names):
    return sorted(n for n in names if SECRET_RE.search(n))


def load_profile(path):
    with open(path, 'rb') as f:
        p = tomllib.load(f)
    for k in ('query', 'storage_gb', 'download_gb', 'deadman_minutes', 'cap_usd',
              'template_hash', 'env', 'disk', 'label'):
        if k not in p:
            raise Fail(2, 'profile missing key: %s' % k)
    p.setdefault('allowance_gb', 2); p.setdefault('poll_minutes', 15)
    p.setdefault('window_hours', 6); p.setdefault('extra_usd', 0.01)
    p.setdefault('deadman2_extra_minutes', 2)
    return p


def worst(o, p):
    return (o['dph_total'] * p['deadman_minutes'] / 60.0
            + o.get('inet_down_cost', 0) * (p['download_gb'] + p['allowance_gb']) + p['extra_usd'])


def rel(o):
    return o.get('reliability2', o.get('reliability', 0)) or 0


def rank(offers, p):
    c = [(worst(o, p), o) for o in offers]
    c.sort(key=lambda t: (t[0], -rel(t[1])))
    return c


def show_table(cands):
    log('top candidates (worst_usd, offer, gpu, dph, $/GB down, rel, where):')
    for w, o in cands[:5]:
        log('  $%.4f  #%s  %s  dph=%.4f  down=%.5f  rel=%.3f  %s' % (
            w, o.get('id'), o.get('gpu_name', '?'), o['dph_total'], o.get('inet_down_cost', 0),
            rel(o), o.get('geolocation', '?')))


def find_offer(p, args):
    deadline = time.time() + p['window_hours'] * 3600
    cheapest = None
    while True:
        offers = vjson('search', 'offers', p['query'], '--storage', str(p['storage_gb']), '--raw')
        cands = rank(offers, p)
        if cands:
            show_table(cands)
            if cheapest is None or cands[0][0] < cheapest:
                cheapest = cands[0][0]
            fit = [c for c in cands if c[0] <= p['cap_usd']]
            if fit:
                return fit[0]
        else:
            log('no offers match the query')
        if time.time() + p['poll_minutes'] * 60 >= deadline or args.once:
            if cheapest is None:
                raise Fail(3, 'CAP-PROBLEM: no offers at all within window; cap $%.2f' % p['cap_usd'])
            raise Fail(3, 'CAP-PROBLEM: cheapest worst-case $%.4f > cap $%.2f' % (cheapest, p['cap_usd']))
        log('nothing fits cap $%.2f (cheapest $%s); retry in %s min' % (
            p['cap_usd'], '%.4f' % cheapest if cheapest else '-', p['poll_minutes']))
        time.sleep(p['poll_minutes'] * 60)


def template_gate(p):
    bad = bad_names(env_names(p['env']))
    if bad:
        raise Fail(4, 'REFUSED: profile env contains secret-like names: %s' % ','.join(bad))
    tpls = vjson('search', 'templates', 'hash_id=%s' % p['template_hash'], '--raw')
    if isinstance(tpls, dict):
        tpls = [tpls]
    if not tpls:
        raise Fail(4, 'REFUSED: template %s not found' % p['template_hash'])
    names = env_names(tpls[0].get('env'))
    bad = bad_names(names)
    if bad:
        raise Fail(4, 'REFUSED: template env has secret-like names: %s' % ','.join(bad))
    log('template gate ok; env key names: %s' % ','.join(names))


def instance_obj(iid):
    d = vjson('show', 'instance', str(iid), '--raw')
    if isinstance(d, list):
        d = d[0] if d else {}
    return d


def destroy(iid):
    for _ in range(3):
        vast('destroy', 'instance', str(iid), '-y', check=False)
        try:
            gone = not any(str(x.get('id')) == str(iid) for x in json.loads(vast('show', 'instances', '--raw', check=False) or '[]'))
        except (json.JSONDecodeError, AttributeError):
            gone = False
        if gone:
            log('instance %s destroyed (confirmed gone)' % iid)
            return True
        time.sleep(1)
    log('WARNING: could not confirm instance %s gone; dead-man must still fire' % iid)
    return False


def arm(iid, p, t0):
    def run(when, prefix=None):
        env = dict(os.environ)
        if prefix:
            env['UNIT_PREFIX'] = prefix
        r = subprocess.run([ARM, str(iid), when], capture_output=True, text=True, env=env)
        return r.returncode == 0
    d2 = (t0 + datetime.timedelta(minutes=p['deadman_minutes'] + p['deadman2_extra_minutes'])
          ).strftime('%Y-%m-%d %H:%M:%S')
    return run('+%d' % p['deadman_minutes']) and run(d2, 'vast-deadman2')


def ports_of(inst):
    return inst.get('ports') or {}


def post_create(iid, offer, w, p, t0, args):
    def kill(code, msg):
        destroy(iid)
        f = Fail(code, msg); f.destroyed = True
        return f
    # post-create gate: the profile env has names, so the instance must show them
    names = []
    t_end = time.time() + args.gate_window
    while True:
        names = env_names(instance_obj(iid).get('extra_env'))
        if names or time.time() >= t_end:
            break
        time.sleep(args.gate_interval)
    inst = instance_obj(iid)
    names = env_names(inst.get('extra_env')) or names
    if not names:
        log('post-create gate: extra_env empty/missing after %ss; destroying' % args.gate_window)
        raise kill(5, 'POST-CREATE REFUSED: extra_env not visible')
    bad = bad_names(names)
    if bad:
        log('post-create gate: secret-like env names %s; destroying' % ','.join(bad))
        raise kill(5, 'POST-CREATE REFUSED: env key names: %s' % ','.join(names))
    idc = inst.get('inet_down_cost')
    if idc is not None and idc > offer.get('inet_down_cost', 0) + 1e-9:
        log('inet_down_cost %s > offer %s; destroying' % (idc, offer.get('inet_down_cost')))
        raise kill(6, 'inet_down_cost mismatch: instance %s > offer %s' % (idc, offer.get('inet_down_cost')))
    log('post-create gate ok; env key names: %s' % ','.join(names))
    if not arm(iid, p, t0):
        log('dead-man arming failed; destroying')
        raise kill(7, 'dead-man arm failed')
    log('dead-man armed (+%d min, backup +%d min)' % (
        p['deadman_minutes'], p['deadman_minutes'] + p['deadman2_extra_minutes']))
    state = {'id': iid, 'offer_id': offer['id'], 'gpu': offer.get('gpu_name'),
             'dph': offer['dph_total'], 'inet_down_cost': offer.get('inet_down_cost'),
             'worst_usd': round(w, 6), 'T0': t0.strftime('%Y-%m-%dT%H:%M:%SZ'),
             'deadline': (t0 + datetime.timedelta(minutes=p['deadman_minutes'])).strftime('%Y-%m-%dT%H:%M:%SZ'),
             'ssh_host': None, 'ssh_port': None, 'ports': {}}
    end = time.time() + args.port_wait_seconds
    while True:
        try:
            i = instance_obj(iid)
        except Fail:  # armed now: a flaky query must not fail the run
            i = {}
        pm = ports_of(i)
        hp = lambda k: ((pm.get(k) or [{}])[0] or {}).get('HostPort')
        if pm and hp('22/tcp') and i.get('public_ipaddr'):
            state.update(ssh_host=i['public_ipaddr'], ssh_port=hp('22/tcp'), ports=pm,
                         ssh={'host': i['public_ipaddr'], 'port': hp('22/tcp')},
                         port_5000=hp('5000/tcp'), port_5005=hp('5005/tcp'))
            break
        if time.time() >= end:
            log('ports not mapped yet; state written without them')
            break
        time.sleep(10)
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--once', action='store_true', help='single search, no polling')
    ap.add_argument('--out')
    ap.add_argument('--port-wait-seconds', type=float, default=600)
    ap.add_argument('--gate-window', type=float, default=60)
    ap.add_argument('--gate-interval', type=float, default=5)
    args = ap.parse_args(argv)
    try:
        return run(args)
    except Fail as e:
        print(e.msg, file=sys.stderr)
        return e.code


def run(args):
    p = load_profile(args.profile)
    out = args.out or os.path.expanduser('~/.cache/vast-runners-pirp/autorent-%s.json' % p['label'])
    template_gate(p)
    w, offer = find_offer(p, args)
    log('CHOICE: offer #%s %s dph=%.4f worst=$%.4f (cap $%.2f)' % (
        offer['id'], offer.get('gpu_name', '?'), offer['dph_total'], w, p['cap_usd']))
    if args.dry_run:
        log('dry-run: not creating')
        return 0
    raw = vast('create', 'instance', str(offer['id']), '--template_hash', p['template_hash'],
               '--disk', str(p['disk']), '--label', p['label'], '--env', p['env'], '--raw')
    try:
        iid = int(json.loads(raw)['new_contract'])
    except (ValueError, KeyError, TypeError):
        raise Fail(2, 'create failed (output withheld)')
    del raw
    t0 = datetime.datetime.now(datetime.timezone.utc)
    log('created instance %d' % iid)
    try:
        state = post_create(iid, offer, w, p, t0, args)
    except BaseException as e:  # incl. KeyboardInterrupt: never leave a rented, unguarded box
        if not isinstance(e, Fail):
            log('error before dead-man armed (%s); destroying instance %d' % (type(e).__name__, iid))
        if not getattr(e, 'destroyed', False):
            destroy(iid)
        if isinstance(e, (Fail, KeyboardInterrupt, SystemExit)):
            raise
        raise Fail(2, 'post-create error (%s); instance destroyed' % type(e).__name__)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(state, f, indent=1)
    os.chmod(out, 0o600)
    log('state written: %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
