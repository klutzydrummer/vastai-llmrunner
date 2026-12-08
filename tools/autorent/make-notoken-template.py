#!/usr/bin/env python3
"""make-notoken-template.py <source_hash> <new_name>

Copy a Vast template minus env entries whose NAME matches TOKEN|KEY|SECRET|PASS,
as a PRIVATE template (omitting --public makes it private). Prints only the new
hash and env key names, never values and never the template dict (it holds
docker_login_pass). The source template is only read. Refuses if the source
has a non-empty args_str (create template has no flag for it).

Verified (2026-12-08): `search templates 'hash_id=..' --raw` is a list of dicts with env
('-e A=B -p ..' string), image, tag, onstart, args_str, ssh_direct, use_ssh, jup_direct,
runtype, recommended_disk_space, private, name. `create template` flags: --name --image
--image_tag --env --ssh --direct --onstart-cmd --disk_space --desc --public.
UNVERIFIED: the create response shape (tries hash_id, template.hash_id, else lists our
templates by name via `search templates 'name=..'`, names+hash only).
"""
import json, os, shlex, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autorent as ar


def filter_env(env):
    toks = shlex.split(env or '')
    out, dropped, kept = [], [], []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == '-e' and i + 1 < len(toks):
            n = toks[i + 1].split('=', 1)[0]
            (dropped if ar.SECRET_RE.search(n) else kept).append(n)
            if not ar.SECRET_RE.search(n):
                out += [t, toks[i + 1]]
            i += 2
            continue
        out.append(t); i += 1
    return ' '.join(shlex.quote(x) for x in out), sorted(kept), sorted(dropped)


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr); return 2
    src_hash, name = argv[1], argv[2]
    try:
        tpls = ar.vjson('search', 'templates', 'hash_id=%s' % src_hash, '--raw')
        if isinstance(tpls, dict):
            tpls = [tpls]
        if not tpls:
            print('source template not found', file=sys.stderr); return 2
        t = tpls[0]
        if str(t.get('args_str') or '').strip():
            print('REFUSED: source template has non-empty args_str; create template has no flag for it', file=sys.stderr)
            return 4
        env, kept, dropped = filter_env(t.get('env') if isinstance(t.get('env'), str) else '')
        cmd = ['create', 'template', '--name', name, '--image', str(t.get('image', '')), '--env', env]
        for flag, key in (('--image_tag', 'tag'), ('--onstart-cmd', 'onstart')):
            if t.get(key) not in (None, ''):
                cmd += [flag, str(t[key])]
        dsk = t.get('recommended_disk_space') or t.get('disk_space')
        if dsk:
            cmd += ['--disk_space', str(dsk)]
        if t.get('ssh_direct') or t.get('use_ssh') or t.get('runtype') in ('ssh', 'ssh_direc', 'ssh_proxy'):
            cmd.append('--ssh')
            if t.get('ssh_direct'):
                cmd.append('--direct')
        cmd.append('--raw')
        r = json.loads(ar.vast(*cmd))
        new = None
        if isinstance(r, dict):
            new = r.get('hash_id') or (r.get('template') or {}).get('hash_id')
        if not new:
            print('created; find hash via search templates')
            mine = ar.vjson('search', 'templates', 'name=%s' % name, '--raw')
            for m in mine if isinstance(mine, list) else []:
                if m.get('name') == name:
                    print('template: name=%s hash=%s' % (m.get('name'), m.get('hash_id')))
    except ar.Fail as e:
        print(e.msg, file=sys.stderr); return 2
    except (ValueError, TypeError):
        print('unparseable vastai output (withheld)', file=sys.stderr); return 2
    if new:
        print('new template hash: %s' % new)
    print('kept env key names: %s' % ','.join(kept))
    print('dropped env key names: %s' % ','.join(dropped))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
