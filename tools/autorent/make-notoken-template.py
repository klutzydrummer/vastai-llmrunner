#!/usr/bin/env python3
"""make-notoken-template.py <source_hash> <new_name>

Copy a Vast template minus env entries whose NAME matches TOKEN|KEY|SECRET|PASS,
as a PRIVATE template. Prints only the new hash and kept env key names (never
values). The source template is only read.

UNVERIFIED CLI shape (no network when written; check `vastai create template --help`):
  vastai create template --name NAME --image IMG [--image_tag TAG] --env ENVSTR
      [--onstart-cmd CMD] [--disk_space GB] [--ssh|--jupyter] [--direct]
      [--args_str ARGS] --private --raw
The template field names read from `search templates --raw` (image, tag, env,
onstart, args_str, disk_space, runtype/ssh_direct, hash_id) are likewise
UNVERIFIED; the env field is assumed to be the '-e A=B -p X:Y' string.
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
        env, kept, dropped = filter_env(t.get('env') if isinstance(t.get('env'), str) else '')
        cmd = ['create', 'template', '--name', name, '--image', str(t.get('image', '')), '--env', env, '--private']
        for flag, key in (('--image_tag', 'tag'), ('--onstart-cmd', 'onstart'), ('--disk_space', 'disk_space'),
                          ('--args_str', 'args_str')):
            if t.get(key) not in (None, ''):
                cmd += [flag, str(t[key])]
        if t.get('ssh_direct') or t.get('runtype') in ('ssh', 'ssh_direc', 'ssh_proxy'):
            cmd += ['--ssh', '--direct']
        cmd.append('--raw')
        r = json.loads(ar.vast(*cmd))
    except ar.Fail as e:
        print(e.msg, file=sys.stderr); return 2
    except (ValueError, TypeError):
        print('unparseable vastai output (withheld)', file=sys.stderr); return 2
    new = (r.get('template') or r).get('hash_id') or r.get('hash_id')
    print('new template hash: %s' % new)
    print('kept env key names: %s' % ','.join(kept))
    print('dropped env key names: %s' % ','.join(dropped))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
