#!/usr/bin/env python3
"""Fake vastai for autorent tests. State dir $FAKE_DIR; scenario in $FAKE_DIR/scn.json.
Logs every argv to $FAKE_DIR/calls (never create stdout)."""
import json, os, sys
D = os.environ['FAKE_DIR']
scn = json.load(open(D + '/scn.json'))
a = sys.argv[1:]
open(D + '/calls', 'a').write(' '.join(a) + '\n')
k = ' '.join(a[:2])
if k == 'search offers':
    n = int(open(D + '/n').read()) if os.path.exists(D + '/n') else 0
    open(D + '/n', 'w').write(str(n + 1))
    seq = scn['offers']
    print(json.dumps(seq[min(n, len(seq) - 1)]))
elif k == 'search templates':
    print(json.dumps([dict({'hash_id': 'H', 'name': 'new', 'image': 'img', 'tag': 't1', 'args_str': '', 'docker_login_pass': 'LOGINPASS', 'env': scn.get('tpl_env', '-p 22:22 -e FOO=1')}, **scn.get('tpl_extra', {}))]))
elif k == 'create instance':
    print(json.dumps({'success': True, 'new_contract': 777, 'instance_api_key': 'SECRETAPIKEY123'}))
elif k == 'show instance':
    print(scn['instance_raw'] if 'instance_raw' in scn else json.dumps(scn['instance']))
elif k == 'show instances':
    print('[]' if os.path.exists(D + '/gone') else '[{"id": 777}]')
elif k == 'destroy instance':
    open(D + '/gone', 'w').write('1')
elif k == 'create template':
    print(json.dumps(scn.get('create_tpl_resp', {'success': True, 'template': {'hash_id': 'NEWHASH'}})))
