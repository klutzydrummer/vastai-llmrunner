# autorent

Unattended "rent the cheapest offer that fits the cap" for llmrunner (python3 stdlib only).

    tools/autorent/autorent.py --profile tools/autorent/profiles/rl1b.toml [--dry-run] [--once] [--out PATH]

Flow: gate the template/env (no TOKEN|KEY|SECRET|PASS names) -> `vastai search offers
'<query>' --storage N --raw` -> `worst_usd = dph_total*deadman_min/60 + inet_down_cost*(download_gb+allowance_gb) + extra_usd`
-> cheapest under `cap_usd` (tie: higher reliability; top 5 logged) -> `create instance` -> post-create
gate (`show instance`: secret-like `extra_env` names or higher `inet_down_cost` -> destroy) -> arm
`tools/deadman/arm-deadman.sh` twice (`+deadman_minutes`, and `UNIT_PREFIX=vast-deadman2` at an
absolute UTC time of T0+deadman+`deadman2_extra_minutes`, default 2) -> state JSON (mode 0600,
default `~/.cache/vast-runners-pirp/autorent-<label>.json`; ssh/ports filled if mapped within
`--port-wait-seconds`, default 600). `--dry-run` stops before create. Create output is never printed.

Profile keys: query, storage_gb, download_gb, allowance_gb(2), deadman_minutes, cap_usd,
template_hash, env, disk, label, poll_minutes(15), window_hours(6), extra_usd(0.01),
deadman2_extra_minutes(2). See `profiles/rl1b.toml` (template_hash is a placeholder).

Exit codes: 0 ok; 2 usage/vastai error; 3 `CAP-PROBLEM` (nothing fits within the window);
4 pre-create gate; 5 post-create env gate (destroyed); 6 inet_down_cost mismatch (destroyed);
7 dead-man arm failed (destroyed).

Env: `VASTAI` (command, default `vastai`), `ARM_DEADMAN` (arm script override, tests).

## make-notoken-template.py

    tools/autorent/make-notoken-template.py <source_hash> <new_name>

Copies a template (read-only on the source) as a private one (no --public) without env entries whose name
matches the secret pattern; prints only the new hash and key names. The `create template` flag
shape and field names are verified (2026-12-08); only the create-template response shape is UNVERIFIED. Refuses sources with non-empty args_str.

## Tests

`python3 -m unittest tests.test_autorent` (fakes: `fakevast.py`, `fakearm.sh`; no network).
