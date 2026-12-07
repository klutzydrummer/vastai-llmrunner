# Vast rental runbook

A short checklist of what Run 2 and 2b (2026-11-28) and Run 3 (2026-11-29)
taught us. Each step
is here because skipping it cost money or a run. See [deadman.md](deadman.md)
for the dead-man guard itself.

## Before and at create

- Pass `--env` knowing it **replaces** the template's env (read back as
  `extra_env`), so repeat every template variable you still need.
- `vastai update template` returns HTTP 410, so the template cannot be patched.
  The ssh self-heal (fixing `/root` and `/root/.ssh` modes for sshd) now runs at
  the top of `init.sh`; it no longer needs a per-run `--onstart-cmd`.
- In agent shells, export `XDG_RUNTIME_DIR=/run/user/$(id -u)` and
  `DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus` first, or
  `systemctl --user` (and so arming) fails.

## Right after create

1. Arm the dead-man at once: `tools/deadman/arm-deadman.sh <id> +95`. Check
   the printed `NEXT` UTC time against the run's planned end.
2. Arm a **second** dead-man for the same deadline (T0+95) with a different
   unit prefix, as a backup:
   `UNIT_PREFIX=vast-deadman2 tools/deadman/arm-deadman.sh <id> "<T0+95 UTC>"`.
   Never rely on one: in Run 2b the only dead-man failed (no `-y`), and the box
   ran about 17 minutes past the manual stop.

## During the run

- Load models for the first time through llama-swap on `:8080` (over ssh), not
  through guard: while another model runs, guard holds a request for a model
  that is not running and then answers 503 (unknown ids go to the running model).
- Never print secrets. `HF_TOKEN` can arrive from the Vast account env; do not
  `cat` `/app/hf_token`, `/app/params.json` or the container env into logs or
  reports. (It is no longer written to `config.yaml`.)

## API token

`:5000` needs `Authorization: Bearer <token>`. Fetch the per-rental token over
the ssh channel (never from the Vast API or onstart text), keep it in a 0600
file at home, and pass it as the API key / bearer header (videotest:
`X-Custom-Key`). It changes on every boot:
`ssh -p <port> root@<host> cat /app/api_token`. Never paste it in a log or report.

## Home relay (phone → videotest → box)

- One ssh session carries both directions:
  `ssh -p <port> root@<host> -R 8873:127.0.0.1:8873 -L 172.19.0.1:18805:127.0.0.1:5000`.
  `-R 8873` gives the box the home rsync receiver (loopback, write-only, exact
  output directory, random-token push first); `-L` binds the homelab gateway
  only, never `0.0.0.0`.
- Point videotest at it by writing `tools/videotest/endpoints.override.json`:
  `{"home":{"base":"http://172.19.0.1:18805/v1"}}` (see
  [tools/videotest/README.md](../tools/videotest/README.md)).
- At teardown delete the override file and stop the ssh tunnel and the rsync
  receiver by their recorded PIDs.

## Teardown

1. Pull only the minimum artifacts (logs, results).
2. Verify the instance label matches this run, then run
   `vastai destroy instance <id> -y` **first**, before any step that could
   block on a permission or approval prompt. Always pass `-y`: without it the
   CLI prompts and aborts when non-interactive. In Run 2b a teardown command
   sat 32 minutes waiting for approval before destroy ran.
   Issue the destroy as a bare command on its own: `vastai destroy instance
   <id> -y`. Never put it inside a wait loop, `until`/`sleep`, an `&&` chain or
   any other compound command. If the destroy is due at a set time, wait for
   that time in a separate command first. In Run 3 a destroy wrapped in a wait
   loop was flagged by the permission prompt and never ran; the user destroyed
   the instance about 7 minutes late.
3. Confirm the id is gone from `vastai show instances --raw`.
4. Only then disarm both dead-men (`disarm-deadman.sh <id>`, and with
   `UNIT_PREFIX=vast-deadman2` for the backup), delete the relay override, and
   stop the tunnel and receiver.
