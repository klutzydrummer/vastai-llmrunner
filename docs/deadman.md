# Dead-man guard for Vast.ai instances

Auto-destroys a rented instance at an absolute UTC time, retrying and verifying.

## Why
RUN-1 was billed about 2.1 h against a planned 85 min. The cause is unproven.
The likely one (doc-based, not observed) is a monotonic `--on-active` timer
pausing while the host was suspended. Absolute `OnCalendar=` uses the realtime
clock and catches up after resume.
Source: https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html

## Usage
```
tools/deadman/arm-deadman.sh <instance-id> "2026-11-26 19:30:00"   # UTC
tools/deadman/arm-deadman.sh <instance-id> +85                     # minutes from now
tools/deadman/disarm-deadman.sh [--force] <instance-id>
```
Arming writes `vast-deadman-<id>.{service,timer}` under `~/.config/systemd/user`
(`Persistent=true`, `AccuracySec=1s`, `RemainAfterElapse=no`), enables the timer,
prints the `NEXT` line, and holds a sleep inhibitor
(`vast-deadman-<id>-inhibit.service`) until the deadline.
`deadman.sh` tries `vastai destroy instance <id> -y` up to `MAX_ATTEMPTS` (10) times,
verifies with `vastai show instances --raw | jq`, logs to `LOG`, and sends
`notify-send` and exits 1 on failure. Env: `VASTAI`, `LOG`, `RETRY_SLEEP`,
`MAX_ATTEMPTS`, `UNIT_PREFIX`, `UNIT_DIR`.

Arm a second dead-man as a backup with a different `UNIT_PREFIX`
(`UNIT_PREFIX=vast-deadman2 tools/deadman/arm-deadman.sh <id> "<T0+95 UTC>"`);
disarm it the same way. Agent shells need `XDG_RUNTIME_DIR` and
`DBUS_SESSION_BUS_ADDRESS` exported for `systemctl --user`. The full rental
checklist is [rental-runbook.md](rental-runbook.md).

## Teardown order
Always in this exact order; never disarm first:
1. `vastai destroy instance <id> -y`. The `-y` is required: without it the
   command prompts for confirmation and aborts when run non-interactively. That
   left the instance running with the dead-man already disarmed (an unguarded
   window) in RUN-2. In Run 2b `deadman.sh` itself still lacked `-y`: all 10
   attempts aborted at the prompt and it logged `FAILED ... STILL LISTED`, so
   the instance ran about 17 minutes past the manual stop. It now passes `-y`.
2. Verify the id is absent from `vastai show instances --raw`.
3. Only then `tools/deadman/disarm-deadman.sh <id>`.

`disarm-deadman.sh` enforces step 2: it exits 3 with a `REFUSING` message while
the instance is still listed, or if the listing itself fails. `--force` skips the
check (for cleanup of a dead-man whose instance is known to be gone).

## Tested vs not tested
- The fake `vastai` (`tools/deadman/fakevast.sh`) behaves like CLI 1.8.3: a
  `destroy instance <id>` without `-y` prints the `[y/N]` prompt and `Aborted.`,
  exits non-zero and destroys nothing. So `test-dummy.sh` fails if `deadman.sh`
  ever drops `-y`.
- TESTED (awake, fake `vastai`): `tools/deadman/test-dummy.sh` covers arm, timer
  listed, unit file persisted, inhibitor active, two failed destroys then a
  verified one, disarm refused while listed and allowed after destroy, disarm leaving nothing, and a never-succeeds case exiting 1.
- SIMULATED (no suspend/reboot): `tools/deadman/test-catchup.sh` stops the timer
  across the deadline then restarts it, re-execs the user manager, and restarts
  an enabled-but-stopped timer; all fire and verify. This shows the `Persistent=`
  logic, not a real suspend or reboot.
- UNTESTED BY USER CHOICE: real suspend/resume and reboot catch-up on the host.
  The user decided to skip both host tests; they were not merely left unrun.
  `docs/deadman-host-tests.md` still lists the commands if that changes.
- Operating rule: during a rental, do NOT suspend or reboot the host. Keep the
  sleep inhibitor running (it does not stop a lid close, see Limits below).
- Limits (official docs, 2026-11-26): `WakeSystem=` needs the system manager, so a
  user timer cannot wake a suspended host. The sleep inhibitor does not stop a
  lid close (`LidSwitchIgnoreInhibited=yes` by default); it does cover the suspend
  key and idle. Reboot needs `loginctl enable-linger` (`Linger=yes` here).
  Sources: https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html
  https://www.freedesktop.org/software/systemd/man/latest/logind.conf.html
- NOT tested: a real `vastai` destroy.

## Credentials
Never put the home account key on an untrusted worker: it has full account access.

## Instance-side watchdog (UNVERIFIED)
Idea: onstart runs `sleep N; vastai stop instance $CONTAINER_ID` using only the
per-instance `CONTAINER_API_KEY`. Its permission scope is undocumented. Stop
also keeps storage charges, so home-side destroy stays primary.

## Audit
At the end of every plan the middle manager runs `vastai show instances` and
confirms nothing of ours is listed; do not trust a timer's absence.
