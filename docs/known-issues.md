# Known issues

## Pantheon MTP draft OOM
- Observed: the MTP draft model's compute buffer needed 6229 MiB and `cudaMalloc` failed (OOM).
- Observed: the planner had estimated 43 GB for this run at ctx 1,238,016,
  parallel 4, batch = ctx, ubatch 2048, KV q8_0, yarn.
- Hypothesis (still unconfirmed): the huge context with batch == ctx inflates
  the draft compute buffer. Not measured: no llama-server binary or GGUF was
  available locally (2026-11-26), so no compute-buffer table exists. Public
  sources only say that a larger physical batch enlarges the compute buffer.
- Planner change (precaution, not proof): `--batch-size` is now capped at 4096
  (never below ubatch) and a draft-model compute-buffer term, scaled by ubatch,
  is subtracted from the KV budget. Its size is an unverified estimate.
- Confirming on a GPU still needs an approved rental.
- Not isolated: the template env `CTX_OVERFLOW`, `CACHE_TYPE` and `PARALLEL`
  were not varied one at a time, so their contribution is unknown.
- Observed: the llama-swap `logFile` was never written, so there is no server log for this failure.
- Deferred: reproduction waits for a future user-approved rental.

## Media routing (RTR) limits
- Every swap re-prefills the role-play model. The RP always loads with its
  mmproj, and llama-server cannot save a slot while an mmproj is loaded, so no
  slot save/restore is built. After a swap the RP's next reply re-reads the
  whole chat. There is no RP context cap, so at long context this re-prefill
  is likely the largest part of a swap. RTR reports it as
  `timings.prefill_rp_s` when the request sends `rp_prefill`. Run 2b measured
  it once (2.664 s for about 7k tokens, see below); the extension's swap
  estimate still shows "unknown" for that term.
- Shared single slot when the media model is the role-play model. With a
  `PARALLEL=1` media model serving as the RP (same model, or a running media
  model counted as the RP), a chat request queues behind the media extract on
  the one slot. A long extract can use up guard's 600 s generation timeout,
  and the extract replaces the chat's cached prompt, so the next chat reply
  re-reads the whole chat. Nothing is built for this; Run 2b measured a short
  case (see below).
- Qwen3-Omni Q4_K_M VRAM is unmeasured. Its `overhead_mb` is copied from the
  Q8 measurement (34,054 MiB at ctx 8192 on an A6000), so the ~21 GiB figure
  and the Q4 coexist sets built from it are estimates. Q4 quality is also
  unchecked.
- Transcript fallback: when the SillyTavern side cannot upload a transcript
  file, the dossier is kept without it ("transcript not kept"), and when a
  pointed-to file is missing or fails its check on this device the item shows
  "transcript not on this device". In both cases a follow-up that needs the
  transcript processes the media again.
- RTR listens on 127.0.0.1 only and is reached through guard. During a swap
  guard holds other generation requests for up to `SWAP_HOLD_S` (600 s), then
  answers 503 "media swap in progress" with `Retry-After`. A request that
  passed guard's check just before a swap started can still reach llama-swap
  while the RP is being unloaded; llama-swap then waits for it. Not seen live.
- Tested on fakes only. All RTR and guard tests run against the fake
  llama-swap and llama-server in `tests/`. The real llama-swap v277 matrix
  solver, real VRAM behaviour, the `nvidia-smi` free-memory parsing (summed
  over GPUs) and the `llama-server --version` parsing have not been run
  against the real programs. Wrong VRAM or version data falls back to swap or
  is informational only.

- CORS on the media route is open to any origin. By default guard echoes any
  browser `Origin` back on `media-dossier` responses and preflights (no
  credentials header). The user's decision: "Allow any origin, but make note
  that we'll secure it later". To be secured later; until then
  `RTR_CORS_ORIGINS` can restrict it to a list.
- Watchdog cloudflared fall-through (logged, not fixed; user: "Log it, fix
  later"). In `init.sh` `tunnel_watchdog`, after cloudflared dies more than 10
  times the `break` leaves the loop and falls through to "llama-swap has
  exited — shutting down" and `exit 1`, even when llama-swap is still alive.
  That also ends RTR supervision.

## Run 2 measurement items
Measured on Run 2b (2026-11-28, one RTX A6000 48 GB, 49,140 MiB, repo at
`2014263`). Items marked [U] were not run.
- R1, shared single slot: measured. With LFM3 as both RP and media model at
  `PARALLEL=1`, a chat sent 3 s into a 10.5 s extract returned 200 after 7.8 s:
  it queued behind the extract and stayed far inside guard's 600 s timeout.
  The extract did not replace the chat's cached prompt: chat 1 read 2,058
  prompt tokens, chat 2 reused 2,054 from cache, and after an audio extract
  chat 3 read 4 new tokens with 2,054 cached. A much longer extract reaching
  the 600 s timeout was not tried [U].
- `timings.prefill_rp_s` after a swap reload: measured. A swap dossier (Qwen Q8
  media, Gemma RP, 12-message `rp_prefill` of about 7k tokens) took 32.5 s in
  total: RP unload 0.66 s, media load 13.74 s, extract 3.18 s, media unload
  0.38 s, RP reload 11.85 s, and `prefill_rp_s` 2.664 s. In coexist (Gemma
  `@co` with Qwen Q4) extracts took 1.75-2.1 s over three runs, with
  `prefill_rp_s` null. Longer chats were not timed [U].
- CORS: partly measured. Guard on the box answered a preflight from a foreign
  `Origin` with 204 and echoed the origin on the POST (open to any origin). The
  LAN videotest relay reply carried no `Access-Control-Allow-Origin` (see
  below). A real browser request from the SillyTavern origin was not run [U].
- Mid-swap hold: measured. An RP chat sent 8 s into a swap returned 200 after
  23.5 s, held until the swap ended. The 503 after `SWAP_HOLD_S` was not
  tested [U].
- Streaming: measured. 60 SSE chunks, the first after 0.57 s, ending in
  `[DONE]`, both over the ssh forward and through `videotest.home.internal` on
  the LAN. Through the public name (Cloudflare and Access) not tested [U].
- Audio: measured. Qwen Q8 transcribed an espeak clip exactly, and a second
  question reused the prefix (84 prompt tokens fell to 14, with 71 cached).
  Gemma 12B accepts `input_audio` (200) but its transcript was poor.
- Not run [U]: the V7 13-clip quality listening sets, Qwen VRAM at ctx 32k,
  slot save (501), `/trigger` auto-continue, the `rp_vision` hint on the
  phone, and the phone test P9 (the extension never routed to a dossier; see
  below).

## Found in Run 2b
- Planner auto ctx/slots runs out of memory. With the default config the
  planner picked ctx 3,356,672 for Gemma 12B (8 slots of 419,584, about 29.6 GB
  of KV, about 1.5 GB planned for compute); llama-server then failed to
  allocate an 8,455 MiB compute buffer and llama-swap reported "upstream
  command exited prematurely". Pantheon Q8 with mmproj and MTP draft got ctx
  1,164,288 (4 slots); the MTP context needed a 5,869 MiB compute buffer and
  failed ("failed to create MTP context") at a 45,229 MiB peak. The planner
  underestimates the compute buffers at these sizes. Workaround on the box
  only: `CTX_SIZE=32768 PARALLEL=1` for Gemma (loads, 15 GB) and
  `CTX_SIZE=65536 PARALLEL=1` for Pantheon (loads, 30,207 MiB peak, 112 tok/s,
  44% of draft tokens accepted). The template's `PARALLEL=1` does not help,
  because the per-model `PARALLEL=auto` lines in `config.yaml` override it.
  Fixed in code, not yet measured on a GPU [U]: auto is now capped at 131,072
  tokens in all and 2 trained-length slots (`AUTO_CTX_CAP`, `AUTO_SLOTS_CAP`),
  so both models plan one slot of 131,072; a startup OOM is retried at half the
  context and slots up to 3 starts (`oom_retries` in `serve_status.json`); and a
  container `PARALLEL` now beats the per-model auto. Whether 131,072 fits beside
  Gemma's and the MTP context's real compute buffers is untested; the retry is
  the backstop. See [Slots](../README.md#slots).
- Coexist reserve omits the margin. The planner coexists only when free VRAM
  is at least the need plus 1,024 MiB, but `CO_RESERVE_MB` is 21,683 without
  that margin. Run 2b saw 22,105 MiB free against 22,707 needed and swapped,
  although coexist fits: Gemma `@co` alone used 26,447 MiB and with Qwen Q4 the
  total was 46,892 MiB, leaving 1,659 MiB (Q4 took about 20.4 GB). Fixed:
  `CO_RESERVE_MB` is now the need plus `CO_MARGIN_MB` (1,024; a test keeps it
  equal to the RTR's), 22,707 for Qwen Q4, so the `@co` RP leaves the room the
  RTR rule checks for. Not yet measured on a GPU [U].
- Dead-man did not destroy. `deadman.sh` ran `vastai destroy instance` without
  `-y`; CLI 1.8.3 prompts and aborts, so all 10 attempts failed and the
  instance stayed up about 17 minutes past the manual stop. Fixed: it now
  passes `-y` and the fake CLI aborts like the real one (see
  [deadman.md](deadman.md)).
- Vast template and env notes. `vastai create instance --env` replaces the
  template's env rather than adding to it (read back from `extra_env`).
  `vastai update template` returns HTTP 410 Gone, so template changes cannot be
  made that way. On one host (machine 159135) sshd refused the key with "bad
  ownership or modes for file /root/.ssh/authorized_keys"; detaching and
  re-attaching the key did not help, and `vastai execute` only works on stopped
  instances. Run 2b passed a self-heal as the instance `--onstart-cmd`
  (`chmod 755 /root`, `mkdir -p /root/.ssh`, `chmod 700 /root/.ssh`,
  `chmod 600 /root/.ssh/authorized_keys`, `chown -R root:root /root/.ssh`), and
  ssh worked first time on another host. The cause on 159135 is unknown [U];
  `init.sh` does not touch `/root` permissions.
- Qwen does not hear the audio track of a video. A black-frame mp4 with speech
  only in its audio track got "There is no speech in the audio track" from
  Qwen Q8 through both `input_video` and `video_url` (HTTP 200). Audio has to be
  sent separately, as dossier mode does.
- Guard rewrites the requested model id to the running model (or
  `DEFAULT_MODEL`), so a model cannot be first-loaded by naming it through
  guard. Loads must go through llama-swap on `:8080` directly.
- The videotest relay does not pass on the box's CORS headers; its LAN reply
  had no `Access-Control-Allow-Origin`. The public Traefik `videotest-cors`
  middleware is expected to add one [U].
- The RTR result's `build` field is null on the real box (the GPU name, total
  memory and `mmproj_sha256` were filled in).
- An `HF_TOKEN` set as a Vast account environment variable ends up in the
  box's `config.yaml`. This repo does not set it; anyone who can read the box
  config can read the token.
- Extension naming. The SillyTavern extension's "backend mode" picks where
  video frames are extracted (frontend or backend), not dossier routing. On
  the phone test it was set in the belief that it sent media to the server, so
  no dossier ever ran. A dossier needs Media routing set to Dossier and an RTR
  URL. Not fixed here.

## Download verification
- Every downloaded model file is hashed once after its download (see
  "sha256 verification" in the README). This adds one full read of each file
  before a fresh model is ready; the time on real files has not been measured.
- A file with nothing to compare against stays "unverified". It keeps its
  `.verify` marker, so every boot asks the Hub again and repeats the warning,
  and hashes the file once the Hub answers.
- The expected-hash cache is keyed by the URL's revision as written (usually
  `main`). If `main` moves while the Hub lookup is also failing, the stale
  cached hash shows up as a mismatch error.
- The `models.json` `sha256` field covers only an entry's `url`. A non-HF
  mmproj, draft or embedding URL has no hash source and is always unverified.
