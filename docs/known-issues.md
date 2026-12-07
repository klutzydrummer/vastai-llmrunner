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
- Run 3: still not reproduced. The Pantheon weights were downloaded, but the
  sweep was not run because the GPU was reserved for the phone test [U].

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
  Run 3 measured it: Qwen Q4 at ctx 8192 adds about 20.5 GB beside Gemma `@co`
  (see "Found in Run 3"). Q4 quality is still unchecked [U].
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
  Run 3 measured the cap: Gemma 12B alone at one slot of 131,072 uses about
  16.9 GB of 48, leaving about 30 GB idle, and Gemma loaded without OOM up to
  ctx 1,703,936 (see "Found in Run 3"). Pantheon with its MTP context was not
  measured, and the OOM retry was not forced [U].
  Replaced after Run 3 (code only, not run on a GPU [U]): the flat 131,072 cap
  is gone and auto now fills VRAM. The KV cache gets min(97% of VRAM, VRAM
  minus 1 GiB) less the weights, mmproj, draft, embeddings, coexist reserve and
  compute estimate. Gemma 12B uses its measured 20.52 MiB per 1k ctx
  (`kv_mib_per_1k` in `models.json`), which plans 1,636,864 on an A6000.
  Models without a measurement use the GGUF KV maths, which undercounts Gemma
  12B by about 2.4x (8.5 vs 20.5 MiB per 1k), so Pantheon and Artemis may plan
  too much and lean on the OOM retry. `AUTO_CTX_CAP` is now a 4,194,304
  ceiling. Under yarn (the default), `PARALLEL=auto` is now one slot taking the
  whole fill, so the default path fills the GPU; `AUTO_SLOTS_CAP` only applies
  outside yarn. More than one slot at a filled context (an explicit `PARALLEL=2`
  or the slider) splits the budget, and its VRAM cost is unmeasured [U]: Run 3
  swept one slot only.
- Context past the trained length. With a filled GPU and `CTX_OVERFLOW=yarn` a
  slot can run far past `n_ctx_train` (Gemma 12B: 1.6M on a 131,072-trained
  model, a YaRN factor of about 12.5). Run 3 measured the speed there (91-108
  tok/s up to 1.7M) but not the output quality [U].
- Coexist reserve omits the margin. The planner coexists only when free VRAM
  is at least the need plus 1,024 MiB, but `CO_RESERVE_MB` is 21,683 without
  that margin. Run 2b saw 22,105 MiB free against 22,707 needed and swapped,
  although coexist fits: Gemma `@co` alone used 26,447 MiB and with Qwen Q4 the
  total was 46,892 MiB, leaving 1,659 MiB (Q4 took about 20.4 GB). Fixed:
  `CO_RESERVE_MB` is now the need plus `CO_MARGIN_MB` (1,024; a test keeps it
  equal to the RTR's), 22,707 for Qwen Q4, so the `@co` RP leaves the room the
  RTR rule checks for. Not yet measured on a GPU [U].
  Run 3 measured coexist at Gemma `@co` ctx 589,824 with Qwen Q4: 46,434 MiB
  used, 2,117 MiB free. Whether the RTR coexist decision used the new reserve
  was not checked [U].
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
- Guard does not load models on request: while another model runs, naming a
  different known model holds the request and then answers `503
  model_not_available` (unknown ids are still rewritten to the running model).
  Loads must go through llama-swap on `:8080` directly.
- The videotest relay does not pass on the box's CORS headers; its LAN reply
  had no `Access-Control-Allow-Origin`. The public Traefik `videotest-cors`
  middleware is expected to add one [U].
  Run 3: Cloudflare Access answered the browser's cookieless CORS preflight with
  403; fixed on the host by a videotest Access OPTIONS bypass (see "Found in
  Run 3").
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

## Found in Run 3
Measured on Run 3 (2026-11-29, one RTX A6000 48 GB, 49,140 MiB, llama-server
b12826, one slot). [M] is measured on the box; [U] is not established.
- Gemma 12B (heretic Q8_0 with MTP draft) alone: KV grows linearly, about
  20 MiB per 1k ctx (2,626 MiB per 131,072), on a fixed part of about 14.2 GB.
  Ctx 1,703,936 fits at 48,295 MiB used (257 MiB free) with no OOM. Generation
  ran at 95-108 tok/s across the sweep (91-97 at 1,572,864) [M].
- Gemma `@co` at ctx 589,824 alone used 25,973 MiB (93.3 tok/s); with Qwen3-Omni
  Q4_K_M (ctx 8192) beside it the total was 46,434 MiB, 2,117 MiB free (Qwen
  168.6 tok/s). Qwen Q4 adds about 20.5 GB. At ctx 196,608 the pair used
  38.5 GB [M]. With about 1 GiB free the limit beside Q4 extrapolates to about
  640k ctx (not loaded).
- Load order matters in llama-swap: loading Qwen Q4 first and then Gemma `@co`
  gave HTTP 500 (the matrix started `@co` as if nothing ran). Gemma `@co` first,
  then Qwen, works; that is the order RTR uses [M].
- llama-server prints "terminate called without an active exception" at
  shutdown (after a second interrupt). Cosmetic [M].
- CORS: Cloudflare Access answered the extension's cookieless preflight with
  403, which blocked its direct RTR call. Fixed by the videotest Access OPTIONS
  bypass (applied about 01:18Z); after it, media-dossier requests reached RTR
  through guard [M].
- Swipes with `n=2` fail with 400 "Field 'n' ... between 1 and 1". Not fixed;
  options are for guard to clamp `n` to 1 or for the extension to warn [M].
- 502 / "proxy error: EOF" from Gemma `@co` requests during RTR model swaps,
  although coexist was planned. The cause is not isolated [U]; the suspects are
  the RTR coexist decision against 2.1 GB free and the llama-swap matrix.
- TauriTavern crashes or freezes intermittently on attach, send or play with a
  13 s, 1.3 MB clip, in both encodings, so it is not only size or ffmpeg.
  Suspects: the extension's in-memory handling, its fetch patch, or webview
  limits. Not diagnosed [U].
- The first load of Qwen Q4 takes about 10 s when the file is cached.
- Context above the trained 131,072 uses yarn rope extension. Speed is
  measured; quality is not [U].
- Not run in Run 3 [U]: the Pantheon + MTP sweep, supervisor stop semantics, a
  forced OOM retry, slot save (501), and the 503 after `SWAP_HOLD_S`. Real
  compute-buffer log lines were not captured (compute is inferred from VRAM
  deltas), and 2-slot points were not taken.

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

## Next time (parked 2026-11-28)

Design discussion, not a fixed rule. User words, verbatim: "it would be nicer to
chunk long videos, 1st chunk -> digest, digest + 2nd chunk -> digest, etc."
This is a rolling digest over chunks. Nothing is built; the current code lowers
fps so up to 120 frames span a long clip (2 fps x 288 tokens per frame, 60 s is
about 35k tokens in the 49,152 context).

Live checks still open (nothing was measured on a real box):
- Dossier card in the video message (Make dossier without a generation turn).
- The TauriTavern crash fixes (ffmpeg unload, blobs).
- The new video settings (2 fps, 288 tokens, 120 frames, media ctx 49,152).
- Qwen3-Omni at ctx 49,152: real VRAM (Q4 need is an estimate), compute-buffer
  growth, timestamp tokens, and a live prompt_tokens count for a 60 s clip.
- Fill-VRAM sizing on a real GPU.
- Pantheon KV calibration (first start may OOM once; the retry covers it).
- Webview memory with up to 120 frames extracted (user pick: test on the next run).

## VRAM-derived settings: unverified pieces (2026-12-06)

- Flash-attention flag form (`--flash-attn on|off|auto` vs a bare switch) is
  read from the binary's `--help`; the shape is from memory of llama.cpp's
  arg parsing, the official docs were not reachable when written.
- Cache-type thresholds (f16 at 65,536 ctx, q8_0 at 24,576), the batch tiers,
  `MIN_KV_MB` (2048) and the layer-share partial offload are policy/estimates,
  not measurements.
- The 2.4x KV factor for the 31B Gemma 4 finetunes is the 12B's ratio. A ctx
  sweep on a 31B (load at several ctx, read VRAM) would replace it with a
  `kv_mib_per_1k` entry.
