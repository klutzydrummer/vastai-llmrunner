# Video upload test page

A small page for sending a video to an OpenAI-compatible chat endpoint (for example a llama-swap instance serving LFM3-Omni) and reading the reply. Python standard library only.

llama.cpp has no native video input, so the page extracts frames and audio in the browser:

- N frames (default 8, max edge 512 px) become `image_url` JPEG data URIs.
- The audio track is decoded with WebAudio and resampled to a 16 kHz mono WAV, sent as `input_audio`. If decoding fails or there is no audio, only frames are sent and the status says so.
- The "raw video" checkbox instead sends the whole file as a `video_url` data URI, for servers that accept it (for example Qwen on Vast).

## Run

```
python3 tools/videotest/server.py          # listens on 0.0.0.0:18810 (VIDEOTEST_PORT to change)
```

Open `http://<host>:18810/` on a desktop or phone. The same-origin proxy (`POST /proxy`, `GET /models`) forwards to the endpoint you pick, so there is no CORS setup. Uploads up to 200 MB are streamed, with a 300 s upstream timeout.

## OpenAI-compatible pass-through

Every `/v1/*` path, with GET, POST, PUT, PATCH, DELETE or OPTIONS, is forwarded to the `home` endpoint: `/v1/<rest>?<query>` becomes `<home base>/<rest>?<query>` (a trailing slash is dropped). So an OpenAI client such as SillyTavern's Custom (OpenAI-compatible) source can use `https://<host>/v1` as its base URL, and `/v1/completions`, `/v1/embeddings`, `/v1/audio/*` and the rest reach llama-swap too. The request body is read into memory first (up to 200 MB; larger gets a 413, a missing Content-Length on POST/PUT/PATCH gets a 411), and the client's Content-Type and Accept are passed on. For `/v1/chat/completions` the body must be JSON (else 400). As with `/proxy`, the client's Authorization header is not forwarded; a key comes only from `VIDEOTEST_KEY_HOME`.

Streaming works: `"stream": true` is passed through. A reply that is `text/event-stream`, or that has no Content-Length, is relayed piece by piece and flushed as each piece arrives, with `Cache-Control: no-cache` and `X-Accel-Buffering: no` (chunked encoding for HTTP/1.1 clients, raw body plus `Connection: close` for HTTP/1.0). If the client disconnects mid-stream, the upstream connection is closed, which ends generation in llama-swap. Any other reply is returned whole with its status code and Content-Type unchanged. This applies to `/proxy` too. The server sets no CORS headers, so browser clients must go through a backend proxy (as TauriTavern does).

## Endpoints

`endpoints.json` maps a name to a base URL. `home` is `http://127.0.0.1:18800/v1`. An entry with `"base": null` (`custom`) takes a base URL typed in the page; only http and https are accepted.

API keys are never stored in files. Set `VIDEOTEST_KEY_<NAME>` (name upper-cased) in the server's environment, for example `VIDEOTEST_KEY_HOME`. For `custom`, the key field in the page is sent in a header and kept in memory only.

Redirects are not followed and request bodies are never logged. The server has no authentication of its own, so run it on a trusted network only.

## Rental relay: write/delete endpoints.override.json

To point the `home` endpoint (and so every `/v1/*` path) at a rental relay without a restart, write `endpoints.override.json` next to `server.py`:

```json
{"home":{"base":"http://172.19.0.1:18805/v1"}}
```

The base may also be a helper container's URL. Delete the file to go back. It is read on every request and beats `VIDEOTEST_BASE_<NAME>`, which beats `endpoints.json`; entries with `"base": null` and names not in `endpoints.json` are ignored. If the file is not valid JSON or a base is not an http(s) URL, requests get a 502 with "endpoints.override.json invalid" and are not sent anywhere (there is no fallback to llama-swap); one line is logged to stderr, without the file content. The file is git-ignored. In the container it is `/app/endpoints.override.json`.

## Container deployment (Vulkan, AMD)

Two containers on the `homelab` Docker network. llama-swap publishes no host port; only the page is meant to be reached through a reverse proxy.

- `videotest-llamaswap`: `ghcr.io/mostlygeek/llama-swap:unified-vulkan` (includes a Vulkan llama-server). Config: `llama-swap.container.yaml`, mounted at `/etc/llama-swap/config/config.yaml`. Models are mounted read-only at `/models/base` and `/models/rp`. GPU: `--device /dev/dri --group-add <render gid>`.
- `videotest`: the page, built from `Dockerfile` (python alpine, stdlib only). `VIDEOTEST_BASE_HOME` overrides the `home` preset base URL; the image defaults it to `http://videotest-llamaswap:8080/v1`.

```
docker build -t videotest:local tools/videotest
docker run -d --name videotest-llamaswap --network homelab --device /dev/dri --group-add 303 \
  -v <base-models>:/models/base:ro -v <rp-models>:/models/rp:ro \
  -v $PWD/tools/videotest/llama-swap.container.yaml:/etc/llama-swap/config/config.yaml:ro \
  ghcr.io/mostlygeek/llama-swap:unified-vulkan
docker run -d --name videotest --network homelab videotest:local
```

The page is an open forwarder with no authentication: expose it on the LAN only (a `*.home.internal` route, no public router).
