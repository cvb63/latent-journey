# Latent Journey – Android wrapper

The upstream repo has no Android app. This is a thin native Android shell (Java, no third-party deps)
around the project's React/Vite UI.

## How it works
- The built UI (`ui/dist`) is bundled into the APK as `assets/www`.
- At startup the app runs a small HTTP server on `127.0.0.1:5173` (so the page counts as a secure
  context and camera/microphone work). It mirrors the Vite dev proxy:
  - `/api/*`, `/events` → `<backend>:8080` (Go gateway)
  - `/ml/*` → `<backend>:8081` (prefix stripped)
  - `/sentience/*` → `<backend>:8082` (prefix stripped)
- `127.0.0.1:8081/8082/8084` forward to the same ports on the backend, for the UI's hard-coded
  `http://localhost:808x` calls.
- `<backend>` is the IP/hostname you enter on first launch. Change it later with the ⚙ button
  (bottom-right).

## Backend (has to run on a computer, not on the phone)
1. On the computer: `ollama serve`, `ollama pull llama3.2:3b`, `make install`, `make dev`.
   All backend services bind to `0.0.0.0` (all interfaces) by default. Set `BIND_ADDR=127.0.0.1`
   to keep them local-only. Ollama does not need `OLLAMA_HOST=0.0.0.0`, because only the services
   on the same computer talk to it.
2. Open TCP ports 8080–8085 in the computer's firewall for the local network, e.g.
   - Linux (ufw): `sudo ufw allow from 192.168.0.0/16 to any port 8080:8085 proto tcp`
   - macOS: allow incoming connections for `go`/`python`/the Rust binaries when prompted
     (System Settings → Network → Firewall)
   - Windows: `New-NetFirewallRule -DisplayName "Latent Journey" -Direction Inbound -Protocol TCP -LocalPort 8080-8085 -Action Allow -Profile Private`
3. Find the computer's LAN IP: `ipconfig getifaddr en0` (macOS), `hostname -I` (Linux),
   `ipconfig` (Windows, "IPv4 Address").
4. Phone and computer must be on the same Wi-Fi. Check from the phone's browser:
   `http://<LAN-IP>:8080/ping` should return `{"message": "I am Gateway", ...}`.
5. Enter the LAN IP in the app (first launch, or ⚙ → Backend host).

Optional: inter-service URLs can be overridden with env vars (defaults are `localhost`):
`ML_SERVICE_URL`, `SENTIENCE_SERVICE_URL`, `LLM_SERVICE_URL`, `EGO_SERVICE_URL`,
`EMBEDDINGS_SERVICE_URL` (gateway; embeddings-rs reads `ML_SERVICE_URL`), `OLLAMA_BASE_URL`
(llm-py, ego-rs), `GATEWAY_PORT`.

> **Security:** The services have **no authentication**. With the default `0.0.0.0` binding,
> anyone on the same network can reach them, including camera frames, transcripts and stored
> memories. Use this only on trusted home networks, don't open these ports to the internet, and
> run with `BIND_ADDR=127.0.0.1` when you don't need phone access.

## Build
```bash
cd ui && npm ci && npm run build
rm -rf ../android/app/src/main/assets/www && cp -r dist ../android/app/src/main/assets/www
cd ../android && echo "sdk.dir=$ANDROID_HOME" > local.properties && ./gradlew assembleDebug
```
