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
On the computer: `ollama serve`, `ollama pull llama3.2:3b`, `make install`, `make dev`.
The services need to be reachable from the phone on ports 8080–8085 over the LAN.

## Build
```bash
cd ui && npm ci && npm run build
rm -rf ../android/app/src/main/assets/www && cp -r dist ../android/app/src/main/assets/www
cd ../android && echo "sdk.dir=$ANDROID_HOME" > local.properties && ./gradlew assembleDebug
```
