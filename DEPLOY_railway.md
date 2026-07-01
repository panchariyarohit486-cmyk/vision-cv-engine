# Deploying to Railway

> Heads-up: this is a heavy ML service (torch + YOLOv8n + MiDaS + BLIP + MarianMT).
> It needs ~2-3 GB RAM and downloads ~1.5 GB of weights. Railway's 512 MB free tier
> will NOT fit it — you must provision more memory (metered = paid), add a Volume so
> models don't re-download every redeploy, and expect slow CPU-only inference.

## 0. Files already added for you
- `gunicorn` added to `requirements.txt` (Railway needs a production server; Flask's
  dev server is not allowed in production).
- `Procfile` — start command, **1 worker** (more workers multiply RAM), 600 s timeout.
- `railway.json` — points the healthcheck at `/health` with a long timeout so the slow
  first-boot model download isn't marked as "crashed".

## 1. Push the project to GitHub
Railway deploys from a Git repo.
```bash
cd vision-cv-engine
git init
git add .
git commit -m "CV perception engine"
git branch -M main
git remote add origin https://github.com/<you>/vision-cv-engine.git
git push -u origin main
```

## 2. Create the Railway project
1. railway.com -> New Project -> **Deploy from GitHub repo** -> pick your repo.
2. Railway auto-detects Python (Nixpacks) and starts a build using your `Procfile`.
3. Watch **View Logs** — the first deploy is slow because it downloads model weights.

## 3. Give it enough memory
The default allocation is too small for these models. In the service **Settings**,
raise the memory limit (target ~3 GB). Memory is billed per GB-minute, so an always-on
service will burn through the $5 credit quickly — keep an eye on the usage dashboard.

## 4. Add a Volume so models persist (important)
Without this, every redeploy re-downloads ~1.5 GB and cold starts are painful.
1. In the project, **New -> Volume**, attach it to your service, mount path `/data`.
2. In service **Variables**, set these so all model caches go onto the volume:
   ```
   HF_HOME=/data/hf
   TRANSFORMERS_CACHE=/data/hf
   TORCH_HOME=/data/torch
   XDG_CACHE_HOME=/data/cache
   YOLO_CONFIG_DIR=/data/ultralytics
   ```
   Now YOLO, MiDaS (torch.hub), BLIP and Marian all cache to the persistent volume and
   survive redeploys.

## 5. Get a public URL
Service **Settings -> Networking -> Generate Domain**. Railway gives you an HTTPS URL and
handles SSL. Your endpoints become:
```
GET  https://<your-app>.up.railway.app/health
POST https://<your-app>.up.railway.app/analyze
```
Point your mobile app at that `/analyze` URL.

## 6. Test it
```bash
curl https://<your-app>.up.railway.app/health
curl -F "image=@photo.jpg" -F "language=hi" https://<your-app>.up.railway.app/analyze
```

## Common first-deploy failures
- **App crashes instantly** -> usually the Procfile module path. It must be `app:app`
  (file `app.py`, Flask variable `app`). Both are correct here.
- **Health check fails / "crashed" but build succeeded** -> app didn't bind to `$PORT`.
  The Procfile already binds `0.0.0.0:$PORT`, so don't hardcode 5000 in production.
- **gunicorn: command not found** -> it's in requirements.txt now; make sure you pushed.
- **OOM / killed during startup** -> not enough memory; raise the limit (Step 3).
- **Re-downloads models every deploy** -> Volume + cache env vars missing (Step 4).

## Build-size optimization (optional)
The default `torch` wheel is large and slow to build. To use the smaller CPU-only build,
add a Railway variable:
```
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
```
This pulls CPU torch, shrinking the image and speeding builds (you have no GPU on Railway
anyway).

## If Railway gets too costly: better-fit alternatives
- **Hugging Face Spaces** — designed for exactly this (ML model demos). Free CPU tier has
  more RAM than Railway's free tier, models cache natively, and a Docker Space can run this
  Flask app directly. Best free option for an ML demo backend.
- **Fly.io / Render** — similar PaaS model; both let you size memory, both CPU-bound on cheap tiers.
- **A small GPU VPS** (or your own machine + a tunnel like cloudflared) — fastest inference,
  predictable cost, good for development/demo.
