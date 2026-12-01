# Sentinel: Local VLM Camera Intelligence Platform

Sentinel is a private, fully local system for searching and monitoring camera footage in
plain language. Camera footage and AI processing never leave the local network.

- **Ingests** recorded MP4 files and live RTSP camera streams.
- **Keeps only active footage.** Unchanged scenes are not stored.
- **Describes** each short time window with a local vision-language model (VLM) and
  indexes text and visual embeddings.
- **Searches** footage across one or more cameras with natural-language queries, and
  returns evidence playlists that merge results across clips.
- **Triggers:** operators write custom rules in plain language, assign them to cameras,
  and get live alerts with video evidence.

Full requirements: [`docs/Local VLM Camera Intelligence Platform — Technical Scope.pdf`](docs/).

## Architecture

```
MP4 / RTSP camera
  → Ingestion (decode, rolling buffer, change detection, clips)
  → MinIO (video)          + Redis (analysis jobs)
  → VLM worker (keyframes, descriptions, embeddings)
  → PostgreSQL + pgvector
  → API + query engine + trigger engine
  → Operator UI
```

**Stack:** Python 3.12, FastAPI, SQLAlchemy + Alembic, PostgreSQL + pgvector, MinIO,
Redis, MediaMTX, FFmpeg/OpenCV, Qwen-family VLM (vLLM on GPU, Transformers for local
development), React/Next.js.

## Project structure

```
services/
  api/              FastAPI: cameras, videos, segments, queries, triggers, events, WebSockets
  ingestion/        MP4/RTSP reader, rolling buffer, change detection, clip writer
  analysis/         VLM worker: keyframes, observations, embeddings
  trigger_engine/   trigger compilation and live evaluation
  query_engine/     hybrid search, reranking, verification, evidence playlists
shared/
  database/         SQLAlchemy models and Alembic migrations
  schemas/          Pydantic schemas (API, VLM output, compiled triggers)
  model_adapters/   VLM and embedding model adapters
  storage/          MinIO client
  video/            FFmpeg/OpenCV helpers
frontend/           operator UI (Next.js)
infrastructure/     postgres, mediamtx, minio configuration
test-data/          camera-01/, camera-02/, sim/ test videos (video files are not committed)
data/               live ingestion's rolling buffer and outbox (created at run time, git-ignored)
tests/              ingestion, search, triggers, end_to_end
docs/               requirements and ADRs (docs/ADRs/)
```

## Start the app locally

A quick path from a fresh clone to a working app. The sections below explain each part.
Commands are for Windows (PowerShell); on Linux / macOS use `cp` instead of `copy` and
`source .venv/bin/activate` to activate the venv.

**You need:** Python 3.12, Node 24, Docker Desktop, and FFmpeg on `PATH`
(`winget install Gyan.FFmpeg`, then open a new terminal).

### Once

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"                          # see "Getting started" for the CPU torch on Linux

copy .env.example .env                           # optional: set VLM_API_KEY (see below)
docker compose up -d                             # PostgreSQL, MinIO, Redis, MediaMTX
alembic upgrade head                             # create the tables
python -m shared.model_adapters.download_models  # embedding models, about 2 GB (else on first use)

cd frontend
copy .env.local.example .env.local
npm install
cd ..
```

**VLM:** with `VLM_API_KEY` (an OpenRouter key) set in `.env`, stored footage is analysed
through OpenRouter in seconds per window, so use **test videos only**. Without a key, the local
model runs on the CPU at about 5–6 min per window. `ANALYSIS_ENABLED=false` turns analysis off;
footage is still stored and can be analysed later. See
[Vision-language model](#vision-language-model-vlm).

### Every time

Start Docker, then one terminal per process, each with the venv activated
(`.venv\Scripts\activate`) in the project folder:

```bash
docker compose up -d                                                     # if not running

uvicorn services.api.main:app --reload --host 127.0.0.1 --port 8000                      # 1. API on :8000
celery -A shared.jobs.celery_app worker --pool=solo -Q default,analysis -n analysis@%h  # 2. uploads + analysis
celery -A shared.jobs.celery_app worker --pool=solo -Q query -n query@%h                # 3. queries, trigger rules
celery -A shared.jobs.celery_app worker --pool=solo -Q marks -n marks@%h                # 4. evidence marks
python -m services.ingestion                                                             # 5. live RTSP cameras (optional)
cd frontend; npm run dev                                                                 # 6. UI on :3000
```

`-n` gives each worker its own name, so `celery -A shared.jobs.celery_app inspect ping` lists
all of them (without it they all answer as `celery@<host>`).

Open **http://localhost:3000**. The API docs are at http://127.0.0.1:8000/docs.

### Try it

1. **Cameras → Add camera**, type *File*. Upload an MP4 with the time it was recorded. The
   worker keeps only the parts where something happens; they appear under **Stored segments**,
   and their badges move from "Analysis queued" to "Analysed".
2. **Investigate**: ask in plain English, e.g. "a person walks to the door today". Results show
   as possible matches within seconds (the first query waits about 40 s while the query worker
   loads its models) and are verified one by one; each plays as merged evidence. Earlier
   searches stay under **Recent searches**. The same search on the command line:
   `python -m services.query_engine.search "a person walks to the door"`.

3. For live cameras without real hardware, start the two simulated RTSP cameras
   (see [Simulated cameras](#simulated-cameras)), keep process 5 running, and add
   `rtsp://127.0.0.1:8554/cam-01` as an RTSP camera. It appears on **Live cameras**.

### Stop

Press **Ctrl+C** in each terminal (live ingestion stores its open segments first), then
`docker compose down`. The data stays in Docker volumes; `docker compose down -v` deletes it.

## Getting started

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux / macOS

pip install -e ".[dev]"           # backend, local models (torch, transformers) and test tools
```

On Linux, install the CPU build of torch first, or pip downloads the much larger CUDA build:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Dependencies are declared in `pyproject.toml`. Exact versions are pinned in
`requirements.lock`. After adding or changing a dependency, regenerate it:

```bash
pip freeze --exclude-editable > requirements.lock
```

To install the exact pinned versions (e.g. on the pilot machine):

```bash
pip install -r requirements.lock
pip install -e . --no-deps
```

On Linux add `--extra-index-url https://download.pytorch.org/whl/cpu` to the first command, so
the CPU build of torch is installed.

## Run the infrastructure

PostgreSQL (pgvector), MinIO, Redis and MediaMTX run in Docker Compose. The Python services
and the frontend run natively. Requires Docker Desktop.

```bash
copy .env.example .env            # Windows (cp on Linux / macOS); edit if needed
docker compose up -d
docker compose ps                 # postgres, minio, redis healthy; minio-init "Exited (0)"
```

| Service | Address (this machine only) |
|---|---|
| PostgreSQL | `localhost:5433` (host port 5433 so it doesn't clash with a local PostgreSQL) |
| MinIO API | `127.0.0.1:9000` (bucket `sentinel`; this MinIO build has no web console, browse with `docker compose exec minio mc ls local/sentinel --recursive`) |
| Redis | `localhost:6380` |
| MediaMTX (RTSP) | `rtsp://localhost:8554` |

Ports listen on `127.0.0.1` only. To allow other machines (e.g. real cameras), set
`BIND_ADDRESS` in `.env` and change the default passwords first.

Check it works: `pytest tests/infrastructure` (skipped when the services are down).

```bash
docker compose down               # stop; data is kept in Docker volumes
docker compose down -v            # stop and delete all data
```

Settings (connections and the ingestion values from the scope §7.2) are read from `.env`
by `shared/config.py`.

## Database migrations

With the infrastructure running (`docker compose up -d`):

```bash
alembic upgrade head                        # create / update all tables
alembic downgrade base                      # remove everything
alembic revision --autogenerate -m "name"   # new migration after changing shared/database/models.py
```

Always read an autogenerated migration before committing it. Database tests
(`pytest tests/database`) run in a scratch database, `sentinel_test`, and never touch the
development data.

## Storage layer

All files (segments, keyframes, snapshots, exports) go through `shared/storage`:
`keys.py` is the only place that knows the object layout, `StorageClient` wraps MinIO
(upload, download, presigned playback URLs, delete). `storage_uri` columns hold
`s3://sentinel/<key>`. To open the UI from another computer, set `MINIO_PUBLIC_ENDPOINT` so
presigned URLs point at an address that computer can reach.

## Run the API

Needs the infrastructure running, the migrations applied, and FFmpeg on `PATH`
(`winget install Gyan.FFmpeg`, then open a new terminal).

```bash
uvicorn services.api.main:app --reload     # http://127.0.0.1:8000  (docs at /docs)
```

- `POST /cameras`, `GET /cameras`, `PATCH /cameras/{id}`, `POST /cameras/{id}/test-connection`
- `DELETE /cameras/{id}` (`204`): the camera with all its footage, analysis, uploads and files,
  for good (ADR 0026). `409` with the reason while an RTSP camera is still recording (disable it
  first; ingestion lets go within 30 s), while one of its uploads is being processed, or when it
  has events; `503` when MinIO is down (nothing deleted). `GET /cameras/{id}/delete-preview`
  counts what would go and gives the reason it can't be deleted now, if any
- `GET /cameras` and `GET /cameras/{id}` include a `live` field for RTSP cameras (`null` for
  file cameras): `state` (`online`, `connecting`, `offline`, `disabled`, `not_running` when live
  ingestion isn't running, `unknown` when Redis is down), `since`, `activity`, `last_frame_at`,
  `last_snapshot_at`, `error`
- `GET /cameras/{id}/snapshot`: `307` to the camera's latest picture (refreshed every 5 s while
  it is online), `404` when there is none yet
- `POST /videos/upload` (camera, start time with timezone, video file): the file is checked
  straight away, staged in MinIO and queued (`202`). A worker keeps only the parts with
  activity (plus 10 s before and after), as browser-playable H.264 segments; the still parts
  become static periods with a reference frame. A camera can't hold two scenes at once: a file
  whose span (start time + its length) overlaps footage already on the camera is refused with
  `409` and the footage in the way (ADR 0037)
- `GET /videos/overlap?camera_id=&start=&end=`: that footage for a span (or, without `end`, at
  an instant); the upload form checks it before sending
- `GET /videos/uploads?camera_id=`, `GET /videos/uploads/{id}`: upload status (`pending`,
  `processing`, `done`, `failed`) with the number of parts stored or the error
- `GET /segments`, `GET /segments/{id}`, `GET /segments/{id}/playback`
- `GET /static-periods`, `GET /static-periods/{id}/reference-frame`
- `POST /queries` (`query_text`, optional `camera_ids` / `start` / `end`, the browser's
  `timezone`): reads the cameras and times out of the text at once (step 4.1), stores the query
  and queues it for the query worker (`202`, with what it understood); `422` when only cameras
  or times are left. The worker searches (4.2), merges the evidence (4.3) and, with an API VLM,
  has the best 5 results checked by the VLM (`QUERY_VERIFY_TOP`): verified at confidence ≥ 0.6,
  otherwise rejected; with the local model there is no verification (ADR 0029).
- `GET /queries/{id}/wait`: why a pending query waits (step 5.12, ADR 0045):
  `{worker: running | not_running | unknown, ahead, queued}`, from the query worker's heartbeat
  and the `query` queue in Redis (`unknown` and nulls when Redis can't be read).
- `GET /queries/{id}`: status, stage (`searching`, `candidates`, `verifying`, `done`) and counts;
  `GET /queries/{id}/results`: the merged results, best first, each with its playback manifest
  (video parts and gaps), verification and reason; rejected ones only with
  `?include_rejected=true`. `WS /queries/{id}/progress` sends `{state, results}` at once and
  after every change, and closes when the query is done.
- Query history (step 4.6): `GET /queries?limit=&offset=&q=` lists the queries newest first with
  their counts (`{items, total}`), with `q` only those whose question has every word of it; `POST /queries/{id}/rerun` asks the stored request again as a
  new query, with times like "today" read again now (`202`); `DELETE /queries/{id}` removes the
  query with its results and their playback manifests (`204`). Footage, analysis and keyframes
  stay. Queries are kept until they are deleted (no clean-up before Phase 6).
- `GET /keyframes/{id}/image`: `307` to a keyframe picture (result thumbnails)
- Triggers (step 5.1): `POST /triggers` (`name`, `natural_language_rule`, `camera_ids`, optional
  `minimum_confidence` 0.8, `cooldown_seconds` 120, `pre_roll_seconds` 10, `post_roll_seconds`
  20) stores the trigger **disabled** and has the query worker compile the rule with the VLM
  (text only) into structured criteria (`compiled`: the action sequence and alternative sequences
  that describe the same event in other words, entity classes, the
  gap between actions, whether the VLM verifies a match, and `mode` `structured`, or `semantic`
  when the rule names no vocabulary action). `GET /triggers`, `GET/PATCH/DELETE /triggers/{id}`
  (a new wording compiles again and disables the trigger; delete also deletes its events),
  `POST /triggers/{id}/compile` (again, after a failure), `/enable` (only once `compile_status`
  is `done`, ADR 0032) and `/disable`.
- Trigger tests (step 5.4, scope §12.4): `POST /triggers/{id}/test` with `{source: "video",
  upload_id}` (an uploaded video's stored footage), `{source: "last_hour" | "last_24h"}` or
  `{source: "range", start, end}` runs the trigger's current rule on stored footage on the query
  worker and creates **no** events; `GET /triggers/{id}/tests` (latest 5) and
  `GET /triggers/{id}/tests/{test_id}` give its stage and the would-be events: "would report",
  "rejected" by the VLM or "below_confidence", each with its verification and a playback
  manifest with the pre- and post-roll.
- `WS /live/events` (step 5.2): sends every new event as JSON once its evidence is stored
  (`event_id`, `trigger_name`, `camera_name`, `start_time`, `end_time`, `confidence`, `summary`,
  `verification`); nothing old on connect.
- Events (step 5.3): `GET /events` (alerted events, the latest alert first; filters `status`,
  `camera_id`, `trigger_id`, `start`/`end` on the footage time, `limit`, `offset`;
  `{items, total}`), `GET /events/counts`, `GET /events/{id}` (with its playback manifest:
  the evidence parts and explicit gaps, like a query result), `POST /events/{id}/acknowledge`
  (`{status: confirmed | dismissed | new, note?}`), `DELETE /events/{id}` (with its evidence rows
  and export file; the footage stays). `POST /events/{id}/export` joins the evidence into one
  MP4 in the background (the `default` worker, FFmpeg): parts at one size, a 2 s card
  "5 minutes 12 seconds not shown" between separated parts; `GET /events/{id}/export` gives its
  status and, when done, a download link. An export is made again only after the event was
  extended.
- Evidence marks (step 5.7): `GET /events/{id}/marks` and
  `GET`/`POST /queries/{id}/results/{result_id}/marks` give the boxes around the people and
  objects (`{status, reason, updating, pick_status, tracks}`; POST asks for a result's marks, once).
  `POST /events/{id}/export?marks=true` is a second MP4 with them drawn in (409 until they are
  done).

## Run a worker

Uploads and the VLM analysis of stored footage are processed in the background by a Celery
worker (ADR 0011), using Redis from the Docker stack as the queue. Needs FFmpeg on `PATH`, like
the API.

```bash
celery -A shared.jobs.celery_app worker --pool=solo -Q default,analysis -n analysis@%h
```

`--pool=solo` is needed on Windows. Without a running worker, uploads stay `pending` and are
processed as soon as one starts. A worker on `analysis` also loads the embedding models (about
2 GB). To keep a long analysis backlog from holding up uploads, run two workers instead: one on
`-Q default -n default@%h` and one on `-Q analysis -n analysis@%h`.

Queries (step 4.4) run on their **own worker**, so a query never waits behind segments being
analysed (ADR 0028):

```bash
celery -A shared.jobs.celery_app worker --pool=solo -Q query -n query@%h
```

It loads the embedding models on its first query (about 40 s, 2 GB) and keeps them for every
later one. It also compiles trigger rules (step 5.1, text only, seconds with OpenRouter).
Without it, queries stay `pending` and new triggers stay "Compiling".

Evidence marks (step 5.7) have their **own worker** too, so a busy live event never holds up a
search (step 5.12, ADR 0044):

```bash
celery -A shared.jobs.celery_app worker --pool=solo -Q marks -n marks@%h
```

Without it, events and opened results show their marks as being made until it starts. With
`MARKS_LOCAL_MODEL=true` it loads the local VLM as well.

Every worker keeps a heartbeat in Redis (`worker:heartbeat:<queue>`, refreshed every 10 s,
expires after 30 s; ADR 0045). When a query has waited 10 s, the Investigate page uses it with
the queue to say why: the query worker isn't running, it is busy with N jobs in front of the
query, or the query is no longer in the queue (Redis restarted or emptied: use **Run again**).

Camera source URIs are encrypted with `FERNET_KEY` and never returned by the API. The key in
`.env.example` is a **shared development key**: generate a private one
(command in `.env.example`) and re-enter the camera URIs before using real credentials.

## Change detection

Only footage where something happens is kept (ADR 0010). The defaults are the `DETECT_*`
values in `.env.example`. The default changed share is **0.1 %** of the picture
(`DETECT_CHANGED_FRACTION=0.001`, lowered from 0.5 % because one person in a wide view covers
only 0.05–0.3 %). The Celery worker reads it at start-up, so restart the worker after pulling
this change. A camera can override the defaults, and add polygons to ignore, in its
`detection_config` JSON, e.g.
`{"changed_fraction": 0.01, "masks": [[[0, 0], [0.3, 0], [0.3, 0.4]]]}` (points are 0–1 of
the image width/height).

To see what the detector finds in a video, and to try other values:

```bash
python -m shared.video.detect test-data/camera-01/person-enters.mp4
python -m shared.video.detect clip.mp4 --config "{\"changed_fraction\": 0.01}"
```

## Live ingestion

Live RTSP cameras are watched by their own process (ADR 0014). It needs the infrastructure
running, the migrations applied and FFmpeg on `PATH`:

```bash
python -m services.ingestion
```

- It watches every **enabled RTSP camera** and reads the camera list again every 30 s, so
  cameras added, disabled or edited in the UI are picked up without a restart.
- Per camera, one FFmpeg process (one RTSP connection) records the stream into 5 s fragments
  (copied, not re-encoded) and passes one frame per second to the change detector. Only the
  activity is stored, with 10–15 s before and after (whole fragments). Long activity is stored
  as back-to-back segments of about 30 s (ADR 0015). Still stretches become static periods with
  a reference picture, and time while a camera is unreachable becomes an `offline` static period.
- A dropped stream is retried after 1, 2, 5, 10 s, then every 30 s.
- Footage waits in `data/outbox/` until MinIO and PostgreSQL have it, so short outages lose
  nothing. Footage that can't be stored at all (damaged) is moved to `data/outbox-failed/`.
  `data/` is git-ignored.
- Camera status and the latest snapshot go to Redis and MinIO every 5 s; the Live cameras page
  shows them.
- Stop it with **Ctrl+C** (Ctrl+Break and SIGTERM work too): open segments are stored before it
  exits. Only one can run at a time; a second one exits with a message.

The settings are in the "Live ingestion" block of `.env.example`.

### Simulated cameras

The Compose profile `sim` adds two cameras that loop a video into MediaMTX:
`rtsp://127.0.0.1:8554/cam-01` and `rtsp://127.0.0.1:8554/cam-02`.

```bash
python -m tests.ingestion.videos test-data/sim    # make the default clips (once; not committed)
docker compose --profile sim up -d                # start sim-cam-01 and sim-cam-02
```

The default clips are 60 s with one burst of movement (`cam-01`) and 90 s with two (`cam-02`).
To loop other videos instead, set `SIM_CAM01_VIDEO` / `SIM_CAM02_VIDEO` in `.env`. Add the two
cameras on the Cameras page (type RTSP, the URLs above). To test a dropped stream, use
`docker compose stop sim-cam-01`, then `docker compose start sim-cam-01`.
`docker compose --profile sim down` stops everything, including the sim cameras.

## Vision-language model (VLM)

From Phase 3, a VLM describes the stored footage (ADR 0019). The code is adapted from a proven
reference implementation: one OpenAI-compatible client, and one in-process fallback.

- **With an API key** (`VLM_API_KEY`, or `OPENROUTER_API_KEY`, in `.env`): OpenRouter, model
  `qwen/qwen3-vl-30b-a3b-instruct`, about 5–10 s per request. Get a key at
  https://openrouter.ai/keys. **With a key set, frames of the analysed footage are sent to
  OpenRouter: use it only with test videos.**
- **Without a key:** `Qwen/Qwen2.5-VL-3B-Instruct` runs inside the process on the CPU. It needs
  about 7.5 GB of **free** memory, downloads the model (about 7 GB) on first use, and takes a minute or more per
  request.
- **The pilot** points `VLM_BASE_URL` at its own vLLM server (with `VLM_BACKEND=api` and no key),
  so real footage stays on the local network. No code change.

`VLM_BACKEND=auto` (the default) picks the API when a key is set; `api` / `local` force one. The
other `VLM_*` settings are in `.env.example`.

Check the setup with one picture:

```bash
python -m shared.model_adapters.check_vlm                  # a generated picture: a red ball and a blue box
python -m shared.model_adapters.check_vlm photo.jpg        # your own picture(s)
python -m shared.model_adapters.check_vlm --backend local  # force the in-process model
```

It prints the backend, the model, the time taken, the token counts and the answer.

Check the OpenRouter key's spend and what is left, without calling a model (free):

```bash
python -m shared.model_adapters.check_openrouter                       # the model in VLM_MODEL
python -m shared.model_adapters.check_openrouter --model google/gemma-4-31b-it:free  # any model id
python -m shared.model_adapters.check_openrouter --estimate 2500 300   # cost of one call (tokens in, out)
```

It prints the key's spending cap and what is left of it, the spend today, this week, this month
and in total, the free-model (`:free`) requests used today (50 a day before 10 credits are
bought, 1000 after; 20 a minute), and each model's price and whether it accepts images. The
account's balance needs a management key, so it is not shown. Tests that
call the real models are marked `models` and run only with `RUN_MODEL_TESTS=1`
(`RUN_MODEL_TESTS=1 pytest -m models`); CI never runs them.

## Analysis of stored footage

Every new segment, live or uploaded, is analysed automatically (ADR 0021): it is cut into 12 s
windows that overlap by 3 s; per window, 6 keyframes are saved to MinIO, the VLM describes the
window as structured JSON (summary, people and objects, actions from a fixed vocabulary,
uncertainties, confidence), and the description and keyframes are embedded into the two search
indexes. With OpenRouter a window takes about 5–10 s.

Each segment and window has a status (`pending` → `processing` → `done` / `failed`). Temporary
trouble (VLM, MinIO or PostgreSQL unreachable) is retried after 30 s, 2 min and 10 min; a
rejected request or a used-up quota fails at once, with the provider's message.

```bash
python -m services.analysis.inspect SEGMENT_ID                   # what the VLM wrote, with keyframe links
python -m services.analysis.inspect --camera "Front door" --latest 3
python -m services.analysis.requeue --status pending --since 2h  # queue footage on purpose
python -m services.analysis.requeue --status failed              # retry after fixing the cause
python -m services.analysis.requeue --status stuck               # retry segments whose worker stopped
```

The Cameras page does the same without the command line (ADR 0024). In **Stored segments**, a
failed row has a **Retry** button, and so does a row marked "Analysis stuck": `processing` with
no progress for `ANALYSIS_STUCK_MINUTES` (default 15), usually because its worker stopped.
**Retry failed (N)** retries every failed segment of the camera within the panel's From/To, after
a confirmation that names the count and where the frames go (OpenRouter, another API host or the
local model; ADR 0025). A retry only helps once the cause is fixed; the reason is in the
analysis worker log and in `inspect`.

Footage stored before Phase 3 is `pending`: queue it with `requeue` (with an API key this sends
its keyframes to OpenRouter, so test videos only). On start, an analysis worker queues the
`pending` segments of the last 24 h (`ANALYSIS_SWEEP_HOURS`). `ANALYSIS_ENABLED=false` turns
automatic analysis off (ADR 0022): new segments stay `pending` until requeued. The e2e stack runs
with analysis off.

## Triggers

Every analysed window is checked right away against the enabled triggers **of its own camera**
(step 5.2, ADR 0033), uploads included; a trigger assigned to CAM-01 is never even loaded for
CAM-02. A structured rule needs its actions in order within its gap (across earlier windows of
the camera, the last action in the new window) and its entity classes; a semantic rule needs the
window's search score for the rule (as on Investigate) to reach `TRIGGER_SEMANTIC_MIN_SCORE`
(0.6), or `TRIGGER_SEMANTIC_VERIFIED_MIN_SCORE` (0.25) when the rule asks for verification and the
backend is the API, so the VLM checks every such match on the frames (ADR 0040). A rule about what
someone is doing with something, without moving it ("using a mobile phone", "smoking"), has no
action word and is compiled as semantic. The analysis prompt names what the camera's enabled
semantic triggers look for, so the description says so when it is seen (ADR 0041,
`ANALYSIS_WATCH_TRIGGERS`); only footage analysed while the trigger is enabled is helped. When the
rule asks for it, the VLM verifies the match on the stored keyframes: rejected
makes no event; with the local model, or when the VLM fails, the event is created anyway and
marked "not verified" / "couldn't be verified". The confidence is the verification's, else the
lowest window's, and must reach the trigger's minimum. The same trigger on the same camera within
its cooldown extends the event instead of making a new one.

An event is **held** until the footage up to its post-roll is stored, then its evidence (the
segments from the pre-roll to the post-roll) is written and the alert goes out on
`WS /live/events`. For an upload that is at once; for a live camera when a segment reaching the
end of the post-roll is stored, the camera stops recording, or at the latest
`max_segment_seconds` + 30 s later (a check every 10 s by the `default` worker). On this laptop
an alert comes about 60–90 s after the action (ADR 0033). `TRIGGERS_ENABLED=false` turns
evaluation off.

## Evidence marks

Event evidence and opened Investigate results show **where** the people and objects are (step
5.7, ADR 0038): the VLM is asked for boxes about once a second of the clip (at most
`MARKS_MAX_KEYFRAMES`, 60, sent at 1024 px), the boxes are linked into tracks and followed
between those pictures with optical flow. Then each track is shown to the VLM on its own,
outlined in its surroundings, and asked whether it fits the trigger or question ("someone using
a mobile phone": the people using one, not everyone in the room); the person holding a picked
object is picked with it (ADR 0043). The player draws only those over the video, in colour with
a label; **Marks on/off** hides them. When the VLM refuses (out of quota, HTTP 402) the marking
fails with that reason, the earlier boxes stay, and opening the event tries again. The footage itself never
changes; an event's export has a second choice, **With marks**, with the boxes drawn in.

- Events are marked by the `marks` worker after their alert (the alert never waits), and again
  when the event is extended; an Investigate result when it is opened. Marks arrive a few minutes
  after the alert (one VLM call per keyframe). Each extension queues a marking, but one queued
  for a version of the event that is already marked returns at once (ADR 0044).
- **Off with the local model** (`VLM_BACKEND=local`, or no key) unless `MARKS_LOCAL_MODEL=true`
  (step 5.8, ADR 0039); when off, the player says so. Switch it on where the model runs on a GPU
  (CUDA, or Apple MPS on a Mac): the keyframes are grounded one at a time, so an event's marks
  take several minutes, and the `marks` worker loads the model too (about 7.5 GB for the 3B
  model). Lower `MARKS_MAX_KEYFRAMES` or `MARKS_IMAGE_MAX_SIDE` to make it quicker. Restart the
  API and the workers after changing it; events and results already marked "off" stay so until
  the event is extended. With an API key the frames go to that server: test videos only, as for
  every VLM call.
- `MARKS_ENABLED=false` switches them off; `VLM_BBOX_FORMAT` (`auto`) is the model's box
  coordinates: pixels for Qwen2/2.5, a 0–1000 grid for Qwen3.

## Search

A plain-English query finds the analysed windows that show it (ADR 0023). Inside the camera and
time filters, the candidates are the 50 nearest VLM descriptions (text index), the 50 nearest
windows by their best keyframe (visual index) and the 20 best full-text matches of the
descriptions. Each candidate is scored on five signals and ranked by their weighted sum
(step 4.2):

| Signal | What it measures |
|---|---|
| text | how close the query is to the window's description (bge) |
| visual | how close the query is to the window's best keyframe (SigLIP 2) |
| keyword | the query's words in the description (PostgreSQL full-text search) |
| action | the actions the query names ("parks" → `vehicle_park`) found in the window |
| event | the confidence of an event covering the window (from Phase 5) |

The weights (`QUERY_WEIGHT_*`), the similarity ranges that count as 0 and 1 (`QUERY_TEXT_LOW`,
`_HIGH`, `QUERY_VISUAL_LOW`, `_HIGH`) and the minimum score of a hit (`QUERY_MIN_SCORE`) are
settings; a signal that doesn't apply to a query (no action named, no events) is left out of the
sum. A query about something that isn't in the footage finds nothing. `--ranking rrf` ranks
by step 3.4's reciprocal rank fusion of the two vector lists instead, for comparison.

```bash
python -m services.query_engine.search "a person rings the doorbell"
python -m services.query_engine.search "someone left a bag on CAM-02 yesterday afternoon"
python -m services.query_engine.search "a car parks" --camera "Car park" --since 24h
python -m services.query_engine.search "someone runs" --start 2026-10-28T09:00 --end 2026-10-28T10:00 --json
```

**Cameras and times in the query** become filters (step 4.1), and only the rest is searched; the
command prints what it understood (`understood: camera CAM-02, yesterday afternoon; searching
for: someone left a bag`):

- **Cameras:** any camera's name as whole words, not case-sensitive, with spacing, dashes and
  leading zeros ignored (`cam 2` finds `CAM-02`).
- **Times:** `today`, `yesterday`, `tonight`, `last night`, `this morning` / `afternoon` /
  `evening` (also after `yesterday` or a date), `last 2 hours` / `past 30 min` / `in the last 3
  days`, `since 9am` / `since yesterday`, `between 14:00 and 15:30` / `from 2pm to 3pm`,
  `at 14:20` / `around noon` (30 min either side), `on 2026-03-07` / `7 March` / `March 7th`,
  `on Monday` / `last Monday`. A time needs a colon or am/pm; a bare number is never a time.
- They're read in this machine's time zone (`--timezone Asia/Karachi` to choose). `--camera`,
  `--since`, `--start` and `--end` win over the query; `--no-parse` searches the text as it is.

Each hit shows the camera, the window's time, the fused score and its parts (text and visual
similarity with their rank in each index, keyword and action scores), the description and a `play:` link
that opens the segment in the browser at that window (`#t=start,end`). `--camera` is not
case-sensitive and can repeat; times without a zone are local.

**Evidence results** (`--evidence`, step 4.3): the 10 best hits take their neighbouring window
before and after (for context), windows at most 2 s apart merge into one clip, and clips on the
same camera at most 10 minutes apart (`QUERY_GROUP_GAP_MINUTES`, ADR 0027) form one result.
Each result lists the parts to play, segment by segment, and the gaps between them, which are
never played as if continuous:

```
1. CAM-02  2026-03-07 14:20:51 - 14:27:29  best 0.903, 3 hit(s) of 5 window(s)
   play 14:20:51-14:21:48: segment … 12.0-69.0 s
   gap: 5 min 12 s not shown
   play 14:27:00-14:27:29: segment … 0.0-29.0 s
```

### Phase 3 acceptance

Known videos with hand-checked ground truth (`test-data/acceptance/virat/*.yaml`, see its README
for the clips) go through the real pipeline, in this process, on a scratch database and bucket
of their own:

```bash
RUN_MODEL_TESTS=1 pytest -m acceptance -s tests/acceptance
```

It passes when every query finds its interval in the top 3 and enough of the actions are found
(80 %, or a file's own `actions_needed`; a query marked `known_miss` is reported but doesn't
fail), and writes a report to `data/acceptance/`. The queries also run with `--ranking rrf`'s rank
fusion, and the hybrid ranking must pass at least as many. With an API key the clips' keyframes
go to OpenRouter (the VIRAT clips are public test footage). `ACCEPTANCE_KEEP=1` keeps the
scratch database (`sentinel_acceptance`) and bucket afterwards, to look at the analysed windows
or re-rank them without analysing again; the next run empties them.

### Phase 4 acceptance

The same VIRAT clips go through the whole query pipeline (ADR 0030):

```bash
RUN_MODEL_TESTS=1 pytest -m acceptance -s tests/acceptance/test_phase4.py
```

Every query whose expected interval spans more than one analysis window runs as a real query; a
result among the top 3 must cover the whole interval, as one result. For the gap, the first clip
is stored twice on one camera 5 minutes apart; its query must give one result with a part in
each copy and a gap of at least 5 minutes between them. Verification runs with an API VLM and is
reported, not judged. The report goes to `data/acceptance/phase4-<time>.md`.

## Embedding models

Search compares vectors (embeddings): one for each VLM description (the text index) and one for
each keyframe (the visual index). Both models always run locally on the CPU (ADR 0020):

| Index | Model | Memory |
|---|---|---|
| Text: descriptions and typed queries | `BAAI/bge-base-en-v1.5` (768 values) | about 0.4 GB |
| Visual: keyframes, and typed text compared with them | `google/siglip2-base-patch16-224` (768 values) | about 1.5 GB |

Every process that analyses or searches loads its own copy. The models download from Hugging
Face on first use (about 2 GB); fetch them ahead of time, then check sizes, speed and a small
ranking test:

```bash
python -m shared.model_adapters.download_models
python -m shared.model_adapters.check_embeddings
```

After the download a machine can run offline with `HF_HUB_OFFLINE=1`. `EMBEDDING_THREADS` limits
the CPU threads (default: half the cores).

The models are **fixed per installation**: the first use records them in the `index_settings`
table, and a process configured for other models (`TEXT_EMBEDDING_MODEL`,
`IMAGE_EMBEDDING_MODEL`) refuses to start, because vectors from different models can't be
compared. Changing a model means analysing the footage again.

## Run the UI

Needs Node 24 and the API running (see above).

```bash
cd frontend
copy .env.local.example .env.local   # Windows (cp on Linux / macOS); points the UI at the API
npm install
npm run dev                          # http://localhost:3000 (the next free port if 3000 is taken)
```

The UI follows the Sentinel prototype (dark theme). What works so far:

- **Cameras:** add a camera, upload a video with its start time, follow its processing under
  "Recent uploads", and play the stored segments. A camera's **timeline** shows stored
  segments, static periods and offline stretches for the last hour, 6 hours, 24 hours or a
  chosen day; click a segment to play it. **Disable** / **Enable** on an RTSP camera's card
  stops or starts recording (within 30 s). The bin button deletes a camera with all its data,
  after a confirmation that says what goes.
- **Live cameras:** the latest picture of every RTSP camera, refreshed every 5 s, with its
  status (Live, Connecting, Offline, Disabled) and an Activity marker. It says so when live
  ingestion isn't running. A tile opens that camera's timeline.
- **Investigate:** a question in plain English, optional cameras and From/To. The cameras and
  times the question names show as chips ("Camera: CAM-02", "Time: Yesterday"); removing one
  searches again without it. The four stages of the search tick off live (WebSocket, polling as
  a fallback). Results are "Possible match" until the VLM verifies them ("Verified 87%", its
  reason on hover); rejected ones leave the list, and results it didn't check are listed under
  "Not verified" (with the local model nothing is verified, ADR 0029). The evidence player plays
  a result's parts in order and shows "5 minutes 12 seconds not shown" between separated parts,
  with a bar of the parts and gaps. The query id stays in the URL (`?q=…`), and coming back to
  Investigate reopens the last query opened in this browser (**New search** empties the page).
  **Recent searches** lists every query, newest first, with its status and counts, and has a
  search box (every typed word in the question, any order). Open one to see its stored results without searching again, **Run again** to ask it again now, or delete
  it with its results. Everyone using the UI sees the same list (no login yet).

- **Triggers** (step 5.5): every trigger with its rule, what it was understood as, its cameras,
  state (Compiling…, Couldn't compile, Enabled, Disabled) and events; Enable/Disable, Edit,
  Delete (the dialog says how many events go with it). The builder (`/triggers/new`,
  `/triggers/{id}`) has four parts: the rule and name (after saving, "Understood as": the action
  sequences and gap, or "Similar to …"; Compile again on failure); the cameras; the minimum
  confidence, cooldown, evidence before/after and VLM verification; and **Test and enable**:
  run the rule on an uploaded video, the last hour, the last 24 hours or a range, see every
  would-be event (would report, rejected by the VLM, below the confidence) and play its
  evidence, then Enable.
- **Events:** the events to review (New by default; Confirmed, Dismissed, All; filters by camera
  and trigger, also from a trigger's link). An event plays its evidence with the gaps, lists the
  matched actions, the verification and (live cameras) the alert delay; **Confirm** / **Dismiss**
  with an optional note (and back to review); **Export** → **Download** of one MP4, *Original* or
  *With marks*; Delete. Boxes around the people and objects are drawn over the video once the
  marks are made (step 5.7), with a **Marks on/off** switch; opened Investigate results get them
  too.
- **Live alerts:** every page keeps a connection to `WS /live/events`: a reported event shows a
  toast "Object left behind · CAM-01 · 14:21" with **View**, and the Events link in the sidebar
  counts the new events.
- **Overview:** cameras online, active triggers, events to review, the latest five events and the
  state of the API, database, video storage, VLM and live ingestion.
- **Settings:** the main configuration values, read-only (`GET /settings`: no keys or camera
  addresses); they are changed in `.env`.

Checks: `npm run lint`, `npm test` (unit tests), `npm run build`. CI runs these.

End-to-end tests (Playwright, real Chrome) drive the whole stack on **data of their own**, so
the development data stays clean. Start Docker with the sim cameras
(`docker compose --profile sim up -d`), then run `npm run e2e`. It needs FFmpeg on `PATH` and
the venv in `.venv`, and is not part of CI. Playwright starts:

- `python -m tests.e2e_stack`: an e2e backend with its own PostgreSQL database
  (`sentinel_e2e`, migrated), MinIO bucket (`sentinel-e2e`), Redis database (1) and ingestion
  folder (`data/e2e/`), all emptied at every run. It runs the API on `127.0.0.1:8100`, a worker
  and live ingestion; their logs are in `data/e2e/logs/`.
- a dev server on port 3100 that talks to that API.

Your own API, worker, live ingestion and `npm run dev` can keep running alongside; only ports
8100 and 3100 must be free. The sim cameras are shared, read-only.

## Git workflow

- `develop` is the base branch. Start every piece of work from the latest `develop`
  on a feature branch, e.g. `feature/<short-name>`.
- Feature branches merge into `develop` through a pull request.
- Releases merge `develop` into `main` through a release pull request.
- Never commit directly to `develop` or `main`.
