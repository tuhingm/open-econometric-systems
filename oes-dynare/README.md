# OES Dynare service

Solves Dynare `.mod` files for the **DSGE Lab** page of Open Econometric Systems
(`tuhingm.github.io/almamun/oes/dsge/`). The rest of OES runs in the browser; DSGE models need
Dynare, so this small service runs **GNU Octave 8.4 + Dynare 6.0** (both free, GPL) in Docker.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok"}` |
| POST | `/run` | `{"mod": "<.mod file text>"}` | steady state, parameters, Blanchard-Kahn check, impulse responses, moments, full Dynare log |

Errors in the model come back with `ok: false` and Dynare's message (with the line number) in `log`.

## Safety

A `.mod` file can contain MATLAB/Octave statements, so the service:

- refuses files that use shell, file, network or `eval`-type commands (`system`, `fopen`, `save`,
  `eval`, `verbatim`, `@#include`, ...; the list is `BLOCKED_WORDS` in `app.py`);
- runs Octave as an unprivileged user in a temporary folder that is deleted afterwards, with limits on
  CPU time (90 s), memory and file size;
- runs one model at a time (`OES_DYNARE_CONCURRENCY`).

## Deploy on Render

The service is in the repository's `render.yaml` as `oes-dynare` (Docker, free plan). In Render:
**New → Blueprint**, pick this repository, and apply. The URL will be
`https://oes-dynare.onrender.com` (or similar: copy it into `API` at the top of `oes/dsge/index.html`
on the website if Render gives a different name). On the free plan the service sleeps after 15 minutes
without requests; the first run after that waits about a minute while it wakes up.

## Run locally

    docker build -t oes-dynare oes-dynare
    docker run --rm -p 10000:10000 oes-dynare
    curl -s localhost:10000/health

Then open the DSGE Lab page with `?api=http://localhost:10000`.

## Tests

    pip install fastapi uvicorn httpx pytest
    OES_DYNARE_USER= python -m pytest oes-dynare/tests     # needs octave and dynare installed
