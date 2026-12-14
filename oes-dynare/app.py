"""OES Dynare service: solves a Dynare .mod file with GNU Octave + Dynare and returns JSON.

POST /run   {"mod": "<contents of a .mod file>"}
GET  /health
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "runner.m"
TIMEOUT_S = int(os.environ.get("OES_DYNARE_TIMEOUT", "90"))
MAX_MOD_BYTES = 60_000
MAX_LOG_CHARS = 200_000
RUN_AS = os.environ.get("OES_DYNARE_USER")  # unprivileged user for Octave, set in the Dockerfile

# A .mod file may contain MATLAB/Octave statements, so code that can reach the shell,
# the file system or the network is refused before Dynare sees it.
BLOCKED_WORDS = [
    "system", "unix", "dos", "shell_cmd", "popen", "popen2", "pclose", "fork", "exec",
    "eval", "evalin", "evalc", "feval", "assignin", "builtin", "str2func", "inline",
    "cellfun", "arrayfun", "structfun",
    "fopen", "fwrite", "fputs", "fdisp", "fileread", "textread", "textscan", "importdata",
    "delete", "unlink", "rmdir", "mkdir", "rename", "movefile", "copyfile", "cd", "chdir",
    "dir", "ls", "glob", "readdir", "tempdir", "tempname",
    "urlread", "urlwrite", "webread", "webwrite", "websave", "ftp", "socket",
    "save", "load", "dlmwrite", "dlmread", "csvwrite", "csvread", "writematrix", "readmatrix",
    "getenv", "setenv", "putenv", "exit", "quit", "kill", "java", "javaObject", "javaMethod",
    "py", "pkg", "addpath", "rmpath", "mex", "loadlibrary", "calllib",
    "verbatim",
]
BLOCKED_RE = re.compile(r"\b(" + "|".join(map(re.escape, BLOCKED_WORDS)) + r")\b")
BLOCKED_MACRO_RE = re.compile(r"@#\s*include")
# Words that are harmless in Octave and common as economic variable names (py = price of output,
# cd = credit default, ...). They are allowed when the model declares them as var, varexo or parameters.
ALLOWED_IF_DECLARED = {"py", "ls", "dir", "cd", "kill", "glob"}
DECL_RE = re.compile(r"(?<![\w.])(?:var|varexo|varexo_det|parameters)\b([^;]*);", re.S)


def declared_names(text: str) -> set[str]:
    """Names declared in var / varexo / parameters statements (options, TeX names and long names removed)."""
    names: set[str] = set()
    no_comments = re.sub(r"//[^\n]*|%[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    for m in DECL_RE.finditer(no_comments):
        body = re.sub(r"\$[^$]*\$|\([^)]*\)", " ", m.group(1))
        names.update(re.findall(r"[A-Za-z_]\w*", body))
    return names

app = FastAPI(title="OES Dynare service", version="1.0.0")
origins = [o.strip() for o in os.environ.get("OES_ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

_lock = threading.Semaphore(int(os.environ.get("OES_DYNARE_CONCURRENCY", "1")))


class RunRequest(BaseModel):
    mod: str = Field(..., description="Contents of a Dynare .mod file")


def check_mod(text: str) -> None:
    if len(text.encode()) > MAX_MOD_BYTES:
        raise HTTPException(413, f"The model file is larger than {MAX_MOD_BYTES // 1000} KB.")
    if not re.search(r"\bmodel\b", text):
        raise HTTPException(422, "No model block found. A .mod file needs a 'model; ... end;' block.")
    declared = declared_names(text)
    m = next((x for x in BLOCKED_RE.finditer(text)
              if not (x.group(0) in ALLOWED_IF_DECLARED and x.group(0) in declared)), None)
    m = m or BLOCKED_MACRO_RE.search(text)
    if m:
        line = text.count("\n", 0, m.start()) + 1
        raise HTTPException(
            422,
            f"Line {line}: '{m.group(0)}' is not allowed in the online lab (no file, shell or network "
            "commands, also in comments). Rename it (for a variable, add a suffix such as "
            f"'{m.group(0)}_t'), remove it, or run the model in Dynare on your own computer.",
        )


def clean_log(text: str) -> str:
    drop = ("gnuplot", "graphics toolkit", "iconv failed", "Communication with gnuplot",
            "uses a one-directional pipe", "Interpreter so most", "will not be reflected",
            "example, if the plot window", "be notified and will not", "The qt toolkit",
            "ignoring const execution_exception", "X13 binary", "x13as", "dseries toolbox")
    lines = [ln for ln in text.splitlines() if not any(d in ln for d in drop)]
    out = "\n".join(lines).strip()
    return out[:MAX_LOG_CHARS]


def _num(x):
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _as_matrix(x):
    if x is None:
        return None
    if not isinstance(x, list):
        return [[x]]
    if x and not isinstance(x[0], list):
        return [x] if len(x) > 1 else [[x[0]]]
    return x


def shape_result(raw: dict, log: str) -> dict:
    names = _as_list(raw.get("endo_names"))
    res: dict = {"ok": bool(raw.get("ok")), "log": log}
    if not raw.get("ok"):
        res["error"] = raw.get("error", "Dynare stopped with an error; see the log.")
        return res
    ss = _as_list(raw.get("steady_state"))
    res["steady_state"] = [{"name": n, "value": _num(v)} for n, v in zip(names, ss)]
    res["parameters"] = [{"name": n, "value": _num(v)}
                         for n, v in zip(_as_list(raw.get("param_names")), _as_list(raw.get("params")))]
    res["shocks"] = _as_list(raw.get("exo_names"))
    if "eig_mod" in raw:
        mods = [float(v) for v in _as_list(raw["eig_mod"])]
        n_unstable = sum(1 for v in mods if v > 1 + 1e-6)
        n_fwd = int(raw.get("n_forward", 0))
        res["blanchard_kahn"] = {
            "eigenvalue_moduli": [None if v >= 1e299 else v for v in mods],
            "n_unstable": n_unstable,
            "n_forward": n_fwd,
            "satisfied": n_unstable == n_fwd,
        }
    irfs = raw.get("irfs") or {}
    ss_map = dict(zip(names, ss))
    out_irfs = []
    for key, path in irfs.items():
        for shock in res["shocks"]:
            if key.endswith("_" + shock):
                var = key[: -(len(shock) + 1)]
                out_irfs.append({"variable": var, "shock": shock, "values": _as_list(path),
                                 "steady_state": _num(ss_map.get(var))})
                break
    res["irfs"] = out_irfs
    var_names = _as_list(raw.get("var_names")) or names
    V = _as_matrix(raw.get("var"))
    if V and len(V) == len(var_names):
        sd = [math.sqrt(max(V[i][i], 0.0)) for i in range(len(V))]
        corr = [[(V[i][j] / (sd[i] * sd[j]) if sd[i] > 0 and sd[j] > 0 else None) for j in range(len(V))]
                for i in range(len(V))]
        res["moments"] = {"variables": var_names, "std": sd, "variance": [V[i][i] for i in range(len(V))],
                          "correlation": corr}
        AC = _as_matrix(raw.get("autocorr"))
        if AC and len(AC) == len(var_names):
            res["moments"]["autocorrelation"] = AC
    return res


def run_dynare(mod_text: str) -> dict:
    work = Path(tempfile.mkdtemp(prefix="oes-dynare-"))
    try:
        (work / "model.mod").write_text(mod_text)
        shutil.copy(RUNNER, work / "runner.m")
        cmd = ["octave", "--no-gui", "--no-window-system", "--norc", "-q", "runner.m"]
        if RUN_AS:
            shutil.chown(work, user=RUN_AS)
            for f in work.iterdir():
                shutil.chown(f, user=RUN_AS)
            cmd = ["runuser", "-u", RUN_AS, "--", "prlimit", "--as=1500000000", "--nproc=64",
                   f"--cpu={TIMEOUT_S}", "--fsize=50000000", "--"] + cmd
        env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": str(work), "LANG": "C.UTF-8"}
        try:
            p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"The model took longer than {TIMEOUT_S} s and was stopped.", "log": ""}
        log = clean_log(p.stdout + ("\n" + p.stderr if p.stderr else ""))
        rj = work / "result.json"
        if not rj.exists():
            return {"ok": False, "error": "Dynare stopped before finishing; see the log.", "log": log}
        raw = json.loads(rj.read_text())
        return shape_result(raw, log)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.get("/health")
def health():
    return {"status": "ok", "service": "oes-dynare"}


@app.post("/run")
def run(req: RunRequest):
    check_mod(req.mod)
    if not _lock.acquire(timeout=TIMEOUT_S):
        raise HTTPException(503, "The DSGE server is busy. Please try again in a minute.")
    try:
        return run_dynare(req.mod)
    finally:
        _lock.release()
