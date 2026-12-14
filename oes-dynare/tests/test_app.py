"""Run with: OES_DYNARE_USER= python -m pytest oes-dynare/tests (needs octave and dynare installed)."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

import app  # noqa: E402

RBC = """
var y c i k h w r a;
varexo e;
parameters beta alpha delta phi psi rho sigma_e h_ss;
beta = 0.99;  alpha = 0.33;  delta = 0.025;  phi = 1;
rho = 0.95;   sigma_e = 0.007;  h_ss = 1/3;
model;
  exp(-c) = beta * exp(-c(+1)) * (alpha * exp(y(+1) - k) + 1 - delta);
  psi * exp(phi*h) * exp(c) = exp(w);
  exp(w) = (1 - alpha) * exp(y - h);
  exp(r) = alpha * exp(y - k(-1));
  exp(y) = exp(a) * exp(alpha*k(-1)) * exp((1 - alpha)*h);
  exp(k) = (1 - delta) * exp(k(-1)) + exp(i);
  exp(y) = exp(c) + exp(i);
  a = rho * a(-1) + e;
end;
steady_state_model;
  r = log(1/beta - 1 + delta);
  KY = alpha / exp(r);
  k_h = KY^(1/(1 - alpha));
  h = log(h_ss);
  k = log(k_h * h_ss);
  y = log(k_h^alpha * h_ss);
  i = log(delta * exp(k));
  c = log(exp(y) - exp(i));
  w = log((1 - alpha) * exp(y) / h_ss);
  psi = exp(w) / (h_ss^phi * exp(c));
  a = 0;
end;
shocks; var e; stderr sigma_e; end;
steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600, periods=0) y c i h w;
"""

needs_octave = pytest.mark.skipif(shutil.which("octave") is None, reason="octave not installed")
client = TestClient(app.app)


def test_blocked_command():
    r = client.post("/run", json={"mod": RBC.replace("steady;", "x = system('id');\nsteady;")})
    assert r.status_code == 422 and "system" in r.json()["detail"]


@needs_octave
def test_rbc_solves():
    j = client.post("/run", json={"mod": RBC}).json()
    assert j["ok"], j.get("error")
    assert j["blanchard_kahn"]["satisfied"]
    ss = {d["name"]: d["value"] for d in j["steady_state"]}
    assert abs(ss["h"] - __import__("math").log(1 / 3)) < 1e-8
    y = next(d for d in j["irfs"] if d["variable"] == "y")
    assert len(y["values"]) == 40 and y["values"][0] > 0
    assert j["moments"]["variables"] == ["y", "c", "i", "h", "w"]


@needs_octave
def test_syntax_error_reports_line():
    j = client.post("/run", json={"mod": RBC.replace("a = rho * a(-1) + e;", "a = rho * a(-1) + e + ;")}).json()
    assert not j["ok"] and "line" in j["log"]


def test_declared_names_allowed():
    assert app.declared_names("var y py (long_name='price') c;\nvarexo e;\nparameters a;") >= {"y", "py", "c", "e", "a"}
    app.check_mod("var py;\nvarexo e;\nmodel;\npy = 0.5*py(-1) + e;\nend;")   # no exception
    import fastapi
    try:
        app.check_mod("var y;\nvarexo e;\nmodel;\ny = e;\nend;\nls")
        raise AssertionError("undeclared ls should be refused")
    except fastapi.HTTPException:
        pass
