"""Thin wrapper around the Rust CLI (core/target/release/rayink-core)."""
import json
import os
import subprocess
import tempfile
import numpy as np
from .ref.bdconst import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("RAYINK_CORE_BIN") or os.path.join(
    ROOT, "core", "target", "release", "rayink-core" + (".exe" if os.name == "nt" else "")
)
VGPU_BIN = os.environ.get("RAYINK_VGPU_BIN") or os.path.join(
    ROOT, "core", "target", "release", "vgpu" + (".exe" if os.name == "nt" else "")
)
GPUGEN_BIN = os.environ.get("RAYINK_GPUGEN_BIN") or os.path.join(
    ROOT, "core", "target", "release", "gpugen" + (".exe" if os.name == "nt" else "")
)
TMP_DIR = os.path.join(ROOT, "out", "tmp")

NOMINAL_GEOMETRY = dict(r0_mm=24.0, track_pitch_um=0.32, cb_nm=74.5, theta0_turns=0.0)


def ensure_built():
    if not os.path.exists(BIN):
        os.makedirs(TMP_DIR, exist_ok=True)
        env = dict(os.environ, TEMP=TMP_DIR, TMP=TMP_DIR, TMPDIR=TMP_DIR)
        subprocess.check_call(["cargo", "build", "--release"], cwd=os.path.join(ROOT, "core"), env=env)


def _run(cmd, job, extra=(), quiet=False):
    ensure_built()
    os.makedirs(TMP_DIR, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=TMP_DIR, delete=False) as f:
        json.dump(job, f)
        path = f.name
    try:
        p = subprocess.run([BIN, cmd, path, *map(str, extra)], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL if quiet else None, check=True)
    finally:
        os.unlink(path)
    return json.loads(p.stdout)


def generate(job, bis_suffix=False, quiet=False):
    return _run("gen", job, ["--bis-suffix"] if bis_suffix else (), quiet=quiet)


def generate_gpu(job, dll=None, batch=0, warmup=0, bis_suffix=False, quiet=False):
    ensure_built()
    if not os.path.exists(GPUGEN_BIN):
        raise FileNotFoundError("gpugen binary not found: %s (build with cargo build --release)" % GPUGEN_BIN)
    os.makedirs(TMP_DIR, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=TMP_DIR, delete=False) as f:
        json.dump(job, f)
        path = f.name
    extra = ["--json"]
    if dll:
        extra += ["--dll", dll]
    if batch:
        extra += ["--batch", str(batch)]
    if warmup:
        extra += ["--warmup", str(warmup)]
    if bis_suffix:
        extra.append("--bis-suffix")
    try:
        p = subprocess.run([GPUGEN_BIN, path, *extra], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL if quiet else None, check=True)
    finally:
        os.unlink(path)
    return json.loads(p.stdout)


def verify(job, variants_every=0, acc=None, dump=None, quiet=False):
    extra = []
    if variants_every:
        extra += ["--variants-every", variants_every]
    if acc:
        extra += ["--acc", *acc]
    if dump:
        extra += ["--dump", *dump]
    return _run("verify", job, extra, quiet=quiet)


def verify_gpu(job, variants_every=64, acc=None, dll=None, batch=0, quiet=False):
    ensure_built()
    if not os.path.exists(VGPU_BIN):
        raise FileNotFoundError("vgpu binary not found: %s (build with cargo build --release)" % VGPU_BIN)
    os.makedirs(TMP_DIR, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=TMP_DIR, delete=False) as f:
        json.dump(job, f)
        path = f.name
    extra = ["--json", "--variants-every", str(variants_every)]
    if dll:
        extra += ["--dll", dll]
    if batch:
        extra += ["--batch", str(batch)]
    if acc:
        extra += ["--acc", *map(str, acc)]
    try:
        p = subprocess.run([VGPU_BIN, path, *extra], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL if quiet else None, check=True)
    finally:
        os.unlink(path)
    return json.loads(p.stdout)


def load_levels(path):
    return np.fromfile(path, dtype=np.int8)


def load_acc(path, nr, nt, k):
    raw = np.fromfile(path, dtype=np.float32)
    a = raw[:nr * nt * k * 2].reshape(nr, nt, k, 2)
    n = raw[nr * nt * k * 2:].reshape(nr, nt, k)
    return a[..., 0] + 1j * a[..., 1], n
