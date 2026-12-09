# © 2026 Tony dev web. SPDX-License-Identifier: MIT
"""Copies the shared library into the package and builds a wheel into dist/python/ (nothing is
uploaded). Run after `cargo build --release`, from anywhere."""
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PKG = os.path.join(HERE, "moteur_jepa")
names = {"darwin": "libmoteur_jepa.dylib", "win32": "moteur_jepa.dll"}
lib = os.path.join(ROOT, "target", "release", names.get(sys.platform, "libmoteur_jepa.so"))
if not os.path.exists(lib):
    sys.exit("build the library first: cargo build --release")
for old in glob.glob(os.path.join(PKG, "*moteur_jepa.*")):
    os.remove(old)
shutil.copy(lib, PKG)
out = os.path.join(ROOT, "dist", "python")
env = dict(os.environ)
if sys.platform == "darwin":
    # The wheel holds a library for this machine only: tag it so, not as the Python build's.
    import platform
    arch = platform.machine()
    env["_PYTHON_HOST_PLATFORM"] = "macosx-11.0-arm64" if arch == "arm64" else "macosx-10.12-" + arch
try:
    subprocess.check_call([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", out, HERE], env=env)
finally:
    os.remove(os.path.join(PKG, os.path.basename(lib)))
    shutil.rmtree(os.path.join(HERE, "build"), ignore_errors=True)
    for d in glob.glob(os.path.join(HERE, "*.egg-info")):
        shutil.rmtree(d)
print("wheel in", out)
