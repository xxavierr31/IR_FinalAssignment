#!/usr/bin/env bash
# Development workflow wrapper for CS419 Interactive Multimodal Image Search.
#
# Reuses a named Colab session, syncs clean source snapshots (excluding data,
# cache, secrets, git, weights), installs dependencies only when changed,
# runs remote tests/encoding, manages the Gradio app lifecycle, and packages
# the clean submission ZIP.

set -euo pipefail

# On macOS with Python 3.14 / uv-installed colab CLI, websocket/urllib may need
# an explicit CA bundle path.
if [[ -z "${SSL_CERT_FILE:-}" && -f "/etc/ssl/cert.pem" ]]; then
  export SSL_CERT_FILE="/etc/ssl/cert.pem"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${COLAB_SESSION:-cs419-dev}"
REMOTE_SRC_DIR="/content/app_src"
REMOTE_ARCHIVE="/content/.app_src_sync.tar.gz"
REMOTE_REQ_HASH_FILE="/content/.app_req_sha256"
REMOTE_APP_PID_FILE="/tmp/imagesearch_app.pid"
REMOTE_APP_LOG_FILE="/tmp/imagesearch_app.log"
ASSET_ROOT_OVERRIDE="${COLAB_ASSET_ROOT:-}"

# Helper: build a remote Python snippet that resolves IMAGESEARCH_ASSET_ROOT.
# Uses COLAB_ASSET_ROOT if provided; otherwise uses fast local VM SSD
# (/content/imagesearch_assets) and hydrates cache/ + data/val2017/ from
# Google Drive (/content/drive/MyDrive/CS419_ImageSearch_Assets) if mounted.
remote_asset_root_py() {
  cat <<'PYEOF'
import os, shutil, zipfile
from pathlib import Path

override = os.environ.get("DEV_ASSET_ROOT_OVERRIDE", "").strip()
drive_assets = Path("/content/drive/MyDrive/CS419_ImageSearch_Assets")

if override:
    asset_root = Path(override)
else:
    asset_root = Path("/content/imagesearch_assets")
    if drive_assets.is_dir():
        # Hydrate cache files from Drive if missing locally
        local_cache = asset_root / "cache"
        drive_cache = drive_assets / "cache"
        if drive_cache.is_dir():
            local_cache.mkdir(parents=True, exist_ok=True)
            for fname in ("embeddings.npy", "gallery.index", "metadata.json", "manifest.json"):
                src = drive_cache / fname
                dst = local_cache / fname
                if src.is_file() and not dst.is_file():
                    shutil.copy2(src, dst)
        # Hydrate val2017 images onto fast local SSD from Drive archive if missing
        local_val = asset_root / "data" / "val2017"
        drive_zip = drive_assets / "data" / "val2017.zip"
        existing = len(list(local_val.glob("*.jpg"))) if local_val.is_dir() else 0
        if existing < 5000 and drive_zip.is_file():
            print(f"[remote] Hydrating val2017 from Drive archive -> {local_val} ...", flush=True)
            (asset_root / "data").mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(drive_zip, "r") as zf:
                zf.extractall(asset_root / "data")

asset_root.mkdir(parents=True, exist_ok=True)
os.environ["IMAGESEARCH_ASSET_ROOT"] = str(asset_root)
PYEOF
}

session_exists() {
  colab status -s "${SESSION_NAME}" >/dev/null 2>&1
}

cmd_start() {
  local gpu="T4"
  local high_mem="0"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpu) gpu="$2"; shift 2 ;;
      --cpu) gpu="none"; shift ;;
      --high-mem) high_mem="1"; shift ;;
      *) echo "Unknown option for start: $1" >&2; exit 2 ;;
    esac
  done

  if session_exists; then
    echo "[dev] Reusing active Colab session: ${SESSION_NAME}"
    colab status -s "${SESSION_NAME}"
  else
    echo "[dev] Provisioning Colab session: ${SESSION_NAME} (gpu=${gpu})"
    local args=(-s "${SESSION_NAME}")
    if [[ "${gpu}" != "none" ]]; then
      args+=(--gpu "${gpu}")
    fi
    if [[ "${high_mem}" == "1" ]]; then
      args+=(--high-mem)
    fi
    colab new "${args[@]}"
  fi

  # Print remote hardware & asset root info
  colab exec -s "${SESSION_NAME}" --timeout 60 --env "DEV_ASSET_ROOT_OVERRIDE=${ASSET_ROOT_OVERRIDE}" <<PYEOF
$(remote_asset_root_py)
import subprocess, sys
print(f"[remote] Python: {sys.version.split()[0]}")
print(f"[remote] IMAGESEARCH_ASSET_ROOT: {os.environ['IMAGESEARCH_ASSET_ROOT']}")
res = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
if res.returncode == 0 and res.stdout.strip():
    print(f"[remote] GPU: {res.stdout.strip()}")
else:
    print("[remote] GPU: none (CPU runtime)")
PYEOF
}

cmd_sync() {
  if ! session_exists; then
    echo "[dev] ERROR: Session '${SESSION_NAME}' is not running. Run './scripts/dev.sh start' first." >&2
    exit 1
  fi

  local tmp_tar
  tmp_tar="$(mktemp /tmp/cs419_src_XXXXXX)"
  trap 'rm -f "${tmp_tar:-}"' RETURN

  # Collect only source files (include uncommitted edits, exclude data/cache/git/secrets/weights)
  local include_paths=()
  for item in config.py requirements.txt README.md main.ipynb src tests scripts; do
    if [[ -e "${PROJECT_ROOT}/${item}" ]]; then
      include_paths+=("${item}")
    fi
  done

  if [[ ${#include_paths[@]} -eq 0 ]]; then
    echo "[dev] ERROR: No source files found to sync in ${PROJECT_ROOT}" >&2
    exit 1
  fi

  COPYFILE_DISABLE=1 tar \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='.pytest_cache' \
    --exclude='.DS_Store' \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='data' \
    --exclude='cache' \
    --exclude='*.zip' \
    --exclude='*.npy' \
    --exclude='*.index' \
    --exclude='*.pt' \
    --exclude='*.pth' \
    --exclude='*.safetensors' \
    --exclude='.env*' \
    --exclude='*credentials*.json' \
    --exclude='*secret*.json' \
    -czf "${tmp_tar}" \
    -C "${PROJECT_ROOT}" \
    "${include_paths[@]}"

  local archive_kb
  archive_kb="$(du -k "${tmp_tar}" | awk '{print $1}')"
  echo "[dev] Uploading source archive (${archive_kb} KB) to session '${SESSION_NAME}'..."
  colab upload -s "${SESSION_NAME}" "${tmp_tar}" "${REMOTE_ARCHIVE}"

  # Replace remote snapshot atomically so no stale files survive
  colab exec -s "${SESSION_NAME}" --timeout 60 <<PYEOF
import os, shutil, tarfile, tempfile

archive = "${REMOTE_ARCHIVE}"
target = "${REMOTE_SRC_DIR}"
staging = tempfile.mkdtemp(prefix="app_src_new_", dir="/content")
try:
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(staging, filter="data")
    if os.path.exists(target):
        shutil.rmtree(target)
    os.rename(staging, target)
    os.remove(archive)
    files = []
    for root, _, fnames in os.walk(target):
        for fn in fnames:
            files.append(os.path.relpath(os.path.join(root, fn), target))
    print(f"[remote] Synced fresh snapshot to {target} ({len(files)} files)")
except Exception:
    shutil.rmtree(staging, ignore_errors=True)
    raise
PYEOF
  sleep 1
}

cmd_setup() {
  local force="0"
  if [[ "${1:-}" == "--force" ]]; then
    force="1"
  fi
  cmd_sync
  echo "[dev] Checking / installing Python dependencies on '${SESSION_NAME}'..."
  colab exec -s "${SESSION_NAME}" --timeout 0 <<PYEOF
import hashlib, os, subprocess, sys

req_path = os.path.join("${REMOTE_SRC_DIR}", "requirements.txt")
hash_file = "${REMOTE_REQ_HASH_FILE}"
force = "${force}" == "1"

with open(req_path, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()

prev = open(hash_file).read().strip() if os.path.exists(hash_file) else ""
if not force and prev == digest:
    print(f"[remote] Dependencies up to date (sha256={digest[:12]}).")
else:
    print(f"[remote] Installing requirements.txt (sha256={digest[:12]})...", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", req_path]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    with open(hash_file, "w") as f:
        f.write(digest)
    print("[remote] Dependencies installed successfully.", flush=True)
PYEOF
}

cmd_test() {
  cmd_sync
  local args_json
  args_json="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
  echo "[dev] Running remote test suite on '${SESSION_NAME}'..."
  colab exec -s "${SESSION_NAME}" --timeout 0 \
    --env "DEV_ASSET_ROOT_OVERRIDE=${ASSET_ROOT_OVERRIDE}" \
    --env "DEV_EXTRA_ARGS_JSON=${args_json}" <<PYEOF
$(remote_asset_root_py)
import json, subprocess, sys

extra = json.loads(os.environ.get("DEV_EXTRA_ARGS_JSON", "[]"))
env = os.environ.copy()
env["PYTHONPATH"] = "${REMOTE_SRC_DIR}" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
cmd = [sys.executable, "-m", "pytest", "-v", *extra]
proc = subprocess.Popen(
    cmd,
    cwd="${REMOTE_SRC_DIR}",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for line in proc.stdout:
    print(line, end="", flush=True)
proc.wait()
sys.exit(proc.returncode)
PYEOF
}

cmd_encode() {
  cmd_sync
  local args_json
  args_json="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
  echo "[dev] Running gallery cache build on '${SESSION_NAME}'..."
  colab exec -s "${SESSION_NAME}" --timeout 0 \
    --env "DEV_ASSET_ROOT_OVERRIDE=${ASSET_ROOT_OVERRIDE}" \
    --env "DEV_EXTRA_ARGS_JSON=${args_json}" <<PYEOF
$(remote_asset_root_py)
import json, subprocess, sys

extra = json.loads(os.environ.get("DEV_EXTRA_ARGS_JSON", "[]"))
env = os.environ.copy()
env["PYTHONPATH"] = "${REMOTE_SRC_DIR}" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
cmd = [sys.executable, "-u", "-m", "src.build_cache", *extra]
proc = subprocess.Popen(
    cmd,
    cwd="${REMOTE_SRC_DIR}",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for line in proc.stdout:
    print(line, end="", flush=True)
proc.wait()
sys.exit(proc.returncode)
PYEOF
}

cmd_stop_app() {
  if ! session_exists; then
    echo "[dev] Session '${SESSION_NAME}' is not running."
    return 0
  fi
  colab exec -s "${SESSION_NAME}" --timeout 30 <<PYEOF
import os, signal, time

pid_file = "${REMOTE_APP_PID_FILE}"
if os.path.exists(pid_file):
    try:
        pid = int(open(pid_file).read().strip())
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            try:
                os.kill(pid, 0)
                time.sleep(0.2)
            except ProcessLookupError:
                break
        else:
            os.kill(pid, signal.SIGKILL)
        print(f"[remote] Stopped previous app process (pid={pid}).")
    except ProcessLookupError:
        print("[remote] Previous app process already exited.")
    except Exception as exc:
        print(f"[remote] Warning stopping pid: {exc}")
    finally:
        try:
            os.remove(pid_file)
        except FileNotFoundError:
            pass
else:
    print("[remote] No running app PID file found.")
PYEOF
}

cmd_launch() {
  if ! session_exists; then
    echo "[dev] ERROR: Session '${SESSION_NAME}' is not running. Run './scripts/dev.sh start' first." >&2
    exit 1
  fi

  local tmp_tar
  tmp_tar="$(mktemp /tmp/cs419_src_XXXXXX)"
  trap 'rm -f "${tmp_tar:-}"' RETURN

  local include_paths=()
  for item in config.py requirements.txt README.md main.ipynb src tests scripts; do
    if [[ -e "${PROJECT_ROOT}/${item}" ]]; then
      include_paths+=("${item}")
    fi
  done

  COPYFILE_DISABLE=1 tar \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' \
    --exclude='.pytest_cache' --exclude='.DS_Store' --exclude='.git' \
    --exclude='.venv' --exclude='data' --exclude='cache' --exclude='*.zip' \
    --exclude='*.npy' --exclude='*.index' --exclude='*.pt' --exclude='*.pth' \
    --exclude='*.safetensors' --exclude='.env*' --exclude='*credentials*.json' \
    --exclude='*secret*.json' \
    -czf "${tmp_tar}" -C "${PROJECT_ROOT}" "${include_paths[@]}"

  local archive_kb
  archive_kb="$(du -k "${tmp_tar}" | awk '{print $1}')"
  echo "[dev] Uploading source archive (${archive_kb} KB) & relaunching on '${SESSION_NAME}'..."
  colab upload -s "${SESSION_NAME}" "${tmp_tar}" "${REMOTE_ARCHIVE}"

  colab exec -s "${SESSION_NAME}" --timeout 180 --env "DEV_ASSET_ROOT_OVERRIDE=${ASSET_ROOT_OVERRIDE}" <<PYEOF
$(remote_asset_root_py)
import os, re, shutil, signal, subprocess, sys, tarfile, tempfile, time

archive = "${REMOTE_ARCHIVE}"
src_dir = "${REMOTE_SRC_DIR}"
run_dir = "/content/app_run"
log_path = "${REMOTE_APP_LOG_FILE}"
pid_path = "${REMOTE_APP_PID_FILE}"

# 1. Stop previous app process
if os.path.exists(pid_path):
    try:
        old_pid = int(open(pid_path).read().strip())
        os.kill(old_pid, signal.SIGTERM)
        for _ in range(20):
            try:
                os.kill(old_pid, 0)
                time.sleep(0.2)
            except ProcessLookupError:
                break
        else:
            os.kill(old_pid, signal.SIGKILL)
        print(f"[remote] Stopped previous app process (pid={old_pid}).", flush=True)
    except ProcessLookupError:
        pass
    finally:
        try:
            os.remove(pid_path)
        except FileNotFoundError:
            pass

# 2. Extract fresh source snapshot atomically into app_src and copy to app_run
staging = tempfile.mkdtemp(prefix="app_src_new_", dir="/content")
try:
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(staging, filter="data")
    if os.path.exists(src_dir):
        shutil.rmtree(src_dir)
    os.rename(staging, src_dir)
    os.remove(archive)
except Exception:
    shutil.rmtree(staging, ignore_errors=True)
    raise

if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
shutil.copytree(src_dir, run_dir)

# 3. Launch Gradio in a fresh background Python process
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = run_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

log_f = open(log_path, "w")
proc = subprocess.Popen(
    [sys.executable, "-u", "-m", "src.app", "--share"],
    cwd="/content",
    env=env,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
log_f.close()
with open(pid_path, "w") as pf:
    pf.write(str(proc.pid))

url_re = re.compile(r"https://[a-zA-Z0-9._-]+\.gradio\.live")
local_re = re.compile(r"http://(?:127\.0\.0\.1|0\.0\.0\.0|localhost):\d+")

public_url = None
deadline = time.time() + 120
while time.time() < deadline:
    time.sleep(1.0)
    text = open(log_path, errors="replace").read()
    m = url_re.search(text)
    if m:
        public_url = m.group(0)
        break
    if proc.poll() is not None:
        print("[remote] ERROR: App exited prematurely with code", proc.returncode, file=sys.stderr)
        print(text, file=sys.stderr)
        sys.exit(1)

text = open(log_path, errors="replace").read()
print(text)
if public_url:
    print(f"[remote] App running (pid={proc.pid}). Public URL: {public_url}")
else:
    m_loc = local_re.search(text)
    if m_loc:
        print(f"[remote] App running (pid={proc.pid}), local URL: {m_loc.group(0)} (public share URL not yet printed).")
    else:
        print("[remote] ERROR: Timed out waiting for Gradio URL.", file=sys.stderr)
        sys.exit(1)
PYEOF
}

cmd_logs() {
  colab exec -s "${SESSION_NAME}" --timeout 30 <<PYEOF
import os
p = "${REMOTE_APP_LOG_FILE}"
if os.path.exists(p):
    print(open(p, errors="replace").read()[-8000:])
else:
    print("[remote] No app log file yet.")
PYEOF
}

cmd_pull_cache() {
  if ! session_exists; then
    echo "[dev] ERROR: Session '${SESSION_NAME}' is not running." >&2
    exit 1
  fi
  mkdir -p "${PROJECT_ROOT}/cache"
  local remote_cache_dir
  remote_cache_dir="$(colab exec -s "${SESSION_NAME}" --timeout 30 --env "DEV_ASSET_ROOT_OVERRIDE=${ASSET_ROOT_OVERRIDE}" <<PYEOF
$(remote_asset_root_py)
print(os.path.join(os.environ["IMAGESEARCH_ASSET_ROOT"], "cache"))
PYEOF
)"
  remote_cache_dir="$(echo "${remote_cache_dir}" | tail -n 1 | tr -d '\r')"
  echo "[dev] Pulling validated cache from ${remote_cache_dir} -> ${PROJECT_ROOT}/cache"
  for fname in embeddings.npy gallery.index metadata.json manifest.json; do
    echo "[dev] Downloading ${fname}..."
    colab download -s "${SESSION_NAME}" "${remote_cache_dir}/${fname}" "${PROJECT_ROOT}/cache/${fname}"
  done
  echo "[dev] Cache downloaded successfully."
}

cmd_status() {
  colab sessions
  if session_exists; then
    colab status -s "${SESSION_NAME}"
  fi
}

cmd_stop_vm() {
  if session_exists; then
    cmd_stop_app || true
    colab stop -s "${SESSION_NAME}"
  else
    echo "[dev] Session '${SESSION_NAME}' is not active."
  fi
}

cmd_package() {
  python3 "${PROJECT_ROOT}/scripts/package.py" "$@"
}

usage() {
  cat <<EOF
Usage: ./scripts/dev.sh <command> [args...]

Commands:
  start [--gpu T4|L4|A100|none] [--high-mem]  Start or reuse named Colab session (${SESSION_NAME})
  sync                                        Upload fresh source-only snapshot to Colab
  setup [--force]                             Sync and install requirements.txt when changed
  test [pytest args...]                       Sync and run pytest remotely
  encode [build_cache args...]                Sync and build/validate gallery cache remotely
  launch                                      Sync, stop previous app, launch Gradio & print URL
  logs                                        Print remote Gradio app logs
  stop-app                                    Stop remote Gradio process (keeps VM running)
  pull-cache                                  Download validated cache/ files from Colab to local
  status                                      Show Colab session status
  stop-vm                                     Stop Colab VM session to save compute units
  package [-o FILE]                           Create clean submission ZIP

Environment variables:
  COLAB_SESSION     Session name (default: cs419-dev)
  COLAB_ASSET_ROOT  Override remote IMAGESEARCH_ASSET_ROOT
EOF
}

case "${1:-}" in
  start) shift; cmd_start "$@" ;;
  sync) shift; cmd_sync "$@" ;;
  setup) shift; cmd_setup "$@" ;;
  test) shift; cmd_test "$@" ;;
  encode) shift; cmd_encode "$@" ;;
  launch) shift; cmd_launch "$@" ;;
  logs) shift; cmd_logs "$@" ;;
  stop-app) shift; cmd_stop_app "$@" ;;
  pull-cache) shift; cmd_pull_cache "$@" ;;
  status) shift; cmd_status "$@" ;;
  stop-vm) shift; cmd_stop_vm "$@" ;;
  package) shift; cmd_package "$@" ;;
  -h|--help|"") usage ;;
  *) echo "Unknown command: $1" >&2; usage; exit 2 ;;
esac
