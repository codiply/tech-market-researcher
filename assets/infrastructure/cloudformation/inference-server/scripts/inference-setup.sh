#!/bin/bash
set -euo pipefail

# cloud-init runs this in a minimal environment where HOME is not
# set; default to root's home (the script runs as root).
export HOME="${HOME:-/root}"

# Template parameters, written by the user-data trampoline (see
# inference-server.yaml) before this script runs.
source /var/lib/inference-setup/params.env

# Every step is idempotent (cloud-init user-data runs once; if the
# fallback reboot below ever fires, the same script must be safe to
# re-run and pick up where it left off).
# High-level progress log: one timestamped line per key event, written
# as we go so this single file shows exactly where setup is (first line
# = start, last line = the terminal event). It is appended, never truncated, so a
# reboot re-run keeps the original start timestamp and the first/last
# timestamps still bracket the total wall-clock time.
LOG_FILE=/var/log/inference-setup.log
log() {
local ts
ts="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
echo "$ts [inference-setup] $*" | tee -a "$LOG_FILE"
}
log "Setup started"
log "Shutdown behavior: ${SHUTDOWN_BEHAVIOR}"

# 0. Dashboard: a tiny, dependency-free HTTP server on port 8888
# with two pages: /dashboard (main page: one-line server status from
# the setup log, live CPU/memory/load/GPU stats and sparkline history)
# and /logs (tabbed, self-refreshing logs); the root URL redirects to
# /dashboard. Installed first so the page is live as soon as Tailscale
# login gives the instance its tailnet name. Enabled (not just started)
# so it survives reboots. The logs contain only setup/infrastructure
# output; the dashboard shows the GPU once the NVIDIA driver is
# installed (it displays a notice until then).
# The server module is shipped separately (scripts/inference-dashboard.py,
# decompressed by the user-data trampoline next to this script); copy it
# into place.
DASHBOARD_SRC="$(dirname "$0")/inference-dashboard.py"
cp "$DASHBOARD_SRC" /usr/local/bin/inference-dashboard.py
chmod +x /usr/local/bin/inference-dashboard.py
cat > /etc/systemd/system/inference-dashboard.service <<'EOF'
[Unit]
Description=Serve inference dashboard (logs and metrics) over HTTP
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /usr/local/bin/inference-dashboard.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable inference-dashboard.service
systemctl start inference-dashboard.service
log "Dashboard running on port 8888 (http://${TS_HOSTNAME}.<tailnet>.ts.net:8888)"

# 1. Tailscale
log "Installing Tailscale"
curl -fsSL https://tailscale.com/install.sh | sh

# Authenticate with the auth key from Parameter Store (SecureString),
# fetched with the AWS CLI (not installed on the AMI by default).
# The key is only ever held in a shell variable: it is never echoed
# or logged (cloud-init only records this script's stdout/stderr),
# and is cleared from the shell's memory as soon as login finishes.
log "Installing AWS CLI (to read the Tailscale auth key from Parameter Store)"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y unzip
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
unzip -q /tmp/awscliv2.zip -d /tmp
/tmp/aws/install --update
rm -rf /tmp/aws /tmp/awscliv2.zip
TS_AUTH_KEY="$(aws ssm get-parameter --name "${TS_AUTH_KEY_PARAM}" --with-decryption --query 'Parameter.Value' --output text)"
if [ -z "$TS_AUTH_KEY" ] || [ "$TS_AUTH_KEY" = "None" ]; then
log "ERROR: could not read Tailscale auth key from Parameter Store (${TS_AUTH_KEY_PARAM}); aborting"
exit 1
fi
tailscale login --advertise-tags=tag:${TS_TAG} --hostname="${TS_HOSTNAME}" --operator=ubuntu --auth-key="$TS_AUTH_KEY"
unset TS_AUTH_KEY
log "Tailscale authenticated"
# 2. NVIDIA driver (meta-package: kernel module + firmware + utils)
# plus nvtop for live GPU monitoring.
log "Installing NVIDIA driver"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-driver-580-server nvtop
# On the very first boot the box has no NVIDIA driver yet, so udev
# auto-loads nouveau, which claims the GPU. The blacklist the driver
# package installs only takes effect from the *next* boot, so unload
# nouveau here (a headless box has no open references); if it is in
# use, the reboot fallback below recovers, because the blacklist then
# applies and nouveau does not re-claim the GPU.
if lsmod | grep -q '^nouveau'; then
modprobe -r nouveau || true
fi
# DKMS builds the kernel module for the *running* kernel and runs
# depmod, so the module can normally be loaded immediately with
# modprobe.
modprobe nvidia nvidia_uvm nvidia-modeset || true
# Check that the driver actually owns a GPU, not merely that the module
# is loaded: the module can load with zero devices (e.g. if another
# driver still claims the GPU) and still pass a bare lsmod check, which
# would let a broken box continue into the vLLM install and fail there.
if ! nvidia-smi -L >/dev/null 2>&1; then
log "NVIDIA driver has no GPU (module not bound); rebooting"
# cloud-init runs user-data only once, so a reboot would leave the
# remaining steps unrun. Install a oneshot service that re-runs
# this same script after the reboot; a successful run removes it.
cat > /etc/systemd/system/inference-setup.service <<'EOF'
[Unit]
Description=Re-run inference server setup after reboot
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
# The re-run can block for many minutes (it re-runs the whole script,
# including the slow vLLM install). Disable the oneshot start timeout
# so systemd does not SIGTERM the script part-way through; the script
# self-terminates on its own. Use infinity, not 0, to reliably disable.
TimeoutStartSec=infinity
ExecStart=/bin/bash /var/lib/cloud/instance/scripts/part-001
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable inference-setup.service
log "REBOOT: restarting now to load the NVIDIA kernel module; setup resumes via the inference-setup service after reboot"
reboot
# reboot is asynchronous and does not stop this script; stop here so
# we do not keep installing into a box that is shutting down.
exit 0
fi

log "NVIDIA driver ready"

# 3. uv (installer places it in $HOME/.local/bin)
log "Installing uv"
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

# 4. vLLM in an isolated Python 3.12 env at /opt/vllm
log "Setting up vLLM environment"
mkdir -p /opt/vllm
cd /opt/vllm
# Shared, world-readable HF cache so models downloaded as root are
# visible to the ubuntu user and reused across launches. Owned by
# ubuntu so it can also download models (root bypasses perms).
export HF_HOME=/opt/vllm/hf-cache
mkdir -p "$HF_HOME"
chown ubuntu:ubuntu "$HF_HOME"
# Install uv's managed Python under /opt/vllm instead of /root:
# /root is mode 700, so the ubuntu user cannot execute the venv's
# python (a symlink into /root) and every vllm launch fails with
# "bad interpreter: Permission denied".
export UV_PYTHON_INSTALL_DIR=/opt/vllm/uv-python
# Only create the venv if it does not exist: on a re-run (e.g. the
# reboot fallback) the venv is already there and uv venv refuses to
# overwrite it, which would abort the script before the vllm install.
if [ ! -f /opt/vllm/.venv/pyvenv.cfg ]; then
uv venv --python 3.12 --seed --managed-python
fi
source .venv/bin/activate
if [ "${MODEL}" = "Qwen4-35B-A3B-NVFP4" ]; then
    # Qwen4 needs an unreleased vLLM nightly (build vllm/vllm-openai:qwen4;
    # move to a release once one ships). Its sampling kernels are FlashInfer
    # JIT-compiled at startup, so nvcc must be installed.
    log "Installing CUDA toolkit (nvcc for FlashInfer JIT compilation)"
    DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-13-1
    uv pip install "https://wheels.vllm.ai/45efe472b59f4a474c84309c32c5d33ed7db78d4/vllm-0.35.0rc1.dev425%2Bg45efe472b-cp38-abi3-manylinux_2_28_x86_64.whl" --torch-backend=auto
else
uv pip install "vllm~=0.34.0" --torch-backend=auto
fi
vllm download-kernels
log "vLLM installed (venv + kernels)"

# The venv and HF cache are created by root; make them readable so
# the ubuntu user can activate vllm and access the models.
chmod -R a+rX /opt/vllm

# 5. Serve shortcuts for the login user (ubuntu).
USER_HOME="/home/ubuntu"
mkdir -p "$USER_HOME"
# Shared prologue for all serve scripts: venv, shared HF cache, and the
# serving port (defined once here, used by every serve script). The
# vllm-serve unit points at these exact filenames (serve-${MODEL}.sh,
# which in turn sources serve.env) — renaming or moving them breaks the
# systemd service and manual serving.
cat > "$USER_HOME/serve.env" <<'EOF'
export HF_HOME=/opt/vllm/hf-cache
export SERVING_PORT=8000
source /opt/vllm/.venv/bin/activate
EOF
log "Writing $USER_HOME/serve-Qwen3.8-27B-FP8.sh"
cat > "$USER_HOME/serve-Qwen3.8-27B-FP8.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

source /home/ubuntu/serve.env

# On the L40S (48 GB) the FP8 weights plus CUDA graphs and MTP leave only
# ~7 GiB for the fp8 KV cache, so the model's full 262144 context does not
# fit; 195200 is the largest length vLLM's KV planner will start with.
exec vllm serve Qwen/Qwen3.8-27B-FP8 \
--port "$SERVING_PORT" \
--max-model-len 195200 \
--max-num-seqs 128 \
--gpu-memory-utilization 0.95 \
--kv-cache-dtype fp8 \
--reasoning-parser qwen3 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
EOF

log "Writing $USER_HOME/serve-Qwen3.8-27B-NVFP4.sh"
cat > "$USER_HOME/serve-Qwen3.8-27B-NVFP4.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

source /home/ubuntu/serve.env

# NVFP4 QAD checkpoint from Model Optimizer; requires --quantization modelopt.
exec vllm serve nvidia/Qwen3.8-27B-NVFP4-QAD \
--port "$SERVING_PORT" \
--quantization modelopt \
--max-model-len 262144 \
--max-num-seqs 128 \
--gpu-memory-utilization 0.92 \
--kv-cache-dtype fp8 \
--reasoning-parser qwen3 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder
EOF

# Second script: small model for g4dn/T4 testing. The T4 has
# compute capability 7.5, so FlashAttention2 is unavailable
# (use the Triton backend) and the max context must fit the 16 GB
# VRAM left after the weights.
log "Writing $USER_HOME/serve-Qwen3-4B.sh"
cat > "$USER_HOME/serve-Qwen3-4B.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

source /home/ubuntu/serve.env

exec vllm serve Qwen/Qwen3-4B \
--port "$SERVING_PORT" \
--attention-backend TRITON_ATTN \
--max-model-len 24576 \
--gpu-memory-utilization 0.90 \
--enable-prefix-caching \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser qwen3
EOF

# Qwen4 multimodal MoE (35B total, 3B active, 2B MTP, 1M-token window).
# vLLM keeps the 20B N-gram table in pinned host RAM, so the instance
# needs >= 32 GB RAM (g6e.2xlarge or larger). Weights run in the NVFP4
# checkpoint (modelopt quantization): the official FP8 checkpoint leaves
# the L40S no room for the KV cache. Qwen4 is a hybrid Mamba model, so
# every decode sequence holds one Mamba cache block and the count the KV
# planner allocates caps concurrency; --max-num-seqs must stay at or
# below the blocks available (vLLM logs the count at startup; raise the
# cap if the plan changes).
log "Writing $USER_HOME/serve-Qwen4-35B-A3B-NVFP4.sh"
cat > "$USER_HOME/serve-Qwen4-35B-A3B-NVFP4.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

source /home/ubuntu/serve.env

export VLLM_USE_RUST_FRONTEND=1
exec vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 \
--port "$SERVING_PORT" \
--trust-remote-code \
--quantization modelopt \
--max-model-len auto \
--max-num-seqs 128 \
--gpu-memory-utilization 0.95 \
--kv-cache-dtype nvfp4 \
--attention-config.indexer_kv_dtype fp8 \
--enable-prefix-caching \
--disable-flashinfer-autotune \
--enable-auto-tool-choice \
--tool-call-parser qwen4 \
--reasoning-parser qwen4 \
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
EOF
for f in serve.env serve-Qwen3.8-27B-FP8.sh serve-Qwen3.8-27B-NVFP4.sh serve-Qwen4-35B-A3B-NVFP4.sh serve-Qwen3-4B.sh; do
chmod +x "$USER_HOME/$f"
chown ubuntu:ubuntu "$USER_HOME/$f"
done

# Setup succeeded. Disable the reboot-continuation service so it does
# not start again on a future boot. Do NOT rm the unit file or
# daemon-reload here: this script is itself running under that service,
# and re-reading a now-missing unit mid-start makes systemd reset the
# running job to a default-timeout synthetic unit and kill it. Leaving
# the (now-disabled) file in place keeps the running job's definition
# intact; it will not start again because the enable symlink is gone.
if [ -f /etc/systemd/system/inference-setup.service ]; then
systemctl disable inference-setup.service || true
fi
log "Setup complete"
# 6. Optionally start serving the selected model now that setup is
# complete. $MODEL selects one of the serve scripts written above;
# "None" skips the launch.
if [ "${MODEL}" != "None" ]; then
# Run vLLM as its own supervised systemd service (not a nohup child):
# restarted on crash, logged to the journal, outlives this script.
log "Configuring vllm-serve.service for ${MODEL} (serve-${MODEL}.sh)"
# Unquoted heredoc on purpose: ${MODEL} is expanded by the shell at
# setup time (from params.env) and baked into the unit; the unit itself
# has no Environment= line, so leaving it quoted would make systemd
# resolve an empty variable at parse time (serve-.sh, exit 127).
cat > /etc/systemd/system/vllm-serve.service <<EOF
[Unit]
Description=vLLM inference server
After=network-online.target

[Service]
Type=simple
ExecStart=/bin/bash /home/ubuntu/serve-${MODEL}.sh
# Supervised across reboots and instance stop/start: systemd restarts this
# unit at every boot. TimeoutStartSec=infinity because loading the model
# into the GPU takes several minutes; Restart=on-failure + RestartSec=30
# retries early failures (e.g. GPU not ready right after boot).
Restart=on-failure
RestartSec=30
TimeoutStartSec=infinity

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable vllm-serve.service
systemctl start vllm-serve.service
log "Started vllm-serve.service"
# Poll /health until the model is downloaded and loaded (can take many
# minutes on a first run); log progress every ~2.5 min so the wait is
# not mistaken for a hang. --max-time bounds each probe; curl -fs is
# non-zero while the server is down (set -e does not fire in the
# if-condition). SECONDS counts only this wait.
log "Waiting for vLLM to be ready (downloading model + loading into GPU); this can take many minutes"
VLLM_READY=0
VLLM_FAILED=0
SECONDS=0
for i in $(seq 1 240); do
if curl -fs --max-time 5 http://localhost:8000/health >/dev/null 2>&1; then
VLLM_READY=1
break
fi
if [ "$(systemctl show -p ActiveState --value vllm-serve.service 2>/dev/null)" = "failed" ]; then
VLLM_FAILED=1
log "ERROR: vllm-serve.service failed to start; see journalctl -u vllm-serve"
break
fi
if [ $((i % 15)) -eq 0 ]; then
log "vLLM not ready yet ($SECONDS s elapsed); still downloading/loading - see journalctl -u vllm-serve"
fi
sleep 10
done
if [ "$VLLM_READY" = "1" ]; then
log "vLLM ready to serve at http://localhost:8000 (took $SECONDS s)"
else
if [ "$VLLM_FAILED" = "0" ]; then
log "ERROR: vLLM did not become ready within timeout; see journalctl -u vllm-serve"
fi
fi
else
log "No model selected; vLLM installed but not started"
fi
