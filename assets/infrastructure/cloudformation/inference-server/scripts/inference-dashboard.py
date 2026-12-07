#!/usr/bin/env python3
"""Serve the inference server dashboard: a logs page and a live metrics page."""

# pylint: disable=invalid-name  # module filename and BaseHTTPRequestHandler method names are fixed externally

import html
import http.server
import json
import shutil
import subprocess
from urllib.parse import parse_qs, urlparse

PORT = 8888
DEFAULT_LINES = 500

# (tab key, tab label, file path or None, journal unit or None)
SOURCES = [
    ("setup", "Setup", "/var/log/inference-setup.log", None),
    ("cloud-init-output", "Cloud-init output", "/var/log/cloud-init-output.log", None),
    ("cloud-init", "Cloud-init", "/var/log/cloud-init.log", None),
    ("setup-reboot", "Setup re-run (journal)", None, "inference-setup"),
    ("vllm", "vLLM server (journal)", None, "vllm-serve"),
    ("boot-script", "Boot script", "/var/lib/cloud/instance/scripts/part-001", None),
]


def fetch(key, lines=DEFAULT_LINES):
    """Return the last `lines` lines of the source (or all if None), or None if unknown."""
    path = next((s[2] for s in SOURCES if s[0] == key), None)
    unit = next((s[3] for s in SOURCES if s[0] == key), None)
    if unit is not None:
        cmd = ["journalctl", "-u", unit, "--no-pager"]
        if lines is not None:
            cmd += ["-n", str(lines)]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
        except FileNotFoundError:
            return "(journalctl not found)"
        return out or "(no entries yet)"
    if path is not None:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                content = f.read().splitlines()
        except FileNotFoundError:
            return f"(file not found: {path})"
        return "\n".join(content[-lines:] if lines is not None else content) or "(empty)"
    return None


def shell():
    """The /logs page: one tab per log source, auto-refreshing via /log/ requests."""
    buttons = "".join(f'<button data-tab="{k}">{html.escape(n)}</button>' for k, n, _, _ in SOURCES)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>inference server logs</title>
<style>
body{{background:#111;color:#ddd;font-family:monospace;margin:0;
height:100vh;display:flex;flex-direction:column;overflow:hidden}}
h2{{padding:.5em 1em;margin:0}}
nav{{padding:.5em 1em;background:#181818;border-bottom:1px solid #333}}
nav button[data-tab]{{background:#222;color:#ddd;border:1px solid #444;border-radius:4px;
margin-right:.5em;padding:.4em .8em;cursor:pointer;font-family:inherit}}
nav button[data-tab].active{{background:#2d6cdf;border-color:#2d6cdf;color:#fff}}
#follow{{display:none;margin-left:auto;background:#2d6cdf;color:#fff;
border:1px solid #2d6cdf;border-radius:4px;padding:.4em .8em;
cursor:pointer;font-family:inherit}}
select{{background:#222;color:#ddd;border:1px solid #444;border-radius:4px;
padding:.4em;font-family:inherit}}
pre{{flex:1;overflow-y:auto;padding:1em;white-space:pre-wrap}}
a.metlink{{background:#222;color:#9ecbff;border:1px solid #444;border-radius:4px;
padding:.4em .8em;margin-right:.5em;text-decoration:none;font-family:inherit}}
</style></head>
<body>
<h2>inference server logs (auto-refreshes every 5 s, <span id="status"></span>)</h2>
<nav><a class="metlink" href="/dashboard">Dashboard</a>{buttons}
<label>Lines: <select id="lines">
<option value="500">500</option>
<option value="all">All</option>
</select></label>
<button id="follow">&#9660; Follow latest</button>
</nav>
<pre id="content">&nbsp;</pre>
<script>
var tab = null;
var content = document.getElementById('content');
var linesSel = document.getElementById('lines');
var followBtn = document.getElementById('follow');
var following = true;
function atBottom() {{
  return content.scrollHeight - content.scrollTop - content.clientHeight < 40;
}}
function setFollowUI() {{
  followBtn.style.display = following ? 'none' : 'inline-block';
}}
function jumpToBottom() {{
  following = true;
  content.scrollTop = content.scrollHeight;
  setFollowUI();
}}
function show(name) {{
  tab = name;
  document.querySelectorAll('nav button[data-tab]').forEach(function(b) {{
    b.classList.toggle('active', b.dataset.tab === name);
  }});
  following = true;
  setFollowUI();
  refresh();
}}
function refresh() {{
  var label = linesSel.value === 'all' ? 'all lines' : linesSel.value + ' lines';
  document.getElementById('status').textContent = label;
  fetch('/log/' + tab + '?lines=' + encodeURIComponent(linesSel.value))
    .then(function(r) {{ return r.text(); }}).then(function(t) {{
      content.textContent = t;
      if (following) {{
        content.scrollTop = content.scrollHeight;
      }}
    }});
}}
content.addEventListener('scroll', function() {{
  // Pause auto-follow when the user scrolls up; resume when they
  // scroll back near the bottom (or hit the follow button).
  following = atBottom();
  setFollowUI();
}});
followBtn.onclick = jumpToBottom;
document.querySelectorAll('nav button[data-tab]').forEach(function(b) {{
  b.onclick = function() {{ show(b.dataset.tab); }};
}});
linesSel.onchange = function() {{
  localStorage.setItem('lines', linesSel.value);
  refresh();
}};
var saved = localStorage.getItem('lines');
if (saved && [...linesSel.options].some(function(o) {{ return o.value === saved; }})) {{
  linesSel.value = saved;
}}
setInterval(function() {{ if (tab) refresh(); }}, 5000);
show('setup');
</script>
</body></html>
"""


# --- Metrics --------------------------------------------------------

_last_cpu = None


def cpu_util_pct():
    """CPU utilization % since the previous call (None on the first call)."""
    global _last_cpu  # pylint: disable=global-statement
    with open("/proc/stat", encoding="utf-8") as f:
        cur = list(map(int, f.readline().split()[1:]))
    total, idle = sum(cur), cur[3] + (cur[4] if len(cur) > 4 else 0)
    util = None
    if _last_cpu is not None and total > _last_cpu[0]:
        dt, di = total - _last_cpu[0], idle - _last_cpu[1]
        util = round(100.0 * (dt - di) / dt, 1)
    _last_cpu = (total, idle)
    return util


def mem_gb():
    """(used, total) RAM in GB from /proc/meminfo."""
    info = {}
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0])  # kB
    total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
    return (total - avail) / 1048576.0, total / 1048576.0


def disk_gb():
    """(used, total) of the root filesystem in GB."""
    u = shutil.disk_usage("/")
    return u.used / 2**30, u.total / 2**30


def load_avg():
    """The 1/5/15-minute load averages from /proc/loadavg."""
    with open("/proc/loadavg", encoding="utf-8") as f:
        return f.read().split()[:3]


def gpu_stats():
    """Per-GPU stats from nvidia-smi, or None until the driver is installed."""
    fields = ",".join(
        ("name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw", "clocks.sm")
    )
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode != 0:
            return None
    except FileNotFoundError, subprocess.TimeoutExpired:
        return None
    gpus = []
    for row in (r.strip() for r in out.stdout.strip().splitlines()):
        c = row.split(",")
        gpus.append(
            {
                "name": c[0],
                "util": float(c[1]),
                "mem_used": int(c[2]),
                "mem_total": int(c[3]),
                "temp": float(c[4]),
                "power": float(c[5]),
                "clock": float(c[6]),
            }
        )
    return gpus


def setup_status():
    """Last non-empty line of the high-level setup log (one-line server status)."""
    try:
        with open("/var/log/inference-setup.log", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        return lines[-1] if lines else ""
    except FileNotFoundError:
        return ""


def shutdown_behavior():
    """Instance-initiated shutdown behavior ('stop'/'terminate') from params.env, or None."""
    try:
        with open("/var/lib/inference-setup/params.env", encoding="utf-8") as f:
            for line in f:
                if line.startswith('SHUTDOWN_BEHAVIOR="'):
                    return line.split('"')[1]
    except FileNotFoundError:
        pass
    return None


def dashboard_data():
    """The /dashboard/data payload: status line plus CPU, GPU, RAM, disk and load stats."""
    mem_used, mem_total = mem_gb()
    disk_used, disk_total = disk_gb()
    return {
        "status": setup_status(),
        "cpu_pct": cpu_util_pct(),
        "gpus": gpu_stats(),
        "mem": {"used": round(mem_used, 1), "total": round(mem_total, 1)},
        "disk": {"used": round(disk_used, 1), "total": round(disk_total, 1)},
        "load": load_avg(),
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>inference server dashboard</title>
<style>
body{background:#111;color:#ddd;font-family:monospace;margin:0}
h2{padding:.5em 1em;margin:0}
nav{padding:.5em 1em;background:#181818;border-bottom:1px solid #333}
a{background:#222;color:#9ecbff;border:1px solid #444;border-radius:4px;
padding:.4em .8em;text-decoration:none;font-family:inherit}
button{background:#5a2323;color:#ffd7d7;border:1px solid #8b3a3a;border-radius:4px;
padding:.4em .8em;cursor:pointer;font-family:inherit;margin-left:.5em}
section{padding:1em}
h3{margin:0 0 .5em;color:#9ecbff}
.row{display:flex;align-items:center;gap:1em;margin:.4em 0}
.bar{width:300px;height:14px;background:#222;border-radius:3px}
.bar div{height:100%;background:#2d6cdf;border-radius:3px}
.warn{color:#e0a35a}
.chrow{display:flex;align-items:center;gap:1em;margin:.3em 0}
.chrow .cl{width:240px}
.chrow svg{background:#181818;border-radius:3px}
.chrow .cv{width:100px;text-align:right;color:#9ecbff}
</style></head>
<body>
<h2>inference server dashboard (auto-refreshes every 2 s)</h2>
<nav><a href="/logs">Logs</a><button id="shutdown">Shutdown</button></nav>
<section><h3>Status</h3><div id="status">&hellip;</div></section>
<section id="gpu"><h3>GPU</h3><div class="warn">loading&hellip;</div></section>
<section id="sys"><h3>CPU / Memory / Disk</h3></section>
<section><h3>History (up to 15 minutes)</h3><div id="charts"></div></section>
<script>
// History is in memory only: each page load starts from an empty
// window (sample shape {t, c: cpu_pct, m: ram GB, k: disk GB, g: gpus}, max 15 min at 2 s).
var M = 450, H = [];
function push(d) {
  H.push({t: Date.now(), c: d.cpu_pct, m: d.mem.used, k: d.disk.used, g: d.gpus});
  if (H.length > M) H = H.slice(H.length - M);
}
function series(get) { return H.map(get); }
function chart(label, values, unit, color, maxv) {
  var w = 560, h = 72;
  color = color || '#5b9bd5';
  var v = values.filter(function(x) { return x !== null; });
  if (!v.length || values.length < 2) return '';
  var min = 0, max = Math.max(maxv !== undefined ? maxv : -1, Math.max.apply(null, v));
  if (max - min < 1e-6) max = min + 1;
  var pts = [];
  values.forEach(function(x, i) {
    if (x !== null) pts.push([i / (values.length - 1) * w, h - (x - min) / (max - min) * h]);
  });
  var line = pts.map(function(p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' ');
  var area = '0,' + h + ' ' + line + ' ' + pts[pts.length - 1][0].toFixed(1) + ',' + h;
  return '<div class="chrow"><span class="cl">' + label + '</span>' +
    '<svg width="' + w + '" height="' + h + '">' +
    '<polygon points="' + area + '" fill="' + color + '33"/>' +
    '<polyline points="' + line + '" fill="none" stroke="' + color + '" stroke-width="1.5"/></svg>' +
    '<span class="cv">' + v[v.length - 1] + unit + '</span></div>';
}
function bar(p) { return '<div class="bar"><div style="width:' + p + '%"></div></div>' + p + '%'; }
function render(d) {
  document.getElementById('status').textContent = d.status || '(no status yet)';
  var g = document.getElementById('gpu');
  if (!d.gpus) {
    g.innerHTML = '<div class="warn">NVIDIA driver not available (yet) &mdash; setup may still be installing it</div>';
  } else {
    g.innerHTML = d.gpus.map(function(x, i) {
      return '<div class="row">GPU ' + i + ' (' + x.name + ') ' + bar(x.util) +
        ' &nbsp; VRAM ' + x.mem_used + '/' + x.mem_total + ' MiB &nbsp; '
        + x.temp + '&deg;C &nbsp; ' + x.power + ' W &nbsp; ' + x.clock + ' MHz</div>';
    }).join('');
  }
  var c = document.getElementById('sys');
  c.innerHTML = '<h3>CPU / Memory / Disk</h3>' +
    '<div class="row">CPU ' + bar(d.cpu_pct === null ? 0 : d.cpu_pct) + (d.cpu_pct === null ? ' (waiting for first sample)' : '') + '</div>' +
    '<div class="row">RAM ' + d.mem.used + ' / ' + d.mem.total + ' GB</div>' +
    '<div class="row">Disk ' + d.disk.used + ' / ' + d.disk.total + ' GB ' + bar(Math.round(d.disk.used / d.disk.total * 100)) + '</div>' +
    '<div class="row">Load (1/5/15 min) ' + d.load.join(' ') + '</div>';
  var charts = '';
  charts += chart('CPU', series(function(s) { return s.c; }), '%', '#5b9bd5', 100);
  charts += chart('RAM', series(function(s) { return s.m; }), ' GB', '#6bcb77', d.mem.total);
  charts += chart('Disk', series(function(s) { return s.k; }), ' GB', '#e0e0e0', d.disk.total);
  if (d.gpus) d.gpus.forEach(function(g, i) {
    charts += chart('GPU ' + i + ' utilization', series(function(s) { return s.g ? s.g[i].util : null; }), '%', '#e05b5b', 100);
    charts += chart('GPU ' + i + ' VRAM', series(function(s) { return s.g ? s.g[i].mem_used : null; }), ' MiB', '#c77dff', g.mem_total);
    charts += chart('GPU ' + i + ' temperature', series(function(s) { return s.g ? s.g[i].temp : null; }), ' °C', '#e0a35a');
    charts += chart('GPU ' + i + ' power', series(function(s) { return s.g ? s.g[i].power : null; }), ' W', '#ff8c00');
  });
  document.getElementById('charts').innerHTML = charts || '<div class="warn">collecting samples&hellip;</div>';
}
function tick() { fetch('/dashboard/data').then(function(r) { return r.json(); }).then(function(d) { push(d); render(d); }); }
tick();
setInterval(tick, 2000);
var SHUTDOWN_BEHAVIOR = "__SHUTDOWN_BEHAVIOR__";
document.getElementById('shutdown').onclick = function() {
  var msg;
  if (SHUTDOWN_BEHAVIOR === 'terminate') {
    msg = 'Shut down this instance now? Its shutdown behavior is set to terminate, '
      + 'so the instance and its root volume will be PERMANENTLY DELETED.';
  } else if (SHUTDOWN_BEHAVIOR === 'stop') {
    msg = 'Shut down this instance now? Its shutdown behavior is set to stop, so the '
      + 'instance will only be stopped; start it again from the EC2 console afterwards.';
  } else {
    msg = "Shut down this instance now? Depending on the stack's ShutdownBehavior, "
      + "it will be permanently terminated or only stopped.";
  }
  if (confirm(msg)) {
    fetch('/shutdown', {method: 'POST'}).then(function(r) {
      if (r.ok) document.body.innerHTML = '<h2>Shutting down&hellip;</h2>';
    });
  }
};
</script>
</body></html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    """Routes the dashboard, logs and metrics endpoints over HTTP."""

    def do_GET(self):
        """Serves the redirect, the logs page, the dashboard page and the log/metrics endpoints."""
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_response(302)
            self.send_header("Location", "/dashboard")
            self.end_headers()
            return
        if parsed.path == "/logs":
            body, ctype = shell().encode(), "text/html; charset=utf-8"
        elif parsed.path == "/dashboard":
            # Inject the configured shutdown behavior so the button's
            # confirmation dialog can state its actual consequence.
            body = DASHBOARD_HTML.replace("__SHUTDOWN_BEHAVIOR__", shutdown_behavior() or "")
            body, ctype = body.encode(), "text/html; charset=utf-8"
        elif parsed.path == "/dashboard/data":
            body, ctype = json.dumps(dashboard_data()).encode(), "application/json"
        elif parsed.path.startswith("/log/"):
            lines = DEFAULT_LINES
            for v in parse_qs(parsed.query).get("lines", []):
                if v == "all":
                    lines = None
                elif v.isdigit():
                    lines = int(v)
            content = fetch(parsed.path[len("/log/") :], lines)
            if content is None:
                self.send_response(404)
                self.end_headers()
                return
            body, ctype = content.encode(), "text/plain; charset=utf-8"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        """Only /shutdown is accepted; everything else is a 404."""
        if urlparse(self.path).path == "/shutdown":
            # Fire-and-forget child: the OS is about to go down, so answer
            # before waiting on it.
            subprocess.Popen(  # pylint: disable=consider-using-with
                ["shutdown", "-h", "now"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            body = b"shutdown initiated"
            self.send_response(202)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):  # keep requests out of the journal  # pylint: disable=arguments-differ
        pass


http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
