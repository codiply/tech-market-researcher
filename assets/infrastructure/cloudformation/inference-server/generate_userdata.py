#!/usr/bin/env python3
"""Regenerate the compressed script blobs in inference-server.yaml.

EC2 limits user-data to 16 KiB of base64, which the setup script plus the
dashboard module exceed when inlined as one blob. The sources of truth are
scripts/inference-setup.sh and scripts/inference-dashboard.py; this tool
strips the comment lines from both (bash comments in the setup script,
heredoc contents kept; whole-line Python comments in the dashboard,
detected with the tokenizer so '#' lines inside the dashboard's HTML
strings are kept), xz-compresses each file (xz beats gzip on this
content; the xz binary is preinstalled on the AMI) and base64-encodes
them, and rewrites the two blob lines in the template's user-data
trampoline. Run it after editing either script, before deploying the
stack:

    python3 generate_userdata.py
"""

import base64
import io
import lzma
import re
import sys
import tokenize
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "inference-server.yaml"
SCRIPT = HERE / "scripts" / "inference-setup.sh"
DASHBOARD = HERE / "scripts" / "inference-dashboard.py"
BLOB_RE = re.compile(
    r'echo "[^"]*" \| base64 -d \| xz -d -c > /var/lib/inference-setup/(setup\.sh|inference-dashboard\.py)'
)
USERDATA_LIMIT_B64 = 16384


def strip_comments(text: str) -> str:
    """Drop bash comment lines so the compressed blobs fit the user-data limit.

    Comments are stripped everywhere, including inside the shell heredocs
    (systemd units and serve scripts carry only documentation the blob
    does not need); the repo keeps the full commented script as the source
    of truth. Shebang lines are kept.
    """
    out, in_heredoc, delim = [], False, None
    for line in text.splitlines(keepends=True):
        if in_heredoc:
            if line.strip() == delim:
                out.append(line)
                in_heredoc = False
            elif not (line.lstrip().startswith("#") and not line.lstrip().startswith("#!")):
                out.append(line)
            continue
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_]+)['\"]?\s*$", line)
        if m:
            delim = m.group(1)
            in_heredoc = True
        if line.lstrip().startswith("#") and not line.lstrip().startswith("#!"):
            continue
        out.append(line)
    return "".join(out)


def strip_py_comments(text: str) -> str:
    """Drop whole-line Python comments, keeping the shebang.

    Lines are found via the tokenizer, so '#'-starting lines inside
    multi-line strings (the dashboard HTML carries CSS) are untouched.
    """
    comment_lines, prev_line = set(), 0
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT and tok.start[0] != prev_line:
            comment_lines.add(tok.start[0])
        prev_line = tok.start[0]
    out = []
    for lineno, line in enumerate(text.splitlines(keepends=True), 1):
        if lineno not in comment_lines or line.lstrip().startswith("#!"):
            out.append(line)
    return "".join(out)


def _child(node: yaml.Node, key: str) -> yaml.Node:
    """Return the child node of a mapping node with the given key."""
    for k, v in node.value:
        if k.value == key:
            return v
    raise KeyError(key)


def _longest_vllm_version(node: yaml.Node) -> str:
    """Return the longest per-model VllmVersion default in ModelDefaults."""
    defaults = _child(_child(node, "Mappings"), "ModelDefaults")
    versions = [v.value for _model, entry in defaults.value for k, v in entry.value if k.value == "VllmVersion"]
    assert versions, "no VllmVersion entries in ModelDefaults"
    return max(versions, key=len)


def check_limit(template_text: str) -> int:
    """Return the final user-data base64 size, failing if it exceeds the EC2 limit.
    The params.env chunk is an Fn::Sub in map form; its ${VllmVersionResolved}
    placeholder is expanded to the longest per-model default (the wheel URL)
    before measuring, so the size is the upper bound of the rendered user-data.
    """
    node = yaml.compose(template_text)
    if node is None:
        sys.exit("error: template parsed to an empty YAML document")
    longest_version = _longest_vllm_version(node)
    for key in (
        "Resources",
        "InferenceServerLaunchTemplate",
        "Properties",
        "LaunchTemplateData",
        "UserData",
        "Fn::Base64",
        "Fn::Join",
    ):
        node = _child(node, key)
    text = []
    for p in node.value[1].value:
        if isinstance(p.value, list):
            # Fn::Sub in map form: [template, {placeholder: value}]
            sub_template = p.value[0]
            assert sub_template.value.count("${VllmVersionResolved}") <= 1
            text.append(sub_template.value.replace("${VllmVersionResolved}", longest_version))
        else:
            assert isinstance(p.value, str), "unexpected non-text user-data part"
            text.append(p.value)
    size = len(base64.b64encode("".join(text).encode()))
    if size > USERDATA_LIMIT_B64:
        sys.exit(f"error: user-data is {size} bytes of base64, over the EC2 limit of {USERDATA_LIMIT_B64}")
    return size


def main() -> None:
    """Regenerate the compressed blobs in the template and check the user-data size."""
    template = TEMPLATE.read_text()
    sources = {
        "setup.sh": strip_comments(SCRIPT.read_text()),
        "inference-dashboard.py": strip_py_comments(DASHBOARD.read_text()),
    }

    def blob_line(match: re.Match) -> str:
        name = match.group(1)
        blob = base64.b64encode(lzma.compress(sources[name].encode())).decode()
        return f'echo "{blob}" | base64 -d | xz -d -c > /var/lib/inference-setup/{name}'

    if len(BLOB_RE.findall(template)) != len(sources):
        sys.exit(f"error: expected {len(sources)} blob lines in {TEMPLATE}, found {len(BLOB_RE.findall(template))}")
    template = BLOB_RE.sub(blob_line, template)
    size = check_limit(template)
    TEMPLATE.write_text(template)
    print(f"blobs written (user-data total {size} / {USERDATA_LIMIT_B64})")


if __name__ == "__main__":
    main()
