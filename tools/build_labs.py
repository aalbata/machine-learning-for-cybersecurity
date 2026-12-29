"""Turn the lab sources in labs/src/ into executed notebooks.

Usage, from the repository root:

    python tools/build_labs.py                 # every lab
    python tools/build_labs.py lab02-leakage   # one or more labs by id

Each lab is written as a Python file in the "percent" format: a line
"# %%" starts a code cell and "# %% [markdown]" starts a text cell whose lines
begin with "# ". The script writes labs/<unit>/<lab>.ipynb with an Open in
Colab link at the top, runs it from top to bottom, and saves the outputs.

While the course build runs a lab, the environment variable COURSE_RESULTS
names a file. The last cell of each lab writes the numbers quoted in the
lesson text to that file, which becomes labs/results/<lab>.json.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "labs" / "src"
RESULTS = ROOT / "labs" / "results"
COURSE = yaml.safe_load((ROOT / "content" / "course.yaml").read_text(encoding="utf-8"))
REPO = COURSE["repo"]


def lab_units():
    out = {}
    for unit_id, unit in COURSE["units"].items():
        for lab in unit.get("labs", []):
            out[lab["id"]] = (unit_id, lab)
    return out


def parse_percent(text):
    cells = []
    kind, buf = None, []

    def flush():
        if kind is None:
            return
        while buf and not buf[-1].strip():
            buf.pop()
        while buf and not buf[0].strip():
            buf.pop(0)
        if kind == "markdown":
            lines = [re.sub(r"^# ?", "", ln) if ln.startswith("#") else ln for ln in buf]
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        else:
            cells.append(nbformat.v4.new_code_cell("\n".join(buf)))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def build(lab_id, unit_id, lab):
    src = SRC / f"{lab_id}.py"
    cells = parse_percent(src.read_text(encoding="utf-8"))
    path = f"labs/{unit_id}/{lab_id}.ipynb"
    badge = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
             f"(https://colab.research.google.com/github/{REPO}/blob/main/{path})")
    cells.insert(0, nbformat.v4.new_markdown_cell(badge))
    cells.insert(1, nbformat.v4.new_code_cell(
        "# On Google Colab, install the scikit-learn version the course was built with.\n"
        "# On your own computer, install requirements.txt instead; this cell then does nothing.\n"
        "import subprocess, sys\n"
        "if \"google.colab\" in sys.modules:\n"
        "    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"scikit-learn==1.9.0\"], check=True)"))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": []}

    out_dir = ROOT / "labs" / unit_id
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    res_file = RESULTS / f"{lab_id}.json"
    if res_file.exists():
        res_file.unlink()
    os.environ["COURSE_RESULTS"] = str(res_file)
    os.environ["PYTHONHASHSEED"] = "0"
    # The language model of Lab 10a is downloaded on the first run and read from the local cache after that.
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if any(hub.glob("models--*--SmolLM2-360M-Instruct")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t0 = time.time()
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(out_dir)}})
    client.execute()
    secs = time.time() - t0
    # Keep only standard output and rich results; drop warnings written to stderr,
    # which can contain local file paths.
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
            cell.metadata = {}
            for o in cell.outputs:
                o.pop("metadata", None) if o.get("output_type") == "stream" else None
        else:
            cell.metadata = {}
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:02d}"
    # Fixed line endings, so that a rebuild on Windows changes only what really changed.
    (out_dir / f"{lab_id}.ipynb").write_text(nbformat.writes(nb) + "\n", encoding="utf-8", newline="\n")
    if not res_file.exists():
        raise SystemExit(f"{lab_id}: the last cell did not save its results")
    data = json.loads(res_file.read_text(encoding="utf-8"))
    data["seconds"] = round(secs, 1)
    res_file.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{lab_id}: {secs:.1f} s, {len(data.get('results', {}))} results")


def main():
    labs = lab_units()
    wanted = sys.argv[1:] or [k for k in labs if (SRC / f"{k}.py").exists()]
    for lab_id in wanted:
        if lab_id not in labs:
            raise SystemExit(f"unknown lab {lab_id}")
        unit_id, lab = labs[lab_id]
        build(lab_id, unit_id, lab)


if __name__ == "__main__":
    main()
