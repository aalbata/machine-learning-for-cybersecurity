"""Build the course website in docs/ from the Markdown sources in content/.

Usage, from the repository root:

    python tools/build_site.py
    python tools/build_site.py --partial --out <dir>   # build what exists so far

Sources
    content/course.yaml        units, lessons and labs, in order
    content/<unit>/<lesson>.md one file per lesson
    content/<unit>/exercises.md
    content/<unit>/quiz.yaml
    content/refs/*.yaml        bibliography entries, keyed by citation key
    content/*.md               start, primer and glossary pages
    figures/*.svg              figures made by tools/make_figures.py
    labs/<unit>/<lab>.ipynb    executed notebooks made by tools/build_labs.py
    labs/results/<lab>.json    numbers saved by each executed notebook

Markup added to Markdown
    [@key] or [@a; @b]         parenthetical citation, (Axelsson, 2000)
    [+@key]                    narrative citation, Axelsson (2000)
    {{res:<lab>.<name>}}       a number from a lab, with an optional format
                               spec after a second colon, {{res:lab01-first-look.prevalence:.1%}}
    [[fig:<name>]]             a reference to a figure, "Figure 2.3"
    ::: figure <name>          a figure block; the lines up to ::: are its caption
    ::: answer                 a collapsed answer, up to :::
    ::: note <title>           a side note, up to :::
    ::: lab <lab id>           a card that links to a lab

The build stops with an error on an unknown citation key, figure, lab or
result, so that a page is never published with a dangling reference.
"""

import html
import json
import re
import shutil
import sys
from pathlib import Path

import markdown
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
DOCS = ROOT / "docs"
FIGURES = ROOT / "figures"
LABS = ROOT / "labs"
ASSETS = ROOT / "tools" / "site"

COURSE = yaml.safe_load((CONTENT / "course.yaml").read_text(encoding="utf-8"))
REPO = COURSE["repo"]
GITHUB = f"https://github.com/{REPO}"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main"
BYLINE = f'{COURSE["author"]}, {COURSE["affiliation"]}'

ERRORS = []
PARTIAL = "--partial" in sys.argv
if "--out" in sys.argv:
    DOCS = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()


def fail(msg):
    ERRORS.append(msg)


# ---------------------------------------------------------------- bibliography

def load_refs():
    refs = {}
    for f in sorted((CONTENT / "refs").glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for key, entry in data.items():
            if key in refs and refs[key] != entry:
                fail(f"reference {key} is defined differently in two files ({f.name})")
            refs[key] = entry
    # Author-year labels, with a/b suffixes when two works share both.
    groups = {}
    for key, e in refs.items():
        groups.setdefault((surnames(e), str(e["year"])), []).append(key)
    for (names, year), keys in groups.items():
        keys.sort(key=lambda k: refs[k]["title"].lower())
        for i, k in enumerate(keys):
            refs[k]["_year"] = year + ("abcdefgh"[i] if len(keys) > 1 else "")
            refs[k]["_names"] = names
    return refs


def family(name):
    name = name.strip()
    if name.startswith("{") and name.endswith("}"):
        return name[1:-1]
    return name.split(",")[0].strip()


def surnames(e):
    a = e["authors"]
    if len(a) == 1:
        return family(a[0])
    if len(a) == 2:
        return f"{family(a[0])} and {family(a[1])}"
    return f"{family(a[0])} et al."


def initials(given):
    parts = re.split(r"([\s-])", given.strip())
    out = ""
    for p in parts:
        if p in (" ", ""):
            continue
        if p == "-":
            out = out.rstrip() + "-"
            continue
        out += p[0] + ". "
    return out.strip()


def author_list(e):
    names = []
    for a in e["authors"]:
        a = a.strip()
        if a.startswith("{"):
            names.append(a[1:-1])
        elif "," in a:
            fam, given = [s.strip() for s in a.split(",", 1)]
            names.append(f"{fam}, {initials(given)}")
        else:
            names.append(a)
    if len(names) > 20:
        names = names[:19] + ["...", names[-1]]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + ", and " + names[-1]


def format_ref(key, e):
    """One bibliography entry as HTML, in an author-year style."""
    esc = html.escape
    parts = [f'{esc(author_list(e))} ({esc(e["_year"])}).']
    title = esc(e["title"])
    kind = e.get("type", "article")
    if kind in ("book", "report", "standard", "web"):
        parts.append(f"<i>{title}</i>.")
    else:
        parts.append(f"{title}.")
    venue = e.get("venue")
    if venue:
        v = f"<i>{esc(venue)}</i>"
        if e.get("volume"):
            v += f", {esc(str(e['volume']))}"
            if e.get("issue"):
                v += f"({esc(str(e['issue']))})"
        if e.get("pages"):
            v += f", {esc(str(e['pages']))}"
        parts.append(v + ".")
    if e.get("publisher"):
        parts.append(esc(e["publisher"]) + ".")
    if e.get("note"):
        parts.append(esc(e["note"]) + ".")
    if e.get("doi"):
        d = e["doi"]
        parts.append(f'<a href="https://doi.org/{esc(d)}">https://doi.org/{esc(d)}</a>')
    elif e.get("url"):
        parts.append(f'<a href="{esc(e["url"])}">{esc(e["url"])}</a>')
    return f'<li id="ref-{key}">' + " ".join(parts) + "</li>"


REFS = None


def cite(text, used, page_prefix):
    """Replace citation markup and record which keys a page uses."""
    def one(key):
        if key not in REFS:
            fail(f"unknown citation key {key}")
            return key
        used.append(key)
        e = REFS[key]
        return e["_names"], e["_year"]

    def paren(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        items = []
        for k in keys:
            r = one(k)
            if isinstance(r, tuple):
                items.append(f'<a class="cite" href="{page_prefix}#ref-{k}">{html.escape(r[0])}, {r[1]}</a>')
        return "(" + "; ".join(items) + ")"

    def narrative(m):
        k = m.group(1)
        r = one(k)
        if not isinstance(r, tuple):
            return k
        return f'<a class="cite" href="{page_prefix}#ref-{k}">{html.escape(r[0])} ({r[1]})</a>'

    text = re.sub(r"\[\+@([\w:-]+)\]", narrative, text)
    text = re.sub(r"\[(@[\w:-]+(?:\s*;\s*@[\w:-]+)*)\]", paren, text)
    return text


# ---------------------------------------------------------------- results and figures

def load_results():
    res = {}
    for f in sorted((LABS / "results").glob("*.json")):
        res[f.stem] = json.loads(f.read_text(encoding="utf-8")).get("results", {})
    return res


RESULTS = None


def fill_results(text, where):
    def repl(m):
        lab, name, spec = m.group(1), m.group(2), m.group(3)
        if lab not in RESULTS or name not in RESULTS[lab]:
            fail(f"{where}: no result {lab}.{name}")
            return m.group(0)
        v = RESULTS[lab][name]
        try:
            return format(v, spec) if spec else str(v)
        except (ValueError, TypeError):
            fail(f"{where}: cannot format {lab}.{name}={v!r} with {spec!r}")
            return str(v)
    return re.sub(r"\{\{res:([\w-]+)\.(\w+)(?::([^}]*))?\}\}", repl, text)


FIG_NUMBERS = {}


def number_figures():
    """Figures are numbered within a unit in the order they appear."""
    for unit_id, unit in COURSE["units"].items():
        u = int(unit_id.split("-")[1])
        n = 0
        for lesson in unit["lessons"]:
            src = CONTENT / unit_id / f"{lesson['slug']}.md"
            if not src.exists():
                continue
            for m in re.finditer(r"^::: figure ([\w-]+)", src.read_text(encoding="utf-8"), re.M):
                n += 1
                name = m.group(1)
                if name in FIG_NUMBERS:
                    fail(f"figure {name} is used twice")
                FIG_NUMBERS[name] = (f"{u}.{n}", f"../{unit_id}/{lesson['slug']}.html#fig-{name}")


def plain_math(text):
    """Write the simple TeX of a caption in plain characters."""
    ref = r"\\eqref\{[^}]+\}"
    text = re.sub(rf", equation {ref}(,|(?=\.))", "", text)
    text = re.sub(rf"equations {ref} and {ref}", "the equations in the text", text)
    text = re.sub(rf"equation {ref}", "the equation in the text", text)
    text = re.sub(rf"\s*{ref}", "", text)
    text = re.sub(r"\\\(|\\\)|\\left|\\right|\\,", "", text)
    text = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", text).replace("\\varepsilon", "epsilon")
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    return re.sub(r"([_^])\{([^{}]*)\}", r"\1\2", text)


def figure_alt(caption, where):
    """The text alternative of a figure: its number and the first sentence of its caption.

    The whole caption follows the image, so the alternative stays short and is never cut."""
    text = html.unescape(re.sub(r"<[^>]+>", "", caption)).strip()
    number, _, rest = text.partition(". ")
    first = re.split(r"(?<=\.)(?<!al\.)(?<!vs\.)\s+(?=[A-Z(\\])", rest)[0]
    alt = plain_math(f"{number}. {first}")
    if re.search(r"[\\{}]|\[\+?@|\[\[", alt):
        fail(f"{where}: the first sentence of the caption of {number} has markup that a text alternative cannot show")
    return html.escape(alt)


def blocks(text, where, depth):
    """Expand ::: blocks before Markdown conversion."""
    out = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^::: (figure|answer|note|lab)\s*(.*)$", line)
        if not m:
            out.append(line)
            i += 1
            continue
        kind, arg = m.group(1), m.group(2).strip()
        j = i + 1
        body = []
        while j < len(lines) and lines[j].strip() != ":::":
            body.append(lines[j])
            j += 1
        if j == len(lines):
            fail(f"{where}: unclosed ::: {kind}")
        inner = md("\n".join(body))
        if kind == "figure":
            if arg not in FIG_NUMBERS:
                fail(f"{where}: figure {arg} not numbered")
                num = "?"
            else:
                num = FIG_NUMBERS[arg][0]
            svg = FIGURES / f"{arg}.svg"
            if not svg.exists():
                fail(f"{where}: missing figures/{arg}.svg")
            src = f"{depth}figures/{arg}.svg"
            cap = inner.strip()
            cap = re.sub(r"^<p>", f"<p><span class=\"fignum\">Figure {num}.</span> ", cap, count=1)
            alt = figure_alt(cap, where)
            out.append(f'\n<figure id="fig-{arg}"><a href="{src}"><img src="{src}" alt="{alt}" loading="lazy"></a>'
                       f"<figcaption>{cap}</figcaption></figure>\n")
        elif kind == "answer":
            out.append(f'\n<details class="answer"><summary>Show the answer</summary>{inner}</details>\n')
        elif kind == "note":
            title = html.escape(arg) if arg else "Note"
            out.append(f'\n<aside class="note"><p class="note-title">{title}</p>{inner}</aside>\n')
        elif kind == "lab":
            lab = LAB_INDEX.get(arg)
            if not lab:
                fail(f"{where}: unknown lab {arg}")
            else:
                out.append("\n" + lab_card(lab, depth) + inner + "\n")
        i = j + 1
    return "\n".join(out)


def md(text):
    return markdown.markdown(
        text,
        extensions=["fenced_code", "tables", "codehilite", "pymdownx.arithmatex", "attr_list", "md_in_html",
                    "toc", "sane_lists"],
        extension_configs={
            "codehilite": {"css_class": "code", "guess_lang": False},
            "pymdownx.arithmatex": {"generic": True},
            "toc": {"permalink": False},
        },
    )


def fig_refs(text, where):
    def repl(m):
        name = m.group(1)
        if name not in FIG_NUMBERS:
            fail(f"{where}: reference to unknown figure {name}")
            return "Figure ?"
        num, href = FIG_NUMBERS[name]
        return f'<a href="{href}">Figure {num}</a>'
    return re.sub(r"\[\[fig:([\w-]+)\]\]", repl, text)


# ---------------------------------------------------------------- labs

LAB_INDEX = {}


def lab_label(unit_id, i, n_labs):
    """Lab 2 for a unit with one lab; Lab 3a, Lab 3b for a unit with several."""
    u = int(unit_id[-2:])
    return f"Lab {u}" if n_labs == 1 else f"Lab {u}{'abcdefgh'[i]}"


def index_labs():
    for unit_id, unit in COURSE["units"].items():
        labs = unit.get("labs", [])
        for i, lab in enumerate(labs):
            LAB_INDEX[lab["id"]] = dict(lab, unit=unit_id, label=lab_label(unit_id, i, len(labs)))


def lab_card(lab, depth):
    nb = f"labs/{lab['unit']}/{lab['id']}.ipynb"
    label = LAB_INDEX.get(lab["id"], {}).get("label", "Lab")
    return (f'<div class="labcard"><p class="labcard-kind">{label}</p>'
            f'<p class="labcard-title"><a href="{depth}{lab["unit"]}/{lab["id"]}.html">{html.escape(lab["title"])}</a></p>'
            f'<p class="labcard-links"><a href="{COLAB}/{nb}">Open in Colab</a>'
            f'<a href="{depth}{lab["unit"]}/{lab["id"]}.html">Read with outputs</a>'
            f'<a href="{GITHUB}/blob/main/{nb}">Notebook on GitHub</a>'
            f'<span>About {lab["minutes"]} minute{"s" if lab["minutes"] != 1 else ""} to run on a laptop CPU</span></p></div>')


def render_notebook(lab, out_dir):
    """A static page of an executed notebook, with its outputs."""
    path = LABS / lab["unit"] / f"{lab['id']}.ipynb"
    if not path.exists():
        if not PARTIAL:
            fail(f"missing notebook {path.relative_to(ROOT)}")
        return ""
    nb = json.loads(path.read_text(encoding="utf-8"))
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    n_img = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if "colab-badge" in src or "colab.research.google.com" in src:
                continue
            # The page already shows the title of the lab, so the notebook's own title is left out.
            parts.append(md(re.sub(r"\A# .*\n*", "", src)))
            continue
        if cell["cell_type"] != "code":
            continue
        parts.append(f'<pre class="nbcode"><code>{html.escape(src)}</code></pre>')
        for o in cell.get("outputs", []):
            if o["output_type"] == "stream" and o.get("name") == "stdout":
                parts.append(f'<pre class="nbout">{html.escape("".join(o["text"]))}</pre>')
            elif o["output_type"] in ("execute_result", "display_data"):
                data = o.get("data", {})
                if "image/png" in data:
                    n_img += 1
                    import base64
                    name = f"{lab['id']}-{n_img}.png"
                    (img_dir / name).write_bytes(base64.b64decode(data["image/png"]))
                    parts.append(f'<img class="nbimg" src="img/{name}" alt="Plot produced by the cell above" loading="lazy">')
                elif "text/html" in data and "<table" in "".join(data["text/html"]):
                    parts.append(f'<div class="nbtable">{"".join(data["text/html"])}</div>')
                elif "text/plain" in data:
                    parts.append(f'<pre class="nbout">{html.escape("".join(data["text/plain"]))}</pre>')
    return "\n".join(parts)


# ---------------------------------------------------------------- page assembly

PAGE = (ASSETS / "page.html").read_text(encoding="utf-8")


def page(title, heading, body, depth, kicker="", pager="", refs_html="", summary=""):
    """Fill the page template. The summary is what search engines and shared links show."""
    if not summary:
        lesson = re.search(r"Lesson [\d.]+$", kicker)
        lesson = f"{lesson.group(0)}. " if lesson else ""
        summary = f'{lesson}{title.split(" | ")[0]}. {COURSE["title"]}, a free course by {COURSE["author"]}.'
    return (PAGE.replace("{{title}}", html.escape(title))
                .replace("{{summary}}", html.escape(summary))
                .replace("{{site_title}}", html.escape(COURSE["title"]))
                .replace("{{kicker}}", kicker)
                .replace("{{heading}}", heading)
                .replace("{{byline}}", html.escape(BYLINE))
                .replace("{{body}}", body)
                .replace("{{refs}}", refs_html)
                .replace("{{pager}}", pager)
                .replace("{{depth}}", depth)
                .replace("{{github}}", GITHUB))


def references_section(keys, depth):
    seen = []
    for k in keys:
        if k not in seen and k in REFS:
            seen.append(k)
    if not seen:
        return ""
    seen.sort(key=lambda k: (REFS[k]["_names"].lower(), REFS[k]["_year"]))
    items = "\n".join(format_ref(k, REFS[k]) for k in seen)
    return f'<section class="references"><h2 id="references">References</h2><ol class="refs">{items}</ol></section>'


def render_md_page(src_text, where, depth):
    used = []
    if re.search(r"\(\[\+?@", src_text):
        fail(f"{where}: a citation inside parentheses renders with doubled parentheses")
    if "\\_" in src_text:
        fail(f"{where}: '\\_' renders with a visible backslash; write identifiers in code spans instead")
    labels = re.findall(r"\\label\{([^}]+)\}", src_text)
    for dup in sorted({x for x in labels if labels.count(x) > 1}):
        fail(f"{where}: equation label {dup} defined twice")
    for ref in sorted(set(re.findall(r"\\eqref\{([^}]+)\}", src_text)) - set(labels)):
        fail(f"{where}: \\eqref{{{ref}}} has no \\label on the same page")
    text = fill_results(src_text, where)
    first, _, rest = text.partition("\n")
    heading = first.lstrip("# ").strip()
    rest = blocks(rest, where, depth)
    rest = cite(rest, used, "")
    rest = fig_refs(rest, where)
    body = md(rest)
    return heading, body, used


def sequence():
    """The reading order used by the previous and next links."""
    seq = [("start.html", "How to use this course"), ("primer.html", "Python primer")]
    for unit_id, unit in COURSE["units"].items():
        seq.append((f"{unit_id}/index.html", f'Unit {int(unit_id[-2:])}. {unit["title"]}'))
        for lesson in unit["lessons"]:
            seq.append((f"{unit_id}/{lesson['slug']}.html", lesson["title"]))
        for lab in unit.get("labs", []):
            seq.append((f"{unit_id}/{lab['id']}.html", f"{LAB_INDEX[lab['id']]['label']}. {lab['title']}"))
        if (CONTENT / unit_id / "exercises.md").exists():
            seq.append((f"{unit_id}/exercises.html", f'Unit {int(unit_id[-2:])} exercises'))
        if (CONTENT / unit_id / "quiz.yaml").exists():
            seq.append((f"{unit_id}/quiz.html", f'Unit {int(unit_id[-2:])} self-check quiz'))
    seq.append(("glossary.html", "Glossary"))
    seq.append(("references.html", "All references"))
    return seq


SEQ = None


def pager(path, depth):
    idx = [p for p, _ in SEQ].index(path)
    links = [f'<a href="{depth}index.html">Contents</a>']
    if idx > 0:
        p, t = SEQ[idx - 1]
        links.append(f'<a href="{depth}{p}" rel="prev">Previous: {html.escape(t)}</a>')
    if idx + 1 < len(SEQ):
        p, t = SEQ[idx + 1]
        links.append(f'<a href="{depth}{p}" rel="next">Next: {html.escape(t)}</a>')
    return "\n".join(links)


def write(path, text):
    out = DOCS / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")


def build_unit(unit_id, unit):
    u = int(unit_id[-2:])
    depth = "../"
    kicker = f'<a href="index.html">Unit {u}</a>'
    unit_keys = []
    # Lessons
    for n, lesson in enumerate(unit["lessons"], 1):
        src = CONTENT / unit_id / f"{lesson['slug']}.md"
        if not src.exists():
            if not PARTIAL:
                fail(f"missing {src.relative_to(ROOT)}")
            continue
        where = str(src.relative_to(ROOT))
        heading, body, used = render_md_page(src.read_text(encoding="utf-8"), where, depth)
        if heading != lesson["title"]:
            fail(f"{where}: heading {heading!r} differs from course.yaml title {lesson['title']!r}")
        unit_keys += used
        path = f"{unit_id}/{lesson['slug']}.html"
        write(path, page(f"{heading} | {COURSE['title']}", html.escape(heading), body, depth,
                         kicker=f"{kicker} &middot; Lesson {u}.{n}", pager=pager(path, depth),
                         refs_html=references_section(used, depth)))
    # Labs
    for lab in unit.get("labs", []):
        lab = dict(lab, unit=unit_id)
        if PARTIAL and not (LABS / unit_id / f"{lab['id']}.ipynb").exists():
            continue
        path = f"{unit_id}/{lab['id']}.html"
        body = lab_card(lab, depth) + render_notebook(lab, DOCS / unit_id)
        label = LAB_INDEX[lab["id"]]["label"]
        write(path, page(f"{label}. {lab['title']} | {COURSE['title']}", html.escape(lab["title"]), body, depth,
                         kicker=f"{kicker} &middot; {label}", pager=pager(path, depth)))
    # Exercises
    ex = CONTENT / unit_id / "exercises.md"
    if ex.exists():
        where = str(ex.relative_to(ROOT))
        heading, body, used = render_md_page(ex.read_text(encoding="utf-8"), where, depth)
        unit_keys += used
        path = f"{unit_id}/exercises.html"
        write(path, page(f"{heading} | {COURSE['title']}", html.escape(heading), body, depth,
                         kicker=f"{kicker} &middot; Exercises", pager=pager(path, depth),
                         refs_html=references_section(used, depth)))
    # Quiz
    qz = CONTENT / unit_id / "quiz.yaml"
    if qz.exists():
        path = f"{unit_id}/quiz.html"
        body = quiz_html(qz, unit_id)
        write(path, page(f"Unit {u} self-check quiz | {COURSE['title']}", f"Unit {u} self-check quiz", body, depth,
                         kicker=f"{kicker} &middot; Quiz", pager=pager(path, depth)))
    # Unit overview
    items = []
    for n, lesson in enumerate(unit["lessons"], 1):
        items.append(f'<li><a href="{lesson["slug"]}.html">{u}.{n} {html.escape(lesson["title"])}</a></li>')
    labs = "".join(lab_card(dict(lab, unit=unit_id), depth) for lab in unit.get("labs", []))
    extra = []
    if ex.exists():
        extra.append('<li><a href="exercises.html">Exercises with worked solutions</a></li>')
    if qz.exists():
        extra.append('<li><a href="quiz.html">Self-check quiz</a></li>')
    intro = CONTENT / unit_id / "overview.md"
    intro_html = md(intro.read_text(encoding="utf-8")) if intro.exists() else f"<p>{html.escape(unit['summary'])}</p>"
    body = (intro_html + "<h2>Lessons</h2><ol class=\"lessons\">" + "".join(items) + "</ol>"
            + (f"<h2>Labs</h2>{labs}" if labs else "")
            + (f"<h2>Practice</h2><ul class=\"practice\">{''.join(extra)}</ul>" if extra else ""))
    path = f"{unit_id}/index.html"
    write(path, page(f"Unit {u}. {unit['title']} | {COURSE['title']}", f"Unit {u}. {html.escape(unit['title'])}",
                     body, depth, kicker=f'<a href="../index.html">Contents</a>', pager=pager(path, depth),
                     summary=unit["summary"]))
    return unit_keys


def quiz_html(path, unit_id):
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    qs = []
    for i, q in enumerate(items, 1):
        opts = q["options"]
        if not (0 <= q["answer"] < len(opts)):
            fail(f"{path.name} question {i}: answer index out of range")
        render = lambda s: md(fill_results(str(s), str(path))).strip()
        inline = lambda s: re.sub(r"^<p>(.*)</p>$", r"\1", render(s), flags=re.S)
        qs.append({"q": render(q["q"]), "options": [inline(o) for o in opts], "answer": q["answer"],
                   "explain": render(q["explain"])})
    data = json.dumps(qs).replace("</", "<\\/")
    return ('<p class="quiz-intro">These questions check your understanding of the unit. Choose an answer for each, '
            'then select Check answers to see which you got right and why. Nothing is recorded or sent anywhere.</p>'
            f'<div id="quiz"></div><noscript><p>The quiz needs JavaScript. Its questions, answers and explanations are also in '
            f'<a href="{GITHUB}/blob/main/content/{unit_id}/quiz.yaml">the source file on GitHub</a>.</p></noscript>'
            f'<script id="quiz-data" type="application/json">{data}</script>'
            '<script src="../assets/quiz.js"></script>')


def build_simple(name, title):
    src = CONTENT / f"{name}.md"
    if not src.exists():
        if not PARTIAL:
            fail(f"missing content/{name}.md")
        return []
    heading, body, used = render_md_page(src.read_text(encoding="utf-8"), f"content/{name}.md", "")
    path = f"{name}.html"
    write(path, page(f"{heading} | {COURSE['title']}", html.escape(heading), body, "",
                     kicker='<a href="index.html">Contents</a>', pager=pager(path, ""),
                     refs_html=references_section(used, "")))
    return used


def build_index():
    home = CONTENT / "home.md"
    intro = md(home.read_text(encoding="utf-8")) if home.exists() else ""
    parts = [intro, '<h2 id="contents">Contents</h2>',
             '<ul class="front"><li><a href="start.html">How to use this course</a></li>'
             '<li><a href="primer.html">Python primer</a></li></ul>']
    for part in COURSE["parts"]:
        parts.append(f'<h3 class="part">{html.escape(part["title"])}</h3><ol class="units">')
        for unit_id in part["units"]:
            unit = COURSE["units"][unit_id]
            u = int(unit_id[-2:])
            parts.append(f'<li value="{u}"><a class="unit" href="{unit_id}/index.html">{html.escape(unit["title"])}</a>'
                         f'<span>{html.escape(unit["summary"])}</span></li>')
        parts.append("</ol>")
    parts.append('<ul class="front"><li><a href="glossary.html">Glossary</a></li>'
                 '<li><a href="references.html">All references</a></li></ul>')
    body = "\n".join(parts)
    html_text = page(COURSE["title"], html.escape(COURSE["title"]), body, "",
                     kicker=html.escape(COURSE["subtitle"]), pager="",
                     summary=f'{COURSE["subtitle"]}, by {COURSE["author"]}.')
    write("index.html", html_text)


def build_bibliography(all_keys):
    keys = sorted(set(all_keys), key=lambda k: (REFS[k]["_names"].lower(), REFS[k]["_year"]))
    unused = sorted(set(REFS) - set(all_keys))
    for k in unused:
        if not PARTIAL:
            fail(f"reference {k} is never cited")
    items = "\n".join(format_ref(k, REFS[k]) for k in keys)
    body = (f"<p>Every work cited anywhere in the course, {len(keys)} in all. Each lesson also lists the works it cites "
            f"at its end.</p><ol class=\"refs\">{items}</ol>")
    write("references.html", page(f"All references | {COURSE['title']}", "All references", body, "",
                                  kicker='<a href="index.html">Contents</a>', pager=pager("references.html", "")))


def main():
    global REFS, RESULTS, SEQ
    REFS = load_refs()
    RESULTS = load_results()
    index_labs()
    number_figures()
    SEQ = sequence()
    if DOCS.exists():
        shutil.rmtree(DOCS)
    DOCS.mkdir()
    shutil.copytree(ASSETS / "assets", DOCS / "assets")
    (DOCS / "figures").mkdir()
    for f in FIGURES.glob("*.svg"):
        shutil.copy2(f, DOCS / "figures" / f.name)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    keys = []
    keys += build_simple("start", "How to use this course")
    keys += build_simple("primer", "Python primer")
    keys += build_simple("glossary", "Glossary")
    for unit_id, unit in COURSE["units"].items():
        keys += build_unit(unit_id, unit)
    build_index()
    build_bibliography(keys)
    if ERRORS:
        print(f"{len(ERRORS)} problem(s):")
        for e in ERRORS:
            print("  " + e)
        sys.exit(1)
    print(f"built {sum(1 for _ in DOCS.rglob('*.html'))} pages, {len(set(keys))} references cited")


if __name__ == "__main__":
    main()
