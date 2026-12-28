"""One command that runs every check this manuscript has needed.

Why this exists: the paper has been edited by many separate find-and-replace passes,
and each pass has a habit of leaving collateral damage that only shows up a round
later. Running this before every submission or upload turns "discover one bug per
review round" into "one command, all of them".

    python check_paper.py

Exit code 0 = clean. Non-zero = the count of problems found.
It checks, for main.tex and supplementary.tex:

  STRUCTURE   dangling \\ref, duplicate \\label, unbalanced $ and {}, unclosed
              environments, duplicate \\usepackage
  BIBLIOGRAPHY every \\bibitem cited, every \\cite defined, no duplicate keys
  EDIT SCARS  doubled prefixes (Theorem~Theorem), prose left where a number
              belongs (Table~the ...), doubled backslashes (\\\\ref), leftover
              TODO/??/[TBD], internal notes that escaped into captions
  FIGURES     every \\includegraphics file exists; the root copy matches the
              generator's copy in src/figures (a figure regenerated after the zip
              was built is the classic silent failure)
  NUMBERS     every value the manuscript quotes from a results artifact still
              matches that artifact
  LENGTH      character count and a page estimate, abstract word count
"""

from __future__ import annotations

import collections
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "IRS_standardized", "IRS_standardized", "src")
RES = os.path.join(SRC, "results")
CHARS_PER_PAGE = 6150.0          # calibrated against a real compile of this class

problems: list[str] = []


def bad(section: str, msg: str) -> None:
    problems.append("[%s] %s" % (section, msg))


def read(p):
    return io.open(p, encoding="utf-8").read()


# --------------------------------------------------------------- structure
EDIT_SCARS = [
    (r"Theorem~Theorem|Corollary~Corollary|Proposition~Proposition|Lemma~Lemma"
     r"|Definition~Definition|Table~Table|Section~Section|Fig\.~Fig\.",
     "doubled numbering prefix"),
    (r"Theorem~the |Corollary~the |Proposition~the |Definition~the |Table~the "
     r"|Tables~the |Section~the |Sections~the |Fig\.~the |Figure~the ",
     "prose where a number belongs"),
    (r"\\\\[a-zA-Z]+\{", "doubled backslash before a command"),
    (r"TODO|FIXME|XXX|\[TBD\]|\?\?", "leftover placeholder"),
    (r"are the ones to cite|we previously quoted|raised during review"
     r"|identified above", "internal note left in the text"),
]


def check_doc(name: str) -> None:
    p = os.path.join(ROOT, name)
    if not os.path.exists(p):
        bad("STRUCTURE", "%s is missing" % name)
        return
    t = read(p)
    body = t.split(r"\begin{document}")[-1]

    labs = re.findall(r"\\label\{([^}]+)\}", t)
    refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", t))
    for d in sorted(refs - set(labs)):
        bad("STRUCTURE", "%s: dangling \\ref{%s}" % (name, d))
    for d in sorted({x for x in labs if labs.count(x) > 1}):
        bad("STRUCTURE", "%s: duplicate \\label{%s}" % (name, d))

    if body.count("$") % 2:
        bad("STRUCTURE", "%s: odd number of $" % name)
    if body.count("{") != body.count("}"):
        bad("STRUCTURE", "%s: brace imbalance %+d"
            % (name, body.count("{") - body.count("}")))
    for env in ("table", "figure", "equation", "theorem", "itemize", "enumerate",
                "tabular", "abstract"):
        o = len(re.findall(r"\\begin\{%s\*?\}" % env, body))
        c = len(re.findall(r"\\end\{%s\*?\}" % env, body))
        if o != c:
            bad("STRUCTURE", "%s: %s %d begin vs %d end" % (name, env, o, c))

    pk = [x.strip() for m in re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", t)
          for x in m.split(",")]
    for k, v in collections.Counter(pk).items():
        if v > 1:
            bad("STRUCTURE", "%s: \\usepackage{%s} loaded %d times" % (name, k, v))

    bi = re.findall(r"\\bibitem\{([^}]+)\}", t)
    cited = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", t):
        cited |= {x.strip() for x in m.split(",")}
    for d in sorted(set(bi) - cited):
        bad("BIBLIOGRAPHY", "%s: \\bibitem{%s} never cited" % (name, d))
    for d in sorted(cited - set(bi)):
        bad("BIBLIOGRAPHY", "%s: \\cite{%s} has no \\bibitem" % (name, d))
    for k, v in collections.Counter(bi).items():
        if v > 1:
            bad("BIBLIOGRAPHY", "%s: duplicate bibitem key %s" % (name, k))

    for pat, what in EDIT_SCARS:
        for m in re.finditer(pat, t, re.I):
            line = t[:m.start()].count("\n") + 1
            bad("EDIT SCARS", "%s:%d %s -- ...%s..."
                % (name, line, what,
                   " ".join(t[max(0, m.start() - 40):m.start() + 60].split())))

    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t):
        f = m.group(1)
        if not os.path.exists(os.path.join(ROOT, f)):
            bad("FIGURES", "%s references a missing file: %s" % (name, f))


# --------------------------------------------------------------- figures
def check_figures() -> None:
    gen = os.path.join(SRC, "figures")
    if not os.path.isdir(gen):
        return
    import hashlib
    h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    for f in os.listdir(gen):
        a = os.path.join(gen, f)
        b = os.path.join(ROOT, "figures", f)
        if os.path.exists(b) and h(a) != h(b):
            bad("FIGURES", "figures/%s is stale: the generator's copy in "
                           "src/figures differs" % f)


# --------------------------------------------------------------- numbers
def check_numbers(tex: str) -> None:
    """Every headline value must still match the artifact it came from."""
    def want(label, path, fn):
        p = os.path.join(RES, path)
        if not os.path.exists(p):
            bad("NUMBERS", "missing artifact %s (needed for %s)" % (path, label))
            return
        try:
            for lab, s in fn(json.load(open(p)) if path.endswith(".json") else p):
                if s not in tex:
                    bad("NUMBERS", "%s: %s not found in the manuscript" % (lab, s))
        except Exception as e:                       # noqa: BLE001
            bad("NUMBERS", "%s: could not verify (%s)" % (label, e))

    want("beta retrain", "beta_retrain.json", lambda d: [
        ("beta rppo mean", "%.1f" % d["per_seed"]["rppo"]["mean"]),
        ("beta mlpppo mean", "%.1f" % d["per_seed"]["mlpppo"]["mean"]),
        ("beta playbook mean", "%.1f" % d["per_seed"]["playbook"]["mean"])])

    want("erank MLP control", "erank_mlp_control.json", lambda d: [
        ("erank MLP start", "%.2f" % d["start"]),
        ("erank MLP end", "%.2f" % d["end"])])

    want("unpaired tests", "stats_unpaired.json", lambda d: [
        ("N6 playbook Cliff", "%+.2f" % d["N6"]["playbook"]["cliffs_delta"]),
        ("N6 mlpppo Cliff", "%+.2f" % d["N6"]["mlpppo"]["cliffs_delta"])])

    want("seed-level", "stats_seed_level.json", lambda d: [
        ("N6 playbook p", "%.3f" % d["N6"]["playbook"]["p_one_sided"])])


# --------------------------------------------------------------- length
def report_length() -> None:
    for name in ("main.tex", "supplementary.tex"):
        p = os.path.join(ROOT, name)
        if not os.path.exists(p):
            continue
        b = read(p).split(r"\begin{document}")[-1]
        print("   %-18s %6d chars   ~%.1f pages"
              % (name, len(b), len(b) / CHARS_PER_PAGE))
    t = read(os.path.join(ROOT, "main.tex"))
    if r"\begin{abstract}" in t:
        a = t[t.index(r"\begin{abstract}"):t.index(r"\end{abstract}")]
        a = re.sub(r"\$[^$]*\$", "X", a)
        a = re.sub(r"\\[a-zA-Z]+", " ", a)
        n = len(re.sub(r"[{}~^_\\]", " ", a).split())
        print("   abstract           %6d words%s"
              % (n, "   <-- IEEE prefers 150-250" if n > 250 else ""))


def main() -> int:
    for name in ("main.tex", "supplementary.tex"):
        check_doc(name)
    check_figures()
    check_numbers(read(os.path.join(ROOT, "main.tex")))

    print("=" * 72)
    if problems:
        for p in problems:
            print("  " + p)
        print("=" * 72)
        print("%d problem(s)" % len(problems))
    else:
        print("  no problems found")
        print("=" * 72)
    report_length()
    print("\nNOTE: this cannot replace a compile. Overfull boxes, float placement")
    print("and the true page count only come from pdflatex. Read the .log too.")
    return len(problems)


if __name__ == "__main__":
    sys.exit(main())
