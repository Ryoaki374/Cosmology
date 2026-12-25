#!/usr/bin/env python3
"""Consistency audit of the textbook (``04`` §5). Exit code 1 if anything fails.

Checks
1. every derivation contract of ``01_textbook_spec.md`` is tagged in the text and
   listed in appendix H;
2. every ``\\ref``/``\\eqref`` has a label, every ``\\val``/``\\pct`` key exists;
3. every figure used is produced by a notebook source, and every figure produced
   is used (exceptions: ``UNUSED_OK``);
4. bare numbers: each decimal number or percentage written by hand must be listed
   with a reason in ``textbook/literal_numbers.yaml``;
5. each chapter has the input/output paragraph, a box, a summary, 3-6 exercises
   with as many answers in appendix G, and no phrase that skips a derivation;
6. captions of slide reproductions carry the prescribed sentence.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "textbook"
UNUSED_OK = {"NB5_04_peaks"}          # same content as the table of section 12.2
SLIDES = ("NB3_01", "NB3_02", "NB3_03", "NB3_04", "NB3_05", "NB3_06", "NB5_06")
NUMBER = re.compile(r"(?<![\w.{-])\d+\.\d+|(?<![\w.])\d+(?:\.\d+)?\s*\\%")


def strip(tex: str) -> str:
    """Remove comments, code, computed values and markup arguments."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", tex, flags=re.S)
    tex = re.sub(r"\\(?:val|pct|ref|eqref|pageref|label|code|contract|figref|ct|input|"
                 r"ans|cmbfig)(?:\[[^\]]*\])?\{[^}]*\}", " ", tex)
    return re.sub(r"\\(?:begin|end|setlength|vspace)\{[^}]*\}(?:\{[^}]*\})*|"
                  r"p\{[^}]*\}|\[[\d.]+mm\]|arXiv:\S+", " ", tex)


def main() -> int:
    files = {f.stem: f.read_text(encoding="utf-8") for f in sorted(BOOK.glob("*.tex"))}
    for generated in ("values", "notation", "main"):
        files.pop(generated, None)
    chapters = {k: v for k, v in files.items() if re.match(r"ch\d\d", k)}
    everything = "\n".join(files.values())
    errors = []

    spec = (ROOT / "01_textbook_spec.md").read_text(encoding="utf-8")
    contracts = set(re.findall(r"\bS\d+\.\d\b", spec))
    tagged = set(re.findall(r"\\contract\{(S\d+\.\d)\}", "\n".join(chapters.values())))
    listed = set(re.findall(r"\\ct\{(S\d+\.\d)\}", files["appH_contracts"]))
    errors += [f"contract {c} not derived in the text" for c in sorted(contracts - tagged)]
    errors += [f"contract {c} not in appendix H" for c in sorted(contracts - listed)]

    labels = re.findall(r"\\label\{([^#}]+)\}", everything)
    errors += [f"duplicate label {x}" for x in {x for x in labels if labels.count(x) > 1}]
    labels = set(labels) | {f"contract:{c}" for c in tagged}
    refs = set(re.findall(r"\\(?:eq|page)?ref\{([^#}]+)\}", everything))
    errors += [f"undefined reference {r}" for r in sorted(refs - labels)]
    keys = {re.sub(r"[_.+]", "-", k) for k in json.loads(
        (ROOT / "figures" / "values.json").read_text(encoding="utf-8"))}
    used = set(re.findall(r"\\(?:val|pct)\{([^#}]+)\}", everything))
    errors += [f"unknown value {k}" for k in sorted(used - keys)]

    fig = re.compile(r"\\cmbfig(?:\[[^\]]*\])?\{(\w+)\}")
    placed = fig.findall(everything)
    made = set()
    for src in [*(ROOT / "notebooks" / "src").glob("NB*.py"),
                ROOT / "scripts" / "make_schematics.py"]:
        made |= set(re.findall(r"save\(\s*[\"'](\w+)[\"']", src.read_text(encoding="utf-8")))
    errors += [f"figure {n} placed twice" for n in {n for n in placed if placed.count(n) > 1}]
    errors += [f"figure {n} is not produced" for n in sorted(set(placed) - made)]
    errors += [f"figure {n} is not in the text" for n in sorted(made - set(placed) - UNUSED_OK)]
    errors += [f"\\figref{{{n}}} has no figure" for n in
               sorted(set(re.findall(r"\\figref\{(\w+)\}", everything)) - set(placed))]

    allowed = yaml.safe_load((BOOK / "literal_numbers.yaml").read_text(encoding="utf-8"))
    seen = set()
    for name, tex in files.items():
        if name in ("references", "appG_solutions") and name not in allowed:
            allowed[name] = {}
        ok = {str(k) for k in allowed.get("everywhere", {})} | {
            str(k) for k in allowed.get(name, {})}
        for m in NUMBER.finditer(strip(tex)):
            token = re.sub(r"\s", "", m.group()).replace("\\", "")
            seen.add((name, token))
            if token not in ok:
                context = strip(tex)[max(0, m.start() - 25):m.end() + 12].replace("\n", " ")
                errors.append(f"bare number {token} in {name}: ...{context}...")
    for name, items in allowed.items():
        for token in items or {}:
            if not any(t == str(token) and name in (n, "everywhere") for n, t in seen):
                errors.append(f"literal_numbers.yaml: {name}/{token} is no longer used")

    answers = files["appG_solutions"]
    for i, (name, tex) in enumerate(chapters.items(), start=1):
        if "この章の入力と出力" not in tex:
            errors.append(f"{name}: no input/output paragraph")
        if "まとめ" not in tex:
            errors.append(f"{name}: no summary")
        if not re.search(r"\\begin\{(intuition|numreality|advanced)\}", tex):
            errors.append(f"{name}: no box")
        for phrase in ("よく知られているように", "示せる", "容易に分かる", "明らかに"):
            if phrase in tex:
                errors.append(f"{name}: derivation gap phrase 「{phrase}」")
        body = tex.split("\\paragraph{演習}")[-1]
        n = body.count("\\item")
        if not 3 <= n <= 6:
            errors.append(f"{name}: {n} exercises")
        if len(re.findall(rf"\\ans\{{{i}-\d\}}", answers)) != n:
            errors.append(f"{name}: answers do not match its {n} exercises")
    for s in SLIDES:
        cap = re.search(rf"\\cmbfig(?:\[[^\]]*\])?\{{{s}\w*\}}(.*?)\n\n", everything, flags=re.S)
        if not cap or "Callin (2006) 系の標準計算" not in cap.group(1).replace("\n", ""):
            errors.append(f"{s}: slide reproduction not marked in the caption")

    for e in errors:
        print(e)
    print(f"{len(contracts)} contracts, {len(set(placed))} figures, {len(used)} computed "
          f"values, {len(seen)} literal numbers: {len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
