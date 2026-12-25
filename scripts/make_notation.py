#!/usr/bin/env python3
"""Generate the notation table ``textbook/notation.tex`` from ``notation.yaml``.

Fails if a symbol of the registry is never used in the chapters or if its
defining label does not exist (``04`` §5 B).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

BOOK = Path(__file__).resolve().parent.parent / "textbook"
GENERATED = {"notation.tex", "values.tex"}

HEAD = r"""% AUTO-GENERATED from textbook/notation.yaml by scripts/make_notation.py.
\noindent
添字 0 は今日、$*$ は最終散乱の時刻の値を表す。$'$ は $x=\ln a$ による微分、$\dot{}$ は共形時間 $\eta$ による微分である
（第\ref{ch:background}・\ref{ch:thermal}章の $\dot a,\dot\rho$ だけは宇宙時間 $t$ による微分）。Fourier 変換は $\e^{+\iu\vk\cdot\vx}$。
\begingroup
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{longtable}{l>{\raggedright\arraybackslash}p{0.33\linewidth}lll}
\toprule
記号 & 意味 & 単位 & コード & 定義 \\
\midrule
\endhead
\bottomrule
\endfoot
"""


def main() -> int:
    groups = yaml.safe_load((BOOK / "notation.yaml").read_text(encoding="utf-8"))
    text = "\n".join(f.read_text(encoding="utf-8") for f in sorted(BOOK.glob("*.tex"))
                     if f.name not in GENERATED | {"main.tex"})
    labels = set(re.findall(r"\\label\{(.+?)\}", text))
    errors, rows = [], []
    for g in groups:
        rows.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{g['group']}}}}} \\")
        for it in g["items"]:
            if it.get("find", it["tex"]) not in text:
                errors.append(f"symbol not used in the text: {it['tex']}")
            if it["ref"] not in labels:
                errors.append(f"unknown label: {it['ref']}")
            kind = r"\eqref" if it["ref"].startswith("eq:") else r"\S\ref"
            code = r"\code{%s}" % it["code"] if it["code"] else "--"
            rows.append(rf"${it['tex']}$ & {it['mean']} & {it['unit']} & {code} "
                        rf"& {kind}{{{it['ref']}}} \\")
    (BOOK / "notation.tex").write_text(
        HEAD + "\n".join(rows) + "\n\\end{longtable}\n\\endgroup\n", encoding="utf-8")
    for e in errors:
        print(e, file=sys.stderr)
    print(f"wrote textbook/notation.tex ({sum(len(g['items']) for g in groups)} symbols)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
