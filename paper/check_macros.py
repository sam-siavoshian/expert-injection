"""Lists every number macro used in the paper's text that has no value yet.

    python paper/check_macros.py        (exit status 1 if any is missing)

The text takes each run-derived number from ``generated/bridge_numbers.tex`` by name; a name without a value
prints as a bold n/a in the PDF.  This finds them without building the PDF.
"""
from __future__ import annotations

import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = {"cid": "sc", "cmean": "mean", "csd": "sd", "vq": "vq", "fact": "fact"}
TWO = {"cdiff": "diff", "cci": "ci", "vqdiff": "vqdiff", "vqci": "vqci"}


def defined() -> set[tuple[str, str]]:
    with open(os.path.join(HERE, "generated", "bridge_numbers.tex")) as f:
        return set(re.findall(r"\\csname br@(\w+)@\\detokenize\{(.*?)\}\\endcsname\{", f.read()))


def used(text: str) -> list[tuple[str, str]]:
    text = re.sub(r"(?<!\\)%.*", "", text)                       # comments are not typeset
    out = [(ONE[m], k) for m, k in re.findall(r"\\(cid|cmean|csd|vq|fact)\{([^{}]*)\}", text)]
    out += [(TWO[m], f"{a} - {b}") for m, a, b in re.findall(r"\\(cdiff|cci|vqdiff|vqci)\{([^{}]*)\}\{([^{}]*)\}", text)]
    out += [(f"obj{s}", k) for s, k in re.findall(r"\\obj\{(\w)\}\{([^{}]*)\}", text)]
    return out


def main() -> int:
    have, missing = defined(), 0
    for path in sorted(glob.glob(os.path.join(HERE, "sections", "*.tex")) + [os.path.join(HERE, "main.tex")]):
        with open(path) as f:
            for kind, key in dict.fromkeys(used(f.read())):
                if (kind, key) not in have:
                    print(f"{os.path.basename(path)}: {kind} {key}")
                    missing += 1
    print(f"{missing} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
