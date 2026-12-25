#!/usr/bin/env bash
# Runs inside a training job (a small CPU instance): builds paper/main.pdf with TeX Live from the distribution's
# signed packages and leaves the PDF and the log in the saved directory.  For machines without a TeX installation.
set -euo pipefail

: "${WORK:?}" "${SAVED:?}"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended texlive-science texlive-bibtex-extra lmodern cm-super latexmk >/dev/null
cd "$WORK/paper"
status=0
latexmk -pdf -interaction=nonstopmode -halt-on-error "${MAIN:-main}.tex" > build.out 2>&1 || status=$?
tail -40 build.out
grep -n "Warning: Citation\|Warning: Reference\|Overfull \\\\hbox\|undefined" "${MAIN:-main}.log" | head -40 || true
mkdir -p "$SAVED/paper"
for f in "${MAIN:-main}.pdf" "${MAIN:-main}.log" build.out; do if [ -f "$f" ]; then cp "$f" "$SAVED/paper/"; fi; done
if [ -f "${MAIN:-main}.pdf" ] && command -v pdfinfo >/dev/null; then pdfinfo "${MAIN:-main}.pdf" | grep Pages; fi
exit "$status"
