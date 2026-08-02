#!/usr/bin/env bash
# Regenerate docs/DESIGN.pdf from docs/DESIGN.md.
#
# Pandoc alone cannot draw the Mermaid diagrams, so the markdown is converted to HTML with
# mermaid.js inlined, and headless Chrome renders the diagrams and prints the page. Chrome
# is used rather than a LaTeX path because it is the same renderer the diagrams are
# authored against, so the PDF and the GitHub web view agree.
#
# The page is served over a throwaway local HTTP server rather than opened as a file://
# URL. Chrome refuses ES module imports from file:// on CORS grounds, which silently leaves
# every diagram as raw text in the PDF.
#
# All build files stay in this directory so that docs/ holds only the two documents. The
# image paths in DESIGN.md are relative to docs/, so they are rewritten to server-absolute
# paths when the HTML is generated.
#
# Needs: pandoc, Google Chrome, and network access on the first run to fetch mermaid.
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
# The UMD bundle, deliberately not the ESM one. mermaid.esm.min.mjs lazy-imports its
# per-diagram code from ./chunks/, so fetching that single file leaves flowcharts silently
# unrendered. This build is self-contained.
MERMAID_URL="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"
SRC="$ROOT/docs/DESIGN.md"
OUT="$ROOT/docs/DESIGN.pdf"
PAGE=".build_page.html"
BODY=".build_body.html"
DOM=".build_dom.html"
trap 'rm -f "$PAGE" "$BODY" "$DOM"' EXIT

command -v pandoc >/dev/null || { echo "pandoc not found"; exit 1; }
[ -x "$CHROME" ] || { echo "Google Chrome not found at $CHROME"; exit 1; }
[ -f "$SRC" ] || { echo "not found: $SRC"; exit 1; }

# Cache the mermaid bundle next to this script so repeat builds work offline.
if [ ! -s mermaid.min.js ]; then
  echo "fetching mermaid..."
  curl -fsSL "$MERMAID_URL" -o mermaid.min.js
fi

# Fenced ```mermaid blocks become <pre class="mermaid"> so the library picks them up.
# Everything else is ordinary pandoc markdown.
python3 - "$SRC" "$BODY" <<'PY'
import html, re, subprocess, sys
src, out = sys.argv[1], sys.argv[2]
text = open(src).read()
blocks = []
def stash(m):
    blocks.append(m.group(1))
    return f"\n\nMERMAIDPLACEHOLDER{len(blocks) - 1}\n\n"
text = re.sub(r"```mermaid\n(.*?)```", stash, text, flags=re.S)
body = subprocess.run(
    ["pandoc", "-f", "gfm", "-t", "html", "--wrap=none"],
    input=text, text=True, capture_output=True, check=True).stdout
for i, b in enumerate(blocks):
    body = re.sub(rf"<p>MERMAIDPLACEHOLDER{i}</p>",
                  f'<pre class="mermaid">{html.escape(b)}</pre>', body)
# DESIGN.md sits in docs/, so its "../results/..." paths are relative to there. The page is
# served from tools/, so make them absolute against the server root instead.
body = body.replace('src="../', 'src="/').replace('href="../', 'href="/')
open(out, "w").write(body)
PY

cat > "$PAGE" <<HTML
<!doctype html><html><head><meta charset="utf-8"><title>Design and Evaluation</title>
<style>
  @page { size: A4; margin: 18mm 16mm; }
  body { font: 10.5pt/1.5 "Charter","Georgia",serif; color:#111; }
  code, pre { font-family: "SF Mono", Menlo, monospace; font-size: 9pt; }
  pre:not(.mermaid) { background:#f6f8fa; padding:10px; border-radius:4px;
                      white-space:pre-wrap; word-wrap:break-word; }
  pre.mermaid { background:none; text-align:center; page-break-inside:avoid; }
  h1 { font-size:20pt; border-bottom:2px solid #333; padding-bottom:6px; }
  h2 { font-size:15pt; margin-top:1.6em; border-bottom:1px solid #ccc; padding-bottom:3px;
       page-break-after:avoid; }
  h3 { font-size:12pt; margin-top:1.3em; page-break-after:avoid; }
  table { border-collapse:collapse; width:100%; font-size:9pt; margin:1em 0;
          page-break-inside:avoid; }
  th, td { border:1px solid #ccc; padding:4px 7px; text-align:left; vertical-align:top; }
  th { background:#f0f0f0; }
  img { max-width:100%; page-break-inside:avoid; }
  blockquote { color:#555; border-left:3px solid #ddd; margin-left:0; padding-left:12px; }
</style></head><body>
$(cat "$BODY")
<script src="mermaid.min.js"></script>
<script>
  mermaid.initialize({ startOnLoad: false, theme: 'neutral', flowchart: { useMaxWidth: true } });
  mermaid.run({ querySelector: 'pre.mermaid' });
</script></body></html>
HTML

PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$ROOT" >/dev/null 2>&1 &
SERVER=$!
trap 'rm -f "$PAGE" "$BODY" "$DOM"; kill $SERVER 2>/dev/null || true' EXIT

URL="http://127.0.0.1:$PORT/tools/$PAGE"
for _ in $(seq 1 50); do
  curl -fsS "$URL" -o /dev/null 2>/dev/null && break
  sleep 0.1
done

EXPECTED=$(grep -c '^```mermaid' "$SRC")

# Render once and inspect the resulting DOM. A diagram that fails to render leaves its
# source as text, which is easy to miss in a 22-page PDF, so this is checked before the
# PDF is written rather than after.
"$CHROME" --headless --disable-gpu --no-sandbox \
  --virtual-time-budget=30000 --dump-dom "$URL" > "$DOM" 2>/dev/null

RENDERED=$(grep -o 'data-processed="true"' "$DOM" | wc -l | tr -d ' ')
if [ "$RENDERED" -ne "$EXPECTED" ]; then
  echo "ERROR: $RENDERED of $EXPECTED mermaid diagrams rendered." >&2
  echo "The PDF was not written. Inspect $PWD/$DOM (kept for this reason)." >&2
  # Keep the rendered DOM for debugging, but still stop the server.
  trap 'rm -f "$PAGE" "$BODY"; kill $SERVER 2>/dev/null || true' EXIT
  exit 1
fi

"$CHROME" --headless --disable-gpu --no-sandbox \
  --virtual-time-budget=30000 \
  --print-to-pdf="$OUT" --no-pdf-header-footer \
  "$URL" >/dev/null 2>&1

echo "wrote $OUT  ($EXPECTED diagrams rendered)"
