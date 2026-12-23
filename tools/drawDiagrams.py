#!/usr/bin/env python3
"""Draw the README's diagrams (PNG) from the Mermaid text in .github/workflows/docs/diagrams.md.

Needs Playwright with Chromium (pip install playwright; playwright install chromium) and a connection:
Mermaid comes from the same address as on the website.
"""
import argparse
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "docs"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs"
PAGE = f"""<body style="margin:0;background:white"><div id="out" style="display:inline-block;padding:16px"></div>
<script type="module">
import mermaid from '{MERMAID}';
mermaid.initialize({{ startOnLoad: false, theme: 'default', flowchart: {{ useMaxWidth: false, htmlLabels: true, curve: 'basis' }} }});
window.draw = async text => {{
  document.getElementById('out').innerHTML = (await mermaid.render('d', text)).svg;
  // Titles of groups go to the left corner, where no arrow crosses them
  for (const group of document.querySelectorAll('.cluster')) {{
    const box = group.querySelector('rect'), title = group.querySelector('.cluster-label');
    title.setAttribute('transform', `translate(${{box.x.baseVal.value + 8}}, ${{box.y.baseVal.value + 4}})`);
  }}
}};
</script>"""


def main():
    parser = argparse.ArgumentParser(description="Draw the README's diagrams from diagrams.md")
    parser.add_argument("--browser", help="Chromium or Chrome to use instead of Playwright's own")
    args = parser.parse_args()
    text = (DOCS / "diagrams.md").read_text(encoding="utf-8")
    found = re.findall(r"<!-- image: (\w+) -->\n```mermaid\n(.*?)```", text, re.S)
    if len(found) != text.count("```mermaid"):
        sys.exit("Error: each diagram needs a line <!-- image: name --> right above it")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser)
        page = browser.new_page(device_scale_factor=2, viewport={"width": 1800, "height": 1200})
        page.set_content(PAGE)
        page.wait_for_function("() => !!window.draw")
        for name, source in found:
            page.evaluate("text => window.draw(text)", source)
            page.locator("#out").screenshot(path=DOCS / "diagrams" / f"{name}.png")
            print(name)
        browser.close()


if __name__ == "__main__":
    main()
