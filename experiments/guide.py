"""Build the offline guide from the same material as the GitHub documentation."""

from html import escape
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
CSS = """
:root{color-scheme:dark;--ground:#0a0a0a;--blue:#70adff;--bright:#aad2ff;--soft:#86a9d8;--line:#253a55}
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--blue);
  font:16px/1.65 "Courier New",Courier,"Liberation Mono",monospace;overflow-wrap:anywhere}
header,nav,footer{font-size:12px;letter-spacing:.13em;text-transform:uppercase}
header,footer{margin:20px 26px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px}
main{width:min(880px,calc(100% - 380px));margin:55px auto 110px}
nav{display:grid;position:fixed;right:26px;top:34%;gap:21px;text-align:right;font-size:11px}
a{color:var(--bright);text-underline-offset:4px;text-decoration-thickness:1px}
header a,nav a,footer a{text-decoration:none;color:var(--soft)}
a:hover,a:focus-visible{color:#c3e1ff;text-decoration:underline}
:focus-visible{outline:2px solid var(--bright);outline-offset:4px}
::selection{background:var(--bright);color:var(--ground)}
h1,h2,h3{font-weight:400;line-height:1.2;scroll-margin-top:30px}
h1,.chapter{font-size:clamp(29px,3.8vw,46px);letter-spacing:-.05em;margin:0 0 28px}
.chapter{border-top:1px solid var(--line);padding-top:55px;margin-top:100px}
h2{font-size:26px;letter-spacing:-.035em;margin:54px 0 18px}
h3{font-size:16px;margin:32px 0 15px;letter-spacing:.06em;text-transform:uppercase}
strong,h3{color:var(--bright)}
img{display:block;width:100%;margin:34px 0;cursor:zoom-in}
pre,code{font:inherit;color:var(--bright)}
pre,.scroll{overflow:auto;max-width:100%;margin:24px 0;font-size:14px}
pre{border-block:1px solid var(--line);padding:17px 0}
table{width:100%;border-collapse:collapse;line-height:1.45}
th,td{text-align:left;vertical-align:top;padding:12px 18px 12px 0;border-bottom:1px solid var(--line)}
th{color:var(--bright);font-weight:400}
th:first-child,td:first-child{width:27%}
li{margin:13px 0}
ol,ul{padding-left:26px}
footer{color:var(--soft);border-top:1px solid var(--line);padding-block:18px}
@media(max-width:1050px){
  header,footer{margin:18px}
  nav{position:static;display:flex;flex-wrap:wrap;gap:8px 18px;margin:25px 18px}
  main{width:min(880px,calc(100% - 36px));margin:38px auto 65px}
}
@media(max-width:660px){
  body{font-size:15px}
  header,footer,nav{letter-spacing:.06em;font-size:11px}
  h2{font-size:23px}
  table{min-width:500px}
  .scroll,pre{font-size:13px}
  img{margin:24px 0}
}
"""


def page(title, text, navigation):
    """Render trusted local Markdown, preserving relative links for offline use."""
    content = markdown.markdown(text, extensions=["fenced_code", "tables", "toc"])
    content = content.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace(
        "</table>", "</table></div>"
    )
    links = "\n".join(f'<a href="{escape(path)}">{escape(name)}</a>' for name, path in navigation)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} / Synthetic face retrieval</title>
<style>{CSS}</style>
</head>
<body id="top">
<header><a href="#top">DIP / {escape(title)}</a><a href="https://github.com/amiraghabozorgi/synthetic-face-retrieval">GitHub ↗</a></header>
<nav aria-label="Contents">{links}</nav>
<main>
{content}
</main>
<footer><span>Amir Mohammad Aghabozorgi</span><a href="#top">↑ Back to top</a></footer>
</body>
</html>
"""


def guide():
    overview = (ROOT / "README.md").read_text(encoding="utf-8").partition("\n")[2]
    protocol = (ROOT / "docs/protocol.md").read_text(encoding="utf-8").partition("\n")[2]
    overview = overview.replace("(docs/protocol.md#", "(#").replace(
        "(docs/protocol.md)", "(#protocol)"
    )
    overview = overview.replace("[Project guide](index.html) · ", "")
    protocol = protocol.replace("(../README.md#", "(#").replace("(../", "(")
    protocol = protocol.replace("(explorer.html)", "(docs/explorer.html)")
    chapter = '<h2 class="chapter" id="protocol">reproducing the benchmark.</h2>'
    text = f"# synthetic face retrieval.\n{overview}\n{chapter}\n{protocol}"
    return page(
        "Project guide",
        text,
        [
            ("Overview", "#top"),
            ("Results", "#held-out-results"),
            ("Quick start", "#quick-start"),
            ("Method", "#how-it-works"),
            ("Protocol", "#protocol"),
            ("Explorer ↗", "docs/explorer.html"),
            ("Paper ↗", "report/report.pdf"),
        ],
    )


if __name__ == "__main__":
    (ROOT / "index.html").write_text(guide(), encoding="utf-8")
