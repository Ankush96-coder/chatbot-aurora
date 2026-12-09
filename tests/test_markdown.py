"""XSS and rendering tests for the Markdown renderers.

The Python renderer is tested directly. The browser renderer (static/js/markdown.js)
is executed with Node.js when it is available, against the same attack corpus.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from aurora import markdown as md

JS = Path(__file__).resolve().parents[1] / "src" / "aurora" / "static" / "js" / "markdown.js"

ATTACKS = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "[click](javascript:alert(1))",
    "[click](JaVaScRiPt:alert(1))",
    "[click](java\tscript:alert(1))",
    "[x](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
    "[x](vbscript:msgbox(1))",
    "[x](//evil.example/path)",
    '[x](https://ok.example/"onmouseover="alert(1))',
    "<a href=\"javascript:alert(1)\">x</a>",
    "`<script>alert(1)</script>`",
    "```html\n<script>alert(1)</script>\n```",
    "```\"><script>alert(1)</script>\n```",
    "# <svg onload=alert(1)>",
    "> <iframe src=javascript:alert(1)>",
    "- <b onclick=alert(1)>x</b>",
    "| a | b |\n|---|---|\n| <script>x</script> | ok |",
    "**<img src=x onerror=alert(1)>**",
    "\x00<script>alert(1)</script>",
    "https://example.com/<script>",
    ">>>>>>>>>>>>>>>>>>>> deep <script>",
]

TAG_RE = re.compile(r"<\s*/?\s*([a-zA-Z0-9]+)([^>]*)>")
ALLOWED_TAGS = {"p", "br", "strong", "em", "del", "code", "pre", "a", "h1", "h2", "h3", "h4", "h5", "h6",
                "ul", "ol", "li", "blockquote", "hr", "table", "thead", "tbody", "tr", "th", "td", "div"}


def assert_safe(html: str) -> None:
    for m in TAG_RE.finditer(html):
        tag, attrs = m.group(1).lower(), m.group(2)
        assert tag in ALLOWED_TAGS, f"disallowed tag {tag!r} in {html!r}"
        for name, _ in re.findall(r'([a-zA-Z-]+)="([^"]*)"', attrs):
            assert not name.lower().startswith("on"), html
            assert name.lower() in {"href", "target", "rel", "class", "start"}, html
        for href in re.findall(r'href="([^"]*)"', attrs):
            assert re.match(r"^(https?:|mailto:|/[^/]|#)", href), f"unsafe href {href!r}"
    assert "javascript:" not in re.sub(r"&[a-z#0-9]+;", "", "".join(re.findall(r'href="([^"]*)"', html))).lower()


@pytest.mark.parametrize("payload", ATTACKS)
def test_python_renderer_neutralizes(payload):
    assert_safe(md.render(payload))


def test_python_renderer_features():
    out = md.render("# Title\n\nHello **bold** and *em* and `code` [link](https://a.example/?q=1&r=2)\n\n- one\n- two\n\n1. a\n2. b")
    assert "<h1>Title</h1>" in out
    assert "<strong>bold</strong>" in out and "<em>em</em>" in out and "<code>code</code>" in out
    assert '<a href="https://a.example/?q=1&amp;r=2" target="_blank" rel="noopener noreferrer nofollow">link</a>' in out
    assert "<ul><li>one</li><li>two</li></ul>" in out and "<ol><li>a</li><li>b</li></ol>" in out
    code = md.render("```python\nif a < b:\n    print('x')\n```")
    assert code == '<pre><code class="language-python">if a &lt; b:\n    print(&#39;x&#39;)</code></pre>'
    table = md.render("| A | B |\n| --- | --- |\n| 1 | 2 |")
    assert "<th>A</th>" in table and "<td>2</td>" in table
    assert md.render("") == ""
    assert md.render("snake_case_name stays") == "<p>snake_case_name stays</p>"


def test_safe_url_rules():
    assert md.safe_url("https://x.example") and md.safe_url("mailto:a@b.c") and md.safe_url("/help") and md.safe_url("#top")
    for bad in ["javascript:alert(1)", "//evil.example", "data:text/html,x", " java\nscript:x", "ftp://x"]:
        assert md.safe_url(bad) is None, bad


def test_large_input_is_bounded():
    out = md.render("a" * 300_000)
    assert len(out) < 210_000


node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_js_renderer_matches_safety_corpus():
    script = (
        "const md=require(process.argv[1]);"
        "const cases=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        "process.stdout.write(JSON.stringify(cases.map(c=>md.render(c))));"
    )
    proc = subprocess.run([node, "-e", script, str(JS)], input=json.dumps(ATTACKS + ["# Hi\n\n**b** [l](https://x.example)"]),
                          capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    outputs = json.loads(proc.stdout)
    for html in outputs:
        assert_safe(html)
    assert outputs[-1] == ('<h1>Hi</h1><p><strong>b</strong> <a href="https://x.example" target="_blank" '
                           'rel="noopener noreferrer nofollow">l</a></p>')


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_js_and_python_renderers_agree_on_common_markdown():
    samples = [
        "Hello **world**",
        "- a\n- b",
        "1. one\n2. two",
        "```js\nlet x = 1 < 2;\n```",
        "> quoted *text*",
        "Visit https://acme-cloud.example/help now",
        "`a<b>`",
    ]
    script = ("const md=require(process.argv[1]);const c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "process.stdout.write(JSON.stringify(c.map(x=>md.render(x))));")
    proc = subprocess.run([node, "-e", script, str(JS)], input=json.dumps(samples), capture_output=True,
                          text=True, timeout=30, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [md.render(s) for s in samples]
