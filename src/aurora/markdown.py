"""Tiny, safe Markdown -> HTML renderer (server-side twin of static/js/markdown.js).

Security model: *escape first*. All user/model text is HTML-escaped before any
markup is produced; the only tags ever emitted come from this module. Links are
allowed only for http(s), mailto and same-origin relative URLs, and always get
``rel="noopener noreferrer nofollow"``. Used for HTML conversation exports.
"""

from __future__ import annotations

import html
import re

_ESC = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}
_ESC_RE = re.compile(r"[&<>\"']")
_SLOT_RE = re.compile(r"\x00(\d+)\x00")
MAX_INPUT = 200_000
MAX_DEPTH = 4


def escape_html(s: str) -> str:
    return _ESC_RE.sub(lambda m: _ESC[m.group(0)], s)


def safe_url(url: str) -> str | None:
    u = url.strip()
    # Reject control chars / whitespace tricks such as "java\tscript:".
    if re.search(r"[\x00-\x20\x7f]", u):
        return None
    if re.match(r"^(https?:|mailto:)", u, re.I):
        return u
    if re.match(r"^(/(?!/)|#)", u):
        return u
    return None


def _emphasis(s: str) -> str:
    s = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w])__(?=\S)(.+?)(?<=\S)__(?![\w])", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])", r"<em>\1</em>", s)
    s = re.sub(r"(?<![\w])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w])", r"<em>\1</em>", s)
    s = re.sub(r"~~(?=\S)(.+?)(?<=\S)~~", r"<del>\1</del>", s)
    return s


def render_inline(text: str) -> str:
    text = text.replace("\x00", "")
    slots: list[str] = []

    def stash(h: str) -> str:
        slots.append(h)
        return f"\x00{len(slots) - 1}\x00"

    text = re.sub(r"`([^`\n]+)`", lambda m: stash(f"<code>{escape_html(m.group(1))}</code>"), text)

    def link(m: re.Match[str]) -> str:
        label, url = m.group(1), m.group(2)
        u = safe_url(url)
        if not u:
            return stash(escape_html(label))
        return stash(
            f'<a href="{escape_html(u)}" target="_blank" rel="noopener noreferrer nofollow">'
            f"{_emphasis(escape_html(label))}</a>"
        )

    text = re.sub(r"\[([^\]\n]{1,500})\]\(([^()\s]{1,2000})\)", link, text)
    text = re.sub(
        r"(^|[\s(])(https?://[^\s<>()\"']{1,2000})",
        lambda m: m.group(1) + stash(
            f'<a href="{escape_html(m.group(2))}" target="_blank" rel="noopener noreferrer nofollow">{escape_html(m.group(2))}</a>'
        ),
        text,
    )
    out = _emphasis(escape_html(text))
    return _SLOT_RE.sub(lambda m: slots[int(m.group(1))], out)


_FENCE = re.compile(r"^\s*```\s*([\w+#.-]*)\s*$")
_FENCE_END = re.compile(r"^\s*```\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_QUOTE = re.compile(r"^\s*>")
_UL = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL = re.compile(r"^\s*(\d{1,9})[.)]\s+(.*)$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _is_block_start(line: str, nxt: str | None) -> bool:
    return bool(
        _FENCE.match(line) or _HEADING.match(line) or _HR.match(line) or _QUOTE.match(line)
        or _UL.match(line) or _OL.match(line) or ("|" in line and nxt is not None and _TABLE_SEP.match(nxt))
    )


def render(md: str, _depth: int = 0) -> str:
    md = (md or "")[:MAX_INPUT].replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = md.split("\n")
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < n else None
        m = _FENCE.match(line)
        if m:
            buf = []
            i += 1
            while i < n and not _FENCE_END.match(lines[i]):
                buf.append(lines[i])
                i += 1
            i += 1
            lang = m.group(1)
            cls = f' class="language-{escape_html(lang)}"' if lang else ""
            code = "\n".join(buf)
            out.append(f"<pre><code{cls}>{escape_html(code)}</code></pre>")
            continue
        if not line.strip():
            i += 1
            continue
        m = _HEADING.match(line)
        if m:
            lvl = len(m.group(1))
            heading = re.sub(r"\s+#+\s*$", "", m.group(2))
            out.append(f"<h{lvl}>{render_inline(heading)}</h{lvl}>")
            i += 1
            continue
        if _HR.match(line):
            out.append("<hr>")
            i += 1
            continue
        if _QUOTE.match(line):
            q = []
            while i < n and _QUOTE.match(lines[i]):
                q.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            inner = render("\n".join(q), _depth + 1) if _depth < MAX_DEPTH else f"<p>{render_inline(' '.join(q))}</p>"
            out.append(f"<blockquote>{inner}</blockquote>")
            continue
        if "|" in line and nxt is not None and _TABLE_SEP.match(nxt):
            head = _split_row(line)
            i += 2
            body = []
            while i < n and "|" in lines[i] and lines[i].strip():
                body.append(_split_row(lines[i]))
                i += 1
            th = "".join(f"<th>{render_inline(c)}</th>" for c in head)
            trs = "".join("<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")
            continue
        if _UL.match(line) or _OL.match(line):
            ordered = bool(_OL.match(line))
            pat = _OL if ordered else _UL
            items: list[str] = []
            start = int(_OL.match(line).group(1)) if ordered else 1
            while i < n:
                mm = pat.match(lines[i])
                if mm:
                    items.append(mm.group(2) if ordered else mm.group(1))
                    i += 1
                elif items and lines[i].startswith(("  ", "\t")) and lines[i].strip():
                    items[-1] += " " + lines[i].strip()
                    i += 1
                else:
                    break
            tag = "ol" if ordered else "ul"
            start_attr = f' start="{start}"' if ordered and start != 1 else ""
            out.append(f"<{tag}{start_attr}>" + "".join(f"<li>{render_inline(it)}</li>" for it in items) + f"</{tag}>")
            continue
        para = [line]
        i += 1
        while i < n and lines[i].strip() and not _is_block_start(lines[i], lines[i + 1] if i + 1 < n else None):
            para.append(lines[i])
            i += 1
        out.append("<p>" + "<br>".join(render_inline(p) for p in para) + "</p>")
    return "".join(out)


def unescape(s: str) -> str:  # pragma: no cover - convenience for callers/tests
    return html.unescape(s)
