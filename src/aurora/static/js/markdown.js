/*
 * AuroraMarkdown - a tiny, dependency-free, XSS-safe Markdown renderer.
 *
 * Security model: escape first. Every piece of input text is HTML-escaped
 * before markup is added; the only tags ever produced come from this file.
 * Links are allowed only for http(s), mailto and same-origin relative URLs and
 * always open with rel="noopener noreferrer nofollow".
 * Server-side twin: src/aurora/markdown.py (used for HTML exports).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.AuroraMarkdown = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var MAX_INPUT = 200000;
  var MAX_DEPTH = 4;
  var ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) { return ESC[c]; });
  }

  function safeUrl(url) {
    var u = String(url).trim();
    if (/[\u0000- \u007f]/.test(u)) return null;
    if (/^(https?:|mailto:)/i.test(u)) return u;
    if (/^(\/(?!\/)|#)/.test(u)) return u;
    return null;
  }

  function emphasis(s) {
    s = s.replace(/\*\*(?=\S)(.+?)(?<=\S)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(?<![\w])__(?=\S)(.+?)(?<=\S)__(?![\w])/g, "<strong>$1</strong>");
    s = s.replace(/(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])/g, "<em>$1</em>");
    s = s.replace(/(?<![\w])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w])/g, "<em>$1</em>");
    s = s.replace(/~~(?=\S)(.+?)(?<=\S)~~/g, "<del>$1</del>");
    return s;
  }

  function linkHtml(href, labelHtml) {
    return '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer nofollow">' + labelHtml + "</a>";
  }

  function renderInline(text) {
    text = String(text).replace(/\u0000/g, "");
    var slots = [];
    function stash(html) {
      slots.push(html);
      return "\u0000" + (slots.length - 1) + "\u0000";
    }
    text = text.replace(/`([^`\n]+)`/g, function (_, code) {
      return stash("<code>" + escapeHtml(code) + "</code>");
    });
    text = text.replace(/\[([^\]\n]{1,500})\]\(([^()\s]{1,2000})\)/g, function (_, label, url) {
      var u = safeUrl(url);
      if (!u) return stash(escapeHtml(label));
      return stash(linkHtml(u, emphasis(escapeHtml(label))));
    });
    text = text.replace(/(^|[\s(])(https?:\/\/[^\s<>()"']{1,2000})/g, function (_, pre, url) {
      return pre + stash(linkHtml(url, escapeHtml(url)));
    });
    var out = emphasis(escapeHtml(text));
    return out.replace(/\u0000(\d+)\u0000/g, function (_, i) { return slots[+i]; });
  }

  var FENCE = /^\s*```\s*([\w+#.-]*)\s*$/;
  var FENCE_END = /^\s*```\s*$/;
  var HEADING = /^(#{1,6})\s+(.*)$/;
  var HR = /^\s*([-*_])(\s*\1){2,}\s*$/;
  var QUOTE = /^\s*>/;
  var UL = /^\s*[-*+]\s+(.*)$/;
  var OL = /^\s*(\d{1,9})[.)]\s+(.*)$/;
  var TABLE_SEP = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/;

  function splitRow(line) {
    line = line.trim();
    if (line.charAt(0) === "|") line = line.slice(1);
    if (line.charAt(line.length - 1) === "|") line = line.slice(0, -1);
    return line.split("|").map(function (c) { return c.trim(); });
  }

  function isBlockStart(line, next) {
    return FENCE.test(line) || HEADING.test(line) || HR.test(line) || QUOTE.test(line) ||
      UL.test(line) || OL.test(line) || (line.indexOf("|") >= 0 && next != null && TABLE_SEP.test(next));
  }

  function render(md, depth) {
    depth = depth || 0;
    md = String(md == null ? "" : md).slice(0, MAX_INPUT).replace(/\r\n?/g, "\n").replace(/\u0000/g, "");
    var lines = md.split("\n");
    var out = [];
    var i = 0, n = lines.length, m;
    while (i < n) {
      var line = lines[i];
      var next = i + 1 < n ? lines[i + 1] : null;
      if ((m = FENCE.exec(line))) {
        var buf = [];
        i++;
        while (i < n && !FENCE_END.test(lines[i])) { buf.push(lines[i]); i++; }
        i++;
        var cls = m[1] ? ' class="language-' + escapeHtml(m[1]) + '"' : "";
        out.push("<pre><code" + cls + ">" + escapeHtml(buf.join("\n")) + "</code></pre>");
        continue;
      }
      if (!line.trim()) { i++; continue; }
      if ((m = HEADING.exec(line))) {
        var lvl = m[1].length;
        out.push("<h" + lvl + ">" + renderInline(m[2].replace(/\s+#+\s*$/, "")) + "</h" + lvl + ">");
        i++;
        continue;
      }
      if (HR.test(line)) { out.push("<hr>"); i++; continue; }
      if (QUOTE.test(line)) {
        var q = [];
        while (i < n && QUOTE.test(lines[i])) { q.push(lines[i].replace(/^\s*>\s?/, "")); i++; }
        var inner = depth < MAX_DEPTH ? render(q.join("\n"), depth + 1) : "<p>" + renderInline(q.join(" ")) + "</p>";
        out.push("<blockquote>" + inner + "</blockquote>");
        continue;
      }
      if (line.indexOf("|") >= 0 && next != null && TABLE_SEP.test(next)) {
        var head = splitRow(line);
        i += 2;
        var body = [];
        while (i < n && lines[i].indexOf("|") >= 0 && lines[i].trim()) { body.push(splitRow(lines[i])); i++; }
        var th = head.map(function (c) { return "<th>" + renderInline(c) + "</th>"; }).join("");
        var trs = body.map(function (r) {
          return "<tr>" + r.map(function (c) { return "<td>" + renderInline(c) + "</td>"; }).join("") + "</tr>";
        }).join("");
        out.push('<div class="table-wrap"><table><thead><tr>' + th + "</tr></thead><tbody>" + trs + "</tbody></table></div>");
        continue;
      }
      if (UL.test(line) || OL.test(line)) {
        var ordered = OL.test(line);
        var pat = ordered ? OL : UL;
        var items = [];
        var start = ordered ? parseInt(OL.exec(line)[1], 10) : 1;
        while (i < n) {
          var mm = pat.exec(lines[i]);
          if (mm) { items.push(ordered ? mm[2] : mm[1]); i++; }
          else if (items.length && /^(  |\t)/.test(lines[i]) && lines[i].trim()) { items[items.length - 1] += " " + lines[i].trim(); i++; }
          else break;
        }
        var tag = ordered ? "ol" : "ul";
        var startAttr = ordered && start !== 1 ? ' start="' + start + '"' : "";
        out.push("<" + tag + startAttr + ">" + items.map(function (it) { return "<li>" + renderInline(it) + "</li>"; }).join("") + "</" + tag + ">");
        continue;
      }
      var para = [line];
      i++;
      while (i < n && lines[i].trim() && !isBlockStart(lines[i], i + 1 < n ? lines[i + 1] : null)) { para.push(lines[i]); i++; }
      out.push("<p>" + para.map(renderInline).join("<br>") + "</p>");
    }
    return out.join("");
  }

  return { render: function (md) { return render(md, 0); }, renderInline: renderInline, escapeHtml: escapeHtml, safeUrl: safeUrl };
});
