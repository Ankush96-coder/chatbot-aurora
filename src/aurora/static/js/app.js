/* Aurora chat UI controller. Vanilla JS, no build step. All model/user text is
 * rendered through AuroraMarkdown (escape-first) or textContent - never raw HTML. */
(function () {
  "use strict";

  var MD = window.AuroraMarkdown;
  var $ = function (id) { return document.getElementById(id); };
  var els = {
    app: $("app"), sidebar: $("sidebar"), scrim: $("scrim"), list: $("conv-list"), messages: $("messages"),
    welcome: $("welcome"), welcomeText: $("welcome-text"), suggestions: $("suggestions"), title: $("conv-title"),
    input: $("input"), form: $("composer"), send: $("send-btn"), stop: $("stop-btn"), status: $("status-line"),
    count: $("char-count"), toast: $("toast"), settings: $("settings-dialog"), apiKey: $("api-key-input"),
    exportBtn: $("export-btn"), demo: $("demo-badge"), brandName: $("brand-name"), brandSub: $("brand-sub"),
  };

  var ICONS = {
    up: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 10v11H4V10h3zm0 0l4-8a3 3 0 0 1 3 3v4h5.5a2 2 0 0 1 2 2.3l-1.4 8A2 2 0 0 1 18.1 21H7"/></svg>',
    down: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M17 14V3h3v11h-3zm0 0l-4 8a3 3 0 0 1-3-3v-4H4.5a2 2 0 0 1-2-2.3l1.4-8A2 2 0 0 1 5.9 3H17"/></svg>',
    copy: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
    trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>',
  };
  var TOOL_LABELS = { search_knowledge_base: "Searching help center", get_current_time: "Checking the time" };
  var TOOL_DONE = { search_knowledge_base: "Searched help center", get_current_time: "Checked the time" };

  // ---------------------------------------------------------------- storage (best-effort)
  function store(key, val) {
    try {
      if (val === undefined) return localStorage.getItem(key);
      if (val === null) localStorage.removeItem(key); else localStorage.setItem(key, val);
    } catch (e) { /* private mode etc. */ }
    return null;
  }
  function newId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID().replace(/-/g, "");
    var a = new Uint8Array(16); crypto.getRandomValues(a);
    return Array.prototype.map.call(a, function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
  }
  var clientId = store("aurora.clientId");
  if (!clientId || !/^[A-Za-z0-9_-]{8,64}$/.test(clientId)) { clientId = newId(); store("aurora.clientId", clientId); }

  var state = {
    config: null, conversations: [], currentId: null, streaming: false, controller: null, maxChars: 8000,
  };

  // ---------------------------------------------------------------- API helpers
  function headers(json) {
    var h = { "X-Client-Id": clientId };
    if (json) h["Content-Type"] = "application/json";
    var key = store("aurora.apiKey");
    if (key) h["X-API-Key"] = key;
    return h;
  }
  function api(path, opts) {
    opts = opts || {};
    return fetch(path, {
      method: opts.method || "GET", headers: headers(!!opts.body),
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    }).then(function (res) {
      if (res.status === 204) return null;
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok) throw apiError(res, data);
        return data;
      });
    });
  }
  function apiError(res, data) {
    var err = new Error((data && data.message) || ("Request failed (" + res.status + ")"));
    err.status = res.status; err.code = data && data.error;
    err.retryAfter = res.headers.get("Retry-After");
    return err;
  }
  function handleError(err) {
    if (err && err.name === "AbortError") return;
    if (err && err.status === 401) { toast("This server needs an API key. Add it in Settings."); openSettings(); return; }
    if (err && err.status === 429) { toast((err.message || "Too many requests.") + (err.retryAfter ? " Try again in " + err.retryAfter + "s." : "")); return; }
    toast((err && err.message) || "Something went wrong.");
  }

  // ---------------------------------------------------------------- UI helpers
  var toastTimer;
  function toast(msg) {
    els.toast.textContent = msg; els.toast.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { els.toast.hidden = true; }, 4500);
  }
  function setStatus(text) { els.status.textContent = text || ""; }
  function scrollToBottom(force) {
    var m = els.messages;
    if (force || m.scrollHeight - m.scrollTop - m.clientHeight < 160) m.scrollTop = m.scrollHeight;
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function setTitle(t) { els.title.textContent = t || "New chat"; document.title = (t ? t + " - " : "") + (state.config ? state.config.name : "Aurora"); }

  // ---------------------------------------------------------------- theme
  function currentTheme() {
    var t = document.documentElement.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  $("theme-toggle").addEventListener("click", function () {
    var next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    store("aurora.theme", next);
  });

  // ---------------------------------------------------------------- sidebar
  function openSidebar(open) {
    els.app.classList.toggle("sidebar-open", open);
    els.scrim.hidden = !open;
  }
  $("open-sidebar").addEventListener("click", function () { openSidebar(true); });
  $("close-sidebar").addEventListener("click", function () { openSidebar(false); });
  els.scrim.addEventListener("click", function () { openSidebar(false); });

  function groupLabel(ts) {
    var d = new Date(ts * 1000), now = new Date();
    var day = 86400000, start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    if (d.getTime() >= start) return "Today";
    if (d.getTime() >= start - day) return "Yesterday";
    if (d.getTime() >= start - 7 * day) return "Previous 7 days";
    return "Older";
  }
  function renderSidebar() {
    els.list.textContent = "";
    if (!state.conversations.length) { els.list.appendChild(el("div", "conv-empty", "No conversations yet.")); return; }
    var lastGroup = null;
    state.conversations.forEach(function (c) {
      var g = groupLabel(c.updated_at);
      if (g !== lastGroup) { els.list.appendChild(el("div", "conv-group", g)); lastGroup = g; }
      var item = el("div", "conv-item" + (c.id === state.currentId ? " active" : ""));
      var link = el("button", "conv-link", c.title);
      link.type = "button"; link.title = c.title;
      link.addEventListener("click", function () { openConversation(c.id); openSidebar(false); });
      var del = el("button", "conv-del");
      del.type = "button"; del.setAttribute("aria-label", "Delete conversation " + c.title); del.innerHTML = ICONS.trash;
      del.addEventListener("click", function (e) { e.stopPropagation(); deleteConversation(c); });
      item.appendChild(link); item.appendChild(del);
      els.list.appendChild(item);
    });
  }
  function loadConversations() {
    return api("/api/conversations").then(function (d) { state.conversations = d.conversations; renderSidebar(); }).catch(handleError);
  }
  function deleteConversation(c) {
    if (!window.confirm('Delete "' + c.title + '"? This cannot be undone.')) return;
    api("/api/conversations/" + c.id, { method: "DELETE" }).then(function () {
      state.conversations = state.conversations.filter(function (x) { return x.id !== c.id; });
      if (state.currentId === c.id) newChat(); else renderSidebar();
    }).catch(handleError);
  }

  // ---------------------------------------------------------------- messages
  function clearMessages() {
    Array.prototype.slice.call(els.messages.children).forEach(function (n) { if (n !== els.welcome) n.remove(); });
  }
  function showWelcome(show) { els.welcome.hidden = !show; }

  function addUserMessage(text) {
    showWelcome(false);
    var row = el("div", "msg user");
    var av = el("div", "avatar user", "You");
    av.setAttribute("aria-hidden", "true"); av.textContent = "Y";
    var col = el("div", "msg-col");
    col.appendChild(el("div", "bubble", text));
    row.appendChild(av); row.appendChild(col);
    els.messages.appendChild(row);
    scrollToBottom(true);
  }

  function BotMessage() {
    showWelcome(false);
    this.text = "";
    this.messageId = null;
    this.row = el("div", "msg bot");
    var av = el("div", "avatar bot", "A");
    av.setAttribute("aria-hidden", "true");
    this.col = el("div", "msg-col");
    this.chips = el("div", "tool-chips");
    this.bubble = el("div", "bubble");
    this.bubble.innerHTML = '<span class="typing" aria-label="Aurora is typing"><span></span><span></span><span></span></span>';
    this.col.appendChild(this.chips); this.col.appendChild(this.bubble);
    this.row.appendChild(av); this.row.appendChild(this.col);
    els.messages.appendChild(this.row);
    this._raf = 0;
    this._chipMap = {};
    scrollToBottom(true);
  }
  BotMessage.prototype.append = function (t) {
    this.text += t;
    var self = this;
    if (!this._raf) {
      this._raf = requestAnimationFrame(function () { self._raf = 0; self.render(true); });
    }
  };
  BotMessage.prototype.render = function (streaming) {
    this.bubble.innerHTML = MD.render(this.text) + (streaming ? '<span class="cursor" aria-hidden="true"></span>' : "");
    if (!this.text && streaming) this.bubble.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
    scrollToBottom(false);
  };
  BotMessage.prototype.tool = function (name, status) {
    var chip = this._chipMap[name];
    if (!chip) { chip = el("span", "chip"); this._chipMap[name] = chip; this.chips.appendChild(chip); }
    chip.className = "chip " + (status === "done" ? "" : status === "error" ? "error" : "running");
    chip.textContent = status === "done" ? (TOOL_DONE[name] || name) : status === "error" ? "Lookup failed" : (TOOL_LABELS[name] || name) + "...";
  };
  BotMessage.prototype.finish = function (messageId, feedback) {
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = 0; }
    this.render(false);
    if (messageId) { this.messageId = messageId; this.addActions(feedback); }
  };
  BotMessage.prototype.addActions = function (feedback) {
    var self = this;
    var bar = el("div", "msg-actions");
    function btn(icon, label, onClick) {
      var b = el("button"); b.type = "button"; b.innerHTML = ICONS[icon];
      b.setAttribute("aria-label", label); b.title = label;
      b.addEventListener("click", onClick); bar.appendChild(b); return b;
    }
    btn("copy", "Copy reply", function () {
      if (navigator.clipboard) navigator.clipboard.writeText(self.text).then(function () { toast("Copied to clipboard"); });
    });
    var up = btn("up", "Good response", function () { rate("up"); });
    var down = btn("down", "Bad response", function () { rate("down"); });
    function mark(r) { up.classList.toggle("on", r === "up"); down.classList.toggle("on", r === "down"); up.setAttribute("aria-pressed", r === "up"); down.setAttribute("aria-pressed", r === "down"); }
    function rate(r) {
      api("/api/messages/" + self.messageId + "/feedback", { method: "POST", body: { rating: r } })
        .then(function () { mark(r); toast("Thanks for the feedback!"); }).catch(handleError);
    }
    mark(feedback);
    this.col.appendChild(bar);
  };
  BotMessage.prototype.fail = function (message, opts) {
    opts = opts || {};
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = 0; }
    if (opts.declined && this.text) { this.render(false); this.bubble.classList.add("declined"); }
    else if (!this.text) this.row.remove(); else this.render(false);
    addNotice(message, opts.retryText);
  };

  function addNotice(text, retryText) {
    var n = el("div", "notice");
    var pill = el("span", "pill", text);
    n.appendChild(pill);
    if (retryText) {
      var b = el("button", null, "Retry"); b.type = "button";
      b.addEventListener("click", function () { n.remove(); sendMessage(retryText); });
      pill.appendChild(b);
    }
    els.messages.appendChild(n);
    scrollToBottom(true);
  }

  function renderHistory(messages) {
    clearMessages();
    showWelcome(!messages.length);
    messages.forEach(function (m) {
      if (m.role === "user") addUserMessage(m.text);
      else if (m.role === "assistant") {
        var b = new BotMessage();
        b.text = m.text;
        (m.tools || []).forEach(function (t) { b.tool(t, "done"); });
        b.finish(m.id, m.feedback);
      } else addNotice(m.text);
    });
    scrollToBottom(true);
  }

  function openConversation(id) {
    if (state.streaming) stopStreaming();
    return api("/api/conversations/" + id).then(function (c) {
      state.currentId = c.id;
      setTitle(c.title);
      els.exportBtn.hidden = false;
      renderHistory(c.messages);
      renderSidebar();
      els.input.focus();
    }).catch(function (e) {
      if (e.status === 404) { newChat(); toast("That conversation no longer exists."); } else handleError(e);
    });
  }

  function newChat() {
    if (state.streaming) stopStreaming();
    state.currentId = null;
    setTitle(null);
    els.exportBtn.hidden = true;
    clearMessages();
    showWelcome(true);
    renderSidebar();
    els.input.focus();
  }
  $("new-chat").addEventListener("click", function () { newChat(); openSidebar(false); });

  // ---------------------------------------------------------------- SSE over fetch
  function parseSSE(buffer, onEvent) {
    buffer = buffer.replace(/\r\n/g, "\n");
    var parts = buffer.split("\n\n");
    var rest = parts.pop();
    parts.forEach(function (chunk) {
      var event = "message", data = [];
      chunk.split("\n").forEach(function (line) {
        if (line.indexOf("event:") === 0) event = line.slice(6).trim();
        else if (line.indexOf("data:") === 0) data.push(line.slice(5).replace(/^ /, ""));
      });
      if (!data.length) return; // comment / ping
      var payload;
      try { payload = JSON.parse(data.join("\n")); } catch (e) { return; }
      onEvent(event, payload);
    });
    return rest;
  }

  function ensureConversation() {
    if (state.currentId) return Promise.resolve(state.currentId);
    return api("/api/conversations", { method: "POST", body: {} }).then(function (c) {
      state.currentId = c.id;
      state.conversations.unshift(c);
      els.exportBtn.hidden = false;
      renderSidebar();
      return c.id;
    });
  }

  function setStreaming(on) {
    state.streaming = on;
    els.send.hidden = on; els.stop.hidden = !on;
    els.messages.setAttribute("aria-busy", on ? "true" : "false");
    updateComposer();
  }

  function stopStreaming() {
    if (state.controller) state.controller.abort();
  }
  els.stop.addEventListener("click", stopStreaming);

  function sendMessage(text) {
    text = (text || "").trim();
    if (!text || state.streaming) return;
    if (text.length > state.maxChars) { toast("Message is too long (max " + state.maxChars + " characters)."); return; }
    setStreaming(true);
    ensureConversation().then(function (cid) {
      addUserMessage(text);
      var bot = new BotMessage();
      var controller = new AbortController();
      state.controller = controller;
      var finished = false;
      setStatus("Aurora is thinking...");
      return fetch("/api/conversations/" + cid + "/messages", {
        method: "POST", headers: headers(true), body: JSON.stringify({ content: text }), signal: controller.signal,
      }).then(function (res) {
        if (!res.ok) return res.json().catch(function () { return {}; }).then(function (d) { throw apiError(res, d); });
        var reader = res.body.getReader();
        var decoder = new TextDecoder();
        var buf = "";
        function onEvent(name, d) {
          switch (name) {
            case "delta": setStatus(""); bot.append(d.text); break;
            case "tool": bot.tool(d.name, d.status); setStatus(d.status === "running" ? (TOOL_LABELS[d.name] || "Working") + "..." : ""); break;
            case "status": setStatus(d.message || ""); break;
            case "notice": if (d.code !== "fallback") addNotice(d.message); break;
            case "refusal": finished = true; bot.fail(d.message, { declined: true }); break;
            case "error": finished = true; bot.fail(d.message, { retryText: d.retryable ? text : null }); break;
            case "done": finished = true; bot.finish(d.message_id, null); break;
            case "title":
              setTitle(d.title);
              state.conversations.forEach(function (c) { if (c.id === d.conversation_id) c.title = d.title; });
              renderSidebar();
              break;
          }
        }
        function pump() {
          return reader.read().then(function (r) {
            if (r.done) { parseSSE(buf + "\n\n", onEvent); return; }
            buf = parseSSE(buf + decoder.decode(r.value, { stream: true }), onEvent);
            return pump();
          });
        }
        return pump();
      }).then(function () {
        if (!finished) bot.fail("The connection closed before the reply finished.", { retryText: text });
      }).catch(function (err) {
        if (err && err.name === "AbortError") { bot.finish(null); if (!bot.text) bot.row.remove(); addNotice("Stopped."); return; }
        bot.fail((err && err.message) || "Network error.", { retryText: err && err.status === 401 ? null : text });
        if (err && (err.status === 401 || err.status === 429)) handleError(err);
      });
    }).catch(handleError).then(function () {
      state.controller = null;
      setStatus("");
      setStreaming(false);
      // bump the conversation to the top of the sidebar
      var idx = state.conversations.findIndex(function (c) { return c.id === state.currentId; });
      if (idx > 0) { var c = state.conversations.splice(idx, 1)[0]; state.conversations.unshift(c); }
      if (idx >= 0) { state.conversations[0].updated_at = Date.now() / 1000; renderSidebar(); }
    });
  }

  // ---------------------------------------------------------------- composer
  function autosize() { els.input.style.height = "auto"; els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px"; }
  function updateComposer() {
    var len = els.input.value.length;
    els.send.disabled = state.streaming || !els.input.value.trim() || len > state.maxChars;
    els.count.textContent = len > state.maxChars * 0.8 ? len + " / " + state.maxChars : "";
    els.count.classList.toggle("over", len > state.maxChars);
  }
  els.input.addEventListener("input", function () { autosize(); updateComposer(); store("aurora.draft", els.input.value); });
  els.input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.form.requestSubmit(); }
    if (e.key === "Escape" && state.streaming) stopStreaming();
  });
  els.form.addEventListener("submit", function (e) {
    e.preventDefault();
    var text = els.input.value;
    if (!text.trim() || state.streaming) return;
    els.input.value = ""; store("aurora.draft", null); autosize(); updateComposer();
    sendMessage(text);
  });

  // ---------------------------------------------------------------- export & settings
  els.exportBtn.addEventListener("click", function () {
    if (!state.currentId) return;
    fetch("/api/conversations/" + state.currentId + "/export?format=md", { headers: headers(false) })
      .then(function (res) { if (!res.ok) throw apiError(res, {}); return res.blob(); })
      .then(function (blob) {
        var a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = (els.title.textContent || "conversation").replace(/[^A-Za-z0-9_-]+/g, "-") + ".md";
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
      }).catch(handleError);
  });
  function openSettings() {
    els.apiKey.value = store("aurora.apiKey") || "";
    if (els.settings.showModal) els.settings.showModal();
  }
  $("open-settings").addEventListener("click", openSettings);
  $("settings-cancel").addEventListener("click", function () { els.settings.close(); });
  $("settings-form").addEventListener("submit", function () {
    var v = els.apiKey.value.trim();
    store("aurora.apiKey", v ? v : null);
    loadConversations();
  });

  // ---------------------------------------------------------------- boot
  function boot() {
    api("/api/config").then(function (cfg) {
      state.config = cfg;
      state.maxChars = cfg.max_input_chars || 8000;
      els.input.maxLength = state.maxChars;
      els.input.placeholder = "Message " + cfg.name + "...";
      els.brandName.textContent = cfg.name;
      els.brandSub.textContent = cfg.tagline || "Support assistant";
      els.demo.hidden = !cfg.demo;
      els.welcomeText.innerHTML = MD.render(cfg.greeting || "");
      els.suggestions.textContent = "";
      (cfg.suggestions || []).forEach(function (s) {
        var b = el("button", "suggestion", s); b.type = "button";
        b.addEventListener("click", function () { sendMessage(s); });
        els.suggestions.appendChild(b);
      });
      setTitle(null);
      if (cfg.auth_required && !store("aurora.apiKey")) openSettings();
    }).catch(handleError).then(loadConversations);
    var draft = store("aurora.draft");
    if (draft) { els.input.value = draft; autosize(); }
    updateComposer();
    els.input.focus();
  }
  boot();
})();
