// Kiosk quit keys for DX AI Studio, in every frame of the studio pages (embedded tools too):
//   ESC  quits at once
//   Q    quits, except while typing (text fields, editors, IME composition) or with Ctrl/Alt/Meta
(() => {
  const TEXT_INPUTS = new Set(["text", "search", "email", "url", "tel", "password", "number", ""]);

  function deepActiveElement() {
    let el = document.activeElement;
    while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
    return el;
  }

  function isTyping(e) {
    if (e.isComposing || e.keyCode === 229) return true;
    const path = e.composedPath ? e.composedPath() : [];
    const candidates = [path[0], e.target, deepActiveElement()];
    for (const el of candidates) {
      if (!el || el.nodeType !== 1) continue;
      const tag = el.tagName;
      if (tag === "TEXTAREA" || tag === "SELECT") return true;
      if (tag === "INPUT" && TEXT_INPUTS.has((el.getAttribute("type") || "").toLowerCase())) return true;
      if (el.isContentEditable) return true;
    }
    return false;
  }

  let sent = false;
  function quit() {
    if (sent) return;
    sent = true;
    try {
      chrome.runtime.sendMessage({ type: "quit" });
    } catch (_) {
      sent = false;  // the extension was reloaded; the next key tries again
    }
  }

  window.addEventListener("keydown", (e) => {
    if (e.repeat) return;
    if (e.key === "Escape") {
      quit();
      return;
    }
    // e.code, not e.key: with the Korean IME on, the Q key reports "ㅂ"
    if (e.code === "KeyQ" && !e.ctrlKey && !e.altKey && !e.metaKey && !isTyping(e)) quit();
  }, true);
})();
