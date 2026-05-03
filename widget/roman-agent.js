/**
 * Roman Agent — embeddable chat widget
 *
 * Usage:
 *   <script>window.ROMAN_AGENT_URL = "https://your-api-host:8000";</script>
 *   <script src="roman-agent.js"></script>
 *
 * Defaults to http://localhost:8000 if ROMAN_AGENT_URL is not set.
 */
(function () {
  "use strict";

  const API_URL = (window.ROMAN_AGENT_URL || "http://localhost:8000").replace(/\/$/, "");

  // ── Styles ─────────────────────────────────────────────────────────────────
  const CSS = `
    #ra-launcher {
      position: fixed;
      bottom: 24px;
      right: 24px;
      width: 52px;
      height: 52px;
      border-radius: 50%;
      background: #7c3aed;
      border: none;
      cursor: pointer;
      box-shadow: 0 4px 16px rgba(124,58,237,0.45);
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 99998;
      transition: transform 0.2s ease, background 0.2s ease;
    }
    #ra-launcher:hover { background: #6d28d9; transform: scale(1.07); }
    #ra-launcher svg { width: 24px; height: 24px; fill: #fff; }

    #ra-window {
      position: fixed;
      bottom: 88px;
      right: 24px;
      width: 360px;
      max-height: 560px;
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 16px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.55);
      display: flex;
      flex-direction: column;
      z-index: 99999;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 14px;
      color: #f9fafb;
      overflow: hidden;
      opacity: 0;
      transform: translateY(12px) scale(0.97);
      pointer-events: none;
      transition: opacity 0.2s ease, transform 0.2s ease;
    }
    #ra-window.ra-open {
      opacity: 1;
      transform: translateY(0) scale(1);
      pointer-events: auto;
    }

    #ra-header {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 14px 16px;
      border-bottom: 1px solid #1f2937;
      background: #0f172a;
    }
    #ra-avatar {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      background: #7c3aed;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 13px;
      color: #fff;
      flex-shrink: 0;
    }
    #ra-header-text { flex: 1; }
    #ra-header-name { font-weight: 600; font-size: 14px; }
    #ra-header-status { font-size: 11px; color: #6b7280; margin-top: 1px; }
    #ra-close {
      background: none;
      border: none;
      cursor: pointer;
      color: #6b7280;
      padding: 4px;
      border-radius: 6px;
      line-height: 0;
      transition: color 0.15s;
    }
    #ra-close:hover { color: #f9fafb; }

    #ra-messages {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      scroll-behavior: smooth;
    }
    #ra-messages::-webkit-scrollbar { width: 4px; }
    #ra-messages::-webkit-scrollbar-track { background: transparent; }
    #ra-messages::-webkit-scrollbar-thumb { background: #374151; border-radius: 4px; }

    .ra-msg {
      max-width: 85%;
      line-height: 1.5;
      padding: 10px 13px;
      border-radius: 14px;
      word-break: break-word;
      white-space: pre-wrap;
    }
    .ra-msg-user {
      background: #7c3aed;
      color: #fff;
      align-self: flex-end;
      border-bottom-right-radius: 4px;
    }
    .ra-msg-assistant {
      background: #1f2937;
      color: #e5e7eb;
      align-self: flex-start;
      border-bottom-left-radius: 4px;
    }
    .ra-msg-typing {
      background: #1f2937;
      color: #6b7280;
      align-self: flex-start;
      border-bottom-left-radius: 4px;
      font-style: italic;
    }

    #ra-input-row {
      display: flex;
      align-items: flex-end;
      gap: 8px;
      padding: 12px 14px;
      border-top: 1px solid #1f2937;
      background: #0f172a;
    }
    #ra-input {
      flex: 1;
      background: #1f2937;
      border: 1px solid #374151;
      border-radius: 10px;
      padding: 9px 12px;
      color: #f9fafb;
      font-size: 14px;
      resize: none;
      min-height: 38px;
      max-height: 120px;
      outline: none;
      line-height: 1.4;
      font-family: inherit;
      transition: border-color 0.15s;
    }
    #ra-input::placeholder { color: #4b5563; }
    #ra-input:focus { border-color: #7c3aed; }
    #ra-send {
      width: 36px;
      height: 36px;
      background: #7c3aed;
      border: none;
      border-radius: 9px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      transition: background 0.15s;
    }
    #ra-send:hover { background: #6d28d9; }
    #ra-send:disabled { background: #374151; cursor: not-allowed; }
    #ra-send svg { width: 16px; height: 16px; fill: #fff; }

    #ra-footer {
      padding: 6px 16px 10px;
      text-align: center;
      font-size: 10px;
      color: #374151;
      background: #0f172a;
    }

    @media (max-width: 420px) {
      #ra-window { width: calc(100vw - 24px); right: 12px; bottom: 80px; }
      #ra-launcher { right: 16px; bottom: 16px; }
    }
  `;

  // ── HTML ───────────────────────────────────────────────────────────────────
  function buildUI() {
    const style = document.createElement("style");
    style.textContent = CSS;
    document.head.appendChild(style);

    // Launcher button
    const launcher = document.createElement("button");
    launcher.id = "ra-launcher";
    launcher.setAttribute("aria-label", "Chat with Roman's AI");
    launcher.innerHTML = `<svg viewBox="0 0 24 24"><path d="M20 2H4c-1.1 0-2 .9-2 2v18l4-4h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zm-2 12H6v-2h12v2zm0-3H6V9h12v2zm0-3H6V6h12v2z"/></svg>`;
    document.body.appendChild(launcher);

    // Chat window
    const win = document.createElement("div");
    win.id = "ra-window";
    win.setAttribute("role", "dialog");
    win.setAttribute("aria-label", "Chat with Roman's AI agent");
    win.innerHTML = `
      <div id="ra-header">
        <div id="ra-avatar">R</div>
        <div id="ra-header-text">
          <div id="ra-header-name">Roman's AI Agent</div>
          <div id="ra-header-status">Ask me anything about Roman</div>
        </div>
        <button id="ra-close" aria-label="Close chat">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
            <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/>
          </svg>
        </button>
      </div>
      <div id="ra-messages"></div>
      <div id="ra-input-row">
        <textarea id="ra-input" placeholder="Ask something about Roman…" rows="1"></textarea>
        <button id="ra-send" aria-label="Send">
          <svg viewBox="0 0 24 24"><path d="M2 21l21-9L2 3v7l15 2-15 2z"/></svg>
        </button>
      </div>
      <div id="ra-footer">Powered by roman-agent · roman-bytes on GitHub</div>
    `;
    document.body.appendChild(win);

    return { launcher, win };
  }

  // ── State ──────────────────────────────────────────────────────────────────
  let history = [];
  let isOpen = false;
  let isLoading = false;

  function appendMessage(role, content, isTyping = false) {
    const messages = document.getElementById("ra-messages");
    const el = document.createElement("div");
    el.className = isTyping ? "ra-msg ra-msg-typing" : `ra-msg ra-msg-${role}`;
    el.textContent = content;
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    return el;
  }

  function removeElement(el) {
    if (el && el.parentNode) el.parentNode.removeChild(el);
  }

  async function sendMessage(text) {
    if (!text.trim() || isLoading) return;

    isLoading = true;
    const sendBtn = document.getElementById("ra-send");
    const input = document.getElementById("ra-input");
    sendBtn.disabled = true;
    input.disabled = true;

    history.push({ role: "user", content: text });
    appendMessage("user", text);

    const typingEl = appendMessage("assistant", "Thinking…", true);

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history, max_tokens: 512 }),
      });

      if (!res.ok) {
        throw new Error(`API returned ${res.status}`);
      }

      const data = await res.json();
      const reply = data.message.content;
      history.push({ role: "assistant", content: reply });

      removeElement(typingEl);
      appendMessage("assistant", reply);
    } catch (err) {
      removeElement(typingEl);
      appendMessage("assistant", "Sorry, I couldn't reach the API right now. Make sure the server is running.");
      console.error("[roman-agent]", err);
    } finally {
      isLoading = false;
      sendBtn.disabled = false;
      input.disabled = false;
      input.focus();
    }
  }

  // ── Init ───────────────────────────────────────────────────────────────────
  function init() {
    const { launcher, win } = buildUI();

    // Open/close
    launcher.addEventListener("click", () => {
      isOpen = !isOpen;
      win.classList.toggle("ra-open", isOpen);
      if (isOpen) {
        if (history.length === 0) {
          appendMessage("assistant", "Hey! I'm Roman's AI agent. Ask me anything about his work, projects, or how to get in touch.");
        }
        document.getElementById("ra-input").focus();
      }
    });

    document.getElementById("ra-close").addEventListener("click", () => {
      isOpen = false;
      win.classList.remove("ra-open");
    });

    // Send on button click
    document.getElementById("ra-send").addEventListener("click", () => {
      const input = document.getElementById("ra-input");
      const text = input.value.trim();
      if (text) { input.value = ""; autoResize(input); sendMessage(text); }
    });

    // Send on Enter (Shift+Enter = newline)
    document.getElementById("ra-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const input = e.target;
        const text = input.value.trim();
        if (text) { input.value = ""; autoResize(input); sendMessage(text); }
      }
    });

    // Auto-grow textarea
    document.getElementById("ra-input").addEventListener("input", (e) => autoResize(e.target));
  }

  function autoResize(el) {
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 120) + "px";
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
