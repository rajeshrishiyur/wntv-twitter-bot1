/* Shared dashboard utilities */

const REFRESH_MS = (window.DASHBOARD_REFRESH_SECONDS || 5) * 1000;

function fmtMoney(n) {
  if (n == null || isNaN(n)) return "—";
  const sign = n >= 0 ? "" : "-";
  return sign + "$" + Math.abs(n).toFixed(2);
}

function fmtPrice(n) {
  if (n == null || isNaN(n)) return "—";
  return Number(n).toFixed(4);
}

function fmtTime(ts) {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString();
}

/* Render a market with its human-readable title above the raw ticker.
   "Will Andrey Rublev win the Buse vs Rublev: Round Of 128 match?"
   ─────────────────────────────────────────────────────────────────
   KXATPMATCH-26MAY24BUSRUB-RUB
*/
function fmtMarket(ticker, title) {
  if (!ticker) return "—";
  if (!title) return `<code class="ticker-code">${ticker}</code>`;
  // Shorten verbose Kalshi titles: "Will X win the A vs B: Round Of N match?"
  // → "X · A vs B (R128)"
  const m = title.match(/^Will (.+?) win the (.+?): (Round Of (\d+)|.+?) match\?$/);
  let short = title;
  if (m) {
    const winner = m[1];
    const matchup = m[2];
    const round = m[4] ? `R${m[4]}` : (m[3] || "").replace(/^Round Of /, "R");
    short = `${winner} · ${matchup}${round ? ` (${round})` : ""}`;
  }
  return `<div class="market-cell">
    <div class="market-title" title="${title.replace(/"/g, '&quot;')}">${short}</div>
    <code class="ticker-code">${ticker}</code>
  </div>`;
}

function fmtDuration(seconds) {
  if (!seconds) return "—";
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

function pnlClass(n) {
  if (n > 0) return "positive";
  if (n < 0) return "negative";
  return "";
}

function renderTable(tbody, rowsHtml, emptyMsg, colspan) {
  if (!rowsHtml) {
    tbody.innerHTML = `<tr><td colspan="${colspan}" class="empty">${emptyMsg}</td></tr>`;
    return;
  }
  tbody.innerHTML = rowsHtml;
}

function updateModeBadge(el, mode) {
  if (!el) return;
  el.textContent = mode || "unknown";
  el.className = "mode-badge " + (mode || "unknown");
}

async function apiPost(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || data.message || resp.statusText);
  return data;
}

async function apiGet(url) {
  const resp = await fetch(url);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || data.message || resp.statusText);
  return data;
}

function showToast(containerId, message, type) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.className = "alert alert-" + (type || "info");
  el.textContent = message;
  el.style.display = "block";
  setTimeout(() => { el.style.display = "none"; }, 5000);
}

function initModeToggle(containerId, onChanged) {
  const container = document.getElementById(containerId);
  if (!container) return;

  container.querySelectorAll("button[data-mode]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode;
      if (mode === "live") {
        document.getElementById("live-modal")?.classList.add("open");
        return;
      }
      try {
        await apiPost("/api/mode", { mode, confirm_live: false });
        if (onChanged) onChanged(mode);
        showToast("toast", `Mode switched to ${mode.toUpperCase()}`, "success");
      } catch (err) {
        showToast("toast", err.message, "error");
      }
    });
  });

  document.getElementById("live-confirm")?.addEventListener("click", async () => {
    try {
      await apiPost("/api/mode", { mode: "live", confirm_live: true });
      document.getElementById("live-modal")?.classList.remove("open");
      if (onChanged) onChanged("live");
      showToast("toast", "LIVE mode enabled — real orders may be placed", "warn");
    } catch (err) {
      showToast("toast", err.message, "error");
    }
  });

  document.getElementById("live-cancel")?.addEventListener("click", () => {
    document.getElementById("live-modal")?.classList.remove("open");
  });
}

function syncModeToggle(mode) {
  document.querySelectorAll(".mode-toggle button[data-mode]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  document.querySelectorAll(".mode-badge").forEach(el => updateModeBadge(el, mode));
}

function initSidebarStatus() {
  async function refreshStatus() {
    try {
      const data = await apiGet("/api/bot/status");
      const dot = document.getElementById("sidebar-bot-dot");
      const label = document.getElementById("sidebar-bot-label");
      if (dot) {
        dot.className = "status-dot " + (data.running ? "running" : "stopped");
      }
      if (label) {
        label.textContent = data.running ? "Bot running" : "Bot stopped";
      }
      syncModeToggle(data.mode);
    } catch (_) {}
  }
  refreshStatus();
  setInterval(refreshStatus, REFRESH_MS);
}

document.addEventListener("DOMContentLoaded", () => {
  initSidebarStatus();
  initModeToggle("mode-toggle", syncModeToggle);
});
