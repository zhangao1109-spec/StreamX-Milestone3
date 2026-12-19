/* StreamX UI front-end. No external dependencies - works fully offline.
   Movie posters are generated locally from a deterministic hue per title,
   so there are no image assets to ship or fetch. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const FIGURES = [
    ["main_effect_nr.png", "Main effect: negative sampling ratio", false],
    ["main_effect_lr.png", "Main effect: learning rate", false],
    ["main_effect_bs.png", "Main effect: batch size", false],
    ["boxplot_nr.png", "NDCG@10 distribution by negative ratio", false],
    ["normal_prob_plot.png", "Residual normality (probability plot)", false],
    ["baseline_comparison.png", "Baselines vs NeuMF", false],
    ["fairness_breakdown.png", "Fairness breakdown by demographic group", false],
    ["interaction_plots.png", "Factor interaction plots", true],
  ];

  let overview = null;

  // ------------------------------------------------------------- helpers
  async function api(path) {
    const res = await fetch(path);
    if (!res.ok) {
      let msg = res.statusText;
      try {
        const body = await res.json();
        if (body.error) msg = body.error;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(el._t);
    el._t = setTimeout(() => { el.hidden = true; }, 3200);
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function stars(rating) {
    const full = Math.max(0, Math.min(5, Math.round(rating)));
    return "★".repeat(full) + "☆".repeat(5 - full);
  }

  /* Deterministic 32-bit hash so a title always gets the same poster. */
  function hash(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  /* Two-tone gradient built from the title hash. */
  function posterArt(title) {
    const h = hash(title);
    const hue = h % 360;
    const hue2 = (hue + 32 + ((h >> 8) % 46)) % 360;
    const sat = 58 + ((h >> 4) % 20);
    const lig = 38 + ((h >> 12) % 12);
    return `linear-gradient(148deg, hsl(${hue} ${sat}% ${lig}%) 0%, hsl(${hue2} ${sat + 8}% ${Math.max(14, lig - 20)}%) 100%)`;
  }

  /* Up to three initials, skipping articles and using the part before a colon
     so "Star Wars: Episode IV - A New Hope" becomes SW rather than SWE. */
  function initials(title) {
    const main = String(title).split(":")[0].replace(/\(.*?\)/g, "").trim();
    const words = main
      .replace(/^(the|a|an)\s+/i, "")
      .split(/[\s,\-./&']+/)
      .filter((w) => w.length > 1);
    if (!words.length) return main.slice(0, 2).toUpperCase() || "??";
    if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
    if (words.length === 2) return (words[0][0] + words[1][0]).toUpperCase();
    return (words[0][0] + words[1][0] + words[2][0]).toUpperCase();
  }

  function genreTags(genres, max) {
    const list = genres || [];
    const shown = max ? list.slice(0, max) : list;
    const extra = max && list.length > max ? list.length - max : 0;
    return shown.map((g) => `<span class="tag">${esc(g)}</span>`).join("") +
      (extra ? `<span class="tag">+${extra}</span>` : "");
  }

  function posterCard(m, opts) {
    opts = opts || {};
    const rank = opts.rank ? `<span class="rank">${opts.rank}</span>` : "";
    const chip = opts.score != null
      ? `<span class="score-chip">${opts.score.toFixed(3)}</span>` : "";
    const pop = m.popularity != null ? `${m.popularity.toLocaleString()} ratings` : "";
    const bucket = m.bucket ? `<span class="bucket ${esc(m.bucket)}">${esc(m.bucket)}</span>` : "";
    const right = opts.rating != null
      ? `<span class="stars">${stars(opts.rating)}</span>` : bucket;
    return `
      <article class="poster ${opts.clickable ? "clickable" : ""}"
               ${opts.clickable ? `data-item="${m.item_id}"` : ""}>
        <div class="poster-art" style="--poster-bg:${posterArt(m.title)}">
          ${rank}${chip}
          <span class="poster-initials">${esc(initials(m.title))}</span>
        </div>
        <div class="poster-body">
          <div class="poster-title" title="${esc(m.title)}">${esc(m.title)}</div>
          <div class="poster-tags">${genreTags(m.genres, 2)}</div>
          <div class="poster-foot"><span>${pop}</span>${right}</div>
        </div>
      </article>`;
  }

  // --------------------------------------------------------------- tabs
  function activateTab(name, updateHash) {
    if (!$(`tab-${name}`)) return;
    document.querySelectorAll(".tab").forEach((b) =>
      b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) =>
      p.classList.toggle("active", p.id === `tab-${name}`));
    if (updateHash !== false) {
      history.replaceState(null, "", `#${name}`);
    }
  }

  function initTabs() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
    window.addEventListener("hashchange", () => {
      activateTab(location.hash.replace("#", ""), false);
    });
    const initial = location.hash.replace("#", "");
    if (initial) activateTab(initial, false);
  }

  // --------------------------------------------------------- recommend
  async function loadRecommendations() {
    const userId = parseInt($("userInput").value, 10);
    if (!Number.isFinite(userId)) {
      toast("Please enter a numeric user id");
      return;
    }
    const topN = $("topNSelect").value;
    const includeSeen = $("seenSelect").value === "1" ? "1" : "0";

    $("profileBox").innerHTML = '<div class="profile-empty">Loading…</div>';
    $("recBox").innerHTML = '<div class="empty">Loading…</div>';
    $("historyBox").innerHTML = '<div class="empty">Loading…</div>';

    try {
      const [rec, hist] = await Promise.all([
        api(`/api/recommend?user_id=${userId}&top_n=${topN}&include_seen=${includeSeen}`),
        api(`/api/user/${userId}/history?limit=80`),
      ]);
      renderProfile(rec.profile, hist);
      renderHistory(hist);
      renderHero(rec);
      renderRecommendations(rec);
    } catch (err) {
      $("profileBox").innerHTML = `<div class="profile-empty">${esc(err.message)}</div>`;
      $("recBox").innerHTML = '<div class="empty">No recommendations.</div>';
      $("historyBox").innerHTML = '<div class="empty">—</div>';
      $("hero").hidden = true;
      toast(err.message);
    }
  }

  function renderHero(rec) {
    const top = rec.recommendations[0];
    const hero = $("hero");
    if (!top) { hero.hidden = true; return; }
    hero.hidden = false;
    hero.style.setProperty("--hero-bg", posterArt(top.title));
    hero.dataset.initials = initials(top.title);
    const poster = $("heroPoster");
    poster.style.setProperty("--poster-bg", posterArt(top.title));
    poster.dataset.initials = initials(top.title);
    $("heroTitle").textContent = top.title;
    $("heroTags").innerHTML = genreTags(top.genres);
    $("heroScore").textContent = top.score.toFixed(3);
    $("heroMeta").textContent =
      `${top.popularity.toLocaleString()} ratings · ${top.bucket} of the catalogue`;
  }

  function renderProfile(p, hist) {
    const age = p.age_label || p.age_code || p.age;
    const initialsOf = `U${String(p.user_id).slice(-2)}`;
    $("profileBox").innerHTML = `
      <div class="avatar-row">
        <div class="avatar">${esc(initialsOf)}</div>
        <div>
          <div class="avatar-name">User #${p.user_id}</div>
          <div class="avatar-sub">${esc(p.gender === "F" ? "Female" : p.gender === "M" ? "Male" : p.gender)} · ${esc(age)}</div>
        </div>
      </div>
      <dl class="kv">
        <dt>Occupation</dt><dd>${esc(p.occupation)}</dd>
        <dt>Age band</dt><dd>${esc(age)}</dd>
        <dt>ZIP</dt><dd>${esc(p.zip || "—")}</dd>
      </dl>
      <div class="stat-row">
        <div class="stat"><div class="v">${hist.total.toLocaleString()}</div><div class="k">Rated</div></div>
        <div class="stat"><div class="v">${p.liked.toLocaleString()}</div><div class="k">Liked</div></div>
      </div>`;
    $("userHint").textContent = `Valid ids: 1 – ${overview ? overview.n_users : "6040"}`;
  }

  function renderHistory(hist) {
    $("historyCount").textContent = `(${hist.history.length} of ${hist.total})`;
    if (!hist.history.length) {
      $("historyBox").innerHTML = '<div class="empty">No ratings recorded.</div>';
      return;
    }
    $("historyBox").innerHTML = hist.history.map((h) => `
      <div class="hist-row">
        <span class="t" title="${esc(h.title)}">${esc(h.title)}</span>
        <span class="stars">${stars(h.rating)}</span>
        <span class="split">${esc(h.split)}</span>
      </div>`).join("");
  }

  function renderRecommendations(rec) {
    $("recMeta").textContent =
      `${rec.recommendations.length} of ${rec.candidates_scored.toLocaleString()} candidates scored`;
    if (!rec.recommendations.length) {
      $("recBox").innerHTML = '<div class="empty">No candidates left.</div>';
      return;
    }
    $("recBox").innerHTML = rec.recommendations
      .map((m) => posterCard(m, { rank: m.rank, score: m.score, clickable: true }))
      .join("");
    bindMovieClicks($("recBox"));
  }

  // ------------------------------------------------------------- search
  async function loadPopular() {
    try {
      const data = await api("/api/movies/popular?limit=24");
      $("popularBox").innerHTML = data.results
        .map((m) => posterCard(m, { rank: m.rank, clickable: true }))
        .join("");
      bindMovieClicks($("popularBox"));
    } catch (err) {
      $("popularBox").innerHTML = `<div class="empty">${esc(err.message)}</div>`;
    }
  }

  async function runSearch() {
    const q = $("searchInput").value.trim();
    if (!q) {
      toast("Enter a title or genre to search");
      return;
    }
    $("searchBox").innerHTML = '<div class="empty">Searching…</div>';
    $("resultsCard").hidden = false;
    $("similarCard").hidden = true;
    try {
      const data = await api(`/api/movies/search?q=${encodeURIComponent(q)}&limit=24`);
      $("searchMeta").textContent = `(${data.results.length})`;
      if (!data.results.length) {
        $("searchBox").innerHTML = '<div class="empty">No movies matched.</div>';
        return;
      }
      $("searchBox").innerHTML = data.results.map((m) => posterCard(m, { clickable: true })).join("");
      bindMovieClicks($("searchBox"));
    } catch (err) {
      $("searchBox").innerHTML = `<div class="empty">${esc(err.message)}</div>`;
    }
  }

  async function showSimilar(itemId) {
    try {
      const m = await api(`/api/movie/${itemId}`);
      $("similarCard").hidden = false;
      $("similarMeta").textContent = `to “${m.title}”`;
      $("similarBox").innerHTML = m.similar
        .map((s) => posterCard(s, { rank: s.rank, clickable: true }))
        .join("");
      bindMovieClicks($("similarBox"));
      $("similarCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      toast(err.message);
    }
  }

  function bindMovieClicks(container) {
    container.querySelectorAll(".poster.clickable").forEach((el) => {
      el.addEventListener("click", () => {
        // Switch to the browse tab so the similarity panel is visible.
        activateTab("search");
        showSimilar(parseInt(el.dataset.item, 10));
      });
    });
  }

  // -------------------------------------------------------------- model
  async function loadOverview() {
    try {
      overview = await api("/api/overview");
      renderModel(overview);
    } catch (err) {
      $("modelBox").innerHTML = `<div class="empty">${esc(err.message)}</div>`;
    }
    $("figureGrid").innerHTML = FIGURES.map(([file, caption, wide]) => `
      <figure class="${wide ? "wide" : ""}">
        <img src="/docs/figures/${file}" alt="${esc(caption)}" loading="lazy" />
        <figcaption>${esc(caption)}</figcaption>
      </figure>`).join("");
  }

  function renderModel(o) {
    const m = o.metrics || {};
    const c = o.counts || {};
    const cfg = o.config || {};
    const arch = o.architecture || {};
    const f = (v) => (v == null ? "—" : Number(v).toFixed(4));

    $("modelBox").innerHTML = `
      <div class="metric-grid">
        <div class="metric"><div class="k">Test HR@10</div><div class="v">${f(m.test && m.test.hr10)}</div><div class="n">hit rate</div></div>
        <div class="metric"><div class="k">Test NDCG@10</div><div class="v">${f(m.test && m.test.ndcg10)}</div><div class="n">ranking quality</div></div>
        <div class="metric"><div class="k">Val HR@10</div><div class="v">${f(m.validation && m.validation.hr10)}</div><div class="n">validation</div></div>
        <div class="metric"><div class="k">Val NDCG@10</div><div class="v">${f(m.validation && m.validation.ndcg10)}</div><div class="n">validation</div></div>
      </div>
      <table>
        <tr><th>Model</th><td>${esc(o.model)}</td></tr>
        <tr><th>Architecture</th><td>GMF ${arch.gmf_dim}d + MLP ${(arch.mlp_layers || []).join("-")}</td></tr>
        <tr><th>Learning rate</th><td>${cfg.lr ?? "—"}</td></tr>
        <tr><th>Batch size</th><td>${cfg.batch_size ?? "—"}</td></tr>
        <tr><th>Negative ratio</th><td>${cfg.neg_ratio ?? "—"}</td></tr>
        <tr><th>Seed</th><td>${cfg.seed ?? "—"}</td></tr>
        <tr><th>Users / items</th><td>${(o.n_users || 0).toLocaleString()} / ${(o.n_items || 0).toLocaleString()}</td></tr>
        <tr><th>Training interactions</th><td>${(c.train_interactions || 0).toLocaleString()}</td></tr>
        <tr><th>Positive labels</th><td>${(c.train_positives || 0).toLocaleString()}</td></tr>
        <tr><th>Protocol</th><td>${esc((o.protocol && o.protocol.description) || "1 positive + 99 negatives")}</td></tr>
      </table>`;
  }

  // --------------------------------------------------------------- init
  async function checkHealth() {
    const badge = $("healthBadge");
    try {
      const h = await api("/api/health");
      badge.textContent = `model ready · ${h.users.toLocaleString()} users · ${h.items.toLocaleString()} movies`;
      badge.className = "badge ok";
    } catch (err) {
      badge.textContent = "backend unavailable";
      badge.className = "badge err";
    }
  }

  function init() {
    initTabs();
    $("goBtn").addEventListener("click", loadRecommendations);
    $("userInput").addEventListener("keydown", (e) => { if (e.key === "Enter") loadRecommendations(); });
    $("topNSelect").addEventListener("change", loadRecommendations);
    $("seenSelect").addEventListener("change", loadRecommendations);
    $("searchBtn").addEventListener("click", runSearch);
    $("searchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });
    $("randomBtn").addEventListener("click", async () => {
      try {
        const d = await api("/api/random-user");
        $("userInput").value = d.user_id;
        loadRecommendations();
      } catch (err) { toast(err.message); }
    });

    checkHealth();
    loadOverview().then(loadRecommendations);
    loadPopular();
    $("resultsCard").hidden = true;

    // Deep links: ?q=matrix#search or ?user=42&top_n=20#recommend
    const params = new URLSearchParams(location.search);
    const q = params.get("q");
    if (q) {
      $("searchInput").value = q;
      activateTab("search");
      runSearch();
    }
    const u = params.get("user");
    if (u) {
      $("userInput").value = u;
      loadRecommendations();
    }
    const n = params.get("top_n");
    if (n) {
      const sel = $("topNSelect");
      if ([...sel.options].some((o) => o.value === n)) sel.value = n;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
