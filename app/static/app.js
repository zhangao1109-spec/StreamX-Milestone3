/* StreamX uses local illustrations and title-based fallback artwork. */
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

  const paths = {
    spark: "M10 3Q11 12 20 13Q11 14 10 23Q9 14 1 13Q9 12 10 3ZM19 1V7M16 4H22",
    layers: "M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5",
    history: "M3 11a9 9 0 1 1 2 7M3 4v7h6M12 7v5l3 2",
    left: "M15 5l-7 7 7 7", right: "M9 5l7 7-7 7", down: "M5 9l7 7 7-7",
    shuffle: "M3 6h2c6 0 7 12 13 12h3m-3-3 3 3-3 3M3 18h2q2 0 4-3m6-8q1-1 3-1h3m-3-3 3 3-3 3",
    search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0zm-2 5 6 6",
    model: "M4 20v-7m7 7V4m7 16V9"
  };
  function icon(key) {
    return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key]}"/></svg>`;
  }
  document.querySelectorAll("[data-icon]").forEach(el => el.outerHTML = icon(el.dataset.icon));
  document.querySelectorAll(".tab").forEach((el,i) => el.insertAdjacentHTML("afterbegin",icon(["spark","search","model"][i])));
  const artIds = [318,953,899,2081,1196,364,593,34,1198,1947,2571];
  function art(movie, large=false) {
    if (large && movie.item_id === 318) return '<div class="spotlight"></div>';
    let i = artIds.indexOf(movie.item_id);
    if (i < 0 && large) i = 11;
    if (i < 0) {
      const hue = movie.item_id * 137.5 % 360;
      return `<div class="print" style="--h:${hue}"><b>${esc(nameOf(movie).slice(0,1))}</b></div>`;
    }
    return `<div class="still" style="--x:${i%4*100/3}%;--y:${Math.floor(i/4)*50}%"></div>`;
  }
  const nameOf = m => m.title.replace(/\s*\(\d{4}\)\s*$/, "").replace(/^(.+), (The|A|An)$/, "$2 $1");
  const yearOf = m => m.title.match(/\((\d{4})\)\s*$/)?.[1] || "";
  const match = score => (score*100).toFixed(1)+"%";
  function posterCard(m, opts={}) {
    const score = opts.score != null ? `<span class="score-chip" title="NeuMF ranking score: ${opts.score.toFixed(4)}">${match(opts.score)}</span>` : "";
    const meta = [yearOf(m), ...(m.genres || []).slice(0,2)].filter(Boolean);
    return `<button class="poster clickable" data-item="${m.item_id}" title="More like ${esc(m.title)}">
      <span class="poster-art">${art(m)}${opts.rank ? `<span class="rank">#${opts.rank}</span>` : ""}${score}</span>
      <span class="poster-title">${esc(nameOf(m))}</span>
      <span class="poster-meta">${esc(meta.join(" · "))}</span>
    </button>`;
  }

  // --------------------------------------------------------------- tabs
  function activateTab(name, updateHash) {
    if (!$(`tab-${name}`)) return;
    document.querySelectorAll(".tab").forEach(b => {
      b.classList.toggle("active", b.dataset.tab === name);
      b.setAttribute("aria-pressed", String(b.dataset.tab === name));
    });
    window.scrollTo(0,0);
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
  let requestId = 0;
  async function loadRecommendations() {
    const userId = Number($("userInput").value);
    if (!Number.isInteger(userId) || userId<1 || userId>6040) {
      toast("Enter a user ID from 1 to 6040");
      return;
    }
    const id = ++requestId;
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
      if (id !== requestId) return;
      renderProfile(rec.profile, hist);
      renderHistory(hist);
      renderHero(rec);
      renderRecommendations(rec);
    } catch (err) {
      if (id !== requestId) return;
      $("profileBox").innerHTML = `<div class="profile-empty">${esc(err.message)}</div>`;
      $("recBox").innerHTML = '<div class="empty">No recommendations.</div>';
      $("historyBox").innerHTML = '<div class="empty">—</div>';
      $("hero").hidden = true;
      toast(err.message);
    }
  }

  let picks = [], index = 0;
  function showPick(n) {
    if (!picks.length) return;
    index = (n+picks.length)%picks.length;
    const top = picks[index];
    $("heroArt").innerHTML = art(top,true);
    $("heroLabel").textContent = index ? "Recommendation #" + (index+1) : "Top pick for you";
    $("heroTitle").textContent = nameOf(top);
    $("heroTitle").classList.toggle("long",nameOf(top).length>32);
    $("heroTags").textContent = top.genres.slice(0,3).join(" · ");
    $("heroYear").textContent = yearOf(top);
    $("heroScore").textContent = match(top.score)+" match";
    $("heroScore").title = "NeuMF ranking score, not a probability";
    $("heroMeta").textContent = top.popularity.toLocaleString()+" ratings";
    $("position").textContent = (index+1)+" / "+picks.length;
    $("moreBtn").disabled = false;
  }
  function renderHero(rec) {
    picks = rec.recommendations;
    $("hero").hidden = !picks.length;
    showPick(0);
  }
  $("prev").onclick = () => showPick(index-1);
  $("next").onclick = () => showPick(index+1);
  $("moreBtn").onclick = () => {
    activateTab("search");
    showSimilar(picks[index].item_id);
  };
  $("account").onclick = $("historyBtn").onclick = () => $("profileDialog").showModal();
  $("closeProfile").onclick = () => $("profileDialog").close();
  $("profileDialog").onclick = e => { if (e.target === $("profileDialog")) $("profileDialog").close(); };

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
    $("avatar").textContent = initialsOf;
    $("viewer").textContent = "User "+p.user_id;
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
      $("similarCard").scrollIntoView({ behavior: "smooth", block: "start" });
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
    loadOverview();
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
    }
    const n = params.get("top_n");
    if (n) {
      const sel = $("topNSelect");
      if ([...sel.options].some((o) => o.value === n)) sel.value = n;
    }
    loadRecommendations();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
