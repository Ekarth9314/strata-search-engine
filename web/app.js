(() => {
  const state = {
    query: "",
    mode: "adaptive",
    annMode: "hnsw",
    quant: "fp32",
    wand: true,
    mmr: false,
    expand: false,
    page: 1,
    categories: new Set(),
    source: null,
    suggestions: [],
    selectedSuggest: -1,
    lastResponse: null,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");

  let toastTimer = null;
  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "benchmarks") {
        loadStats();
        loadEvalReport();
      }
    });
  });

  $("brandHome").addEventListener("click", () => {
    document.querySelector('.tab-btn[data-tab="search"]').click();
  });

  // Search mode pills
  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.mode = pill.dataset.mode;
      state.page = 1;
      if (state.query) runSearch();
    });
  });

  $("annSelect").addEventListener("change", (e) => {
    state.annMode = e.target.value;
    if (state.query) runSearch();
  });

  $("quantSelect").addEventListener("change", (e) => {
    state.quant = e.target.value;
    if (state.query) runSearch();
  });

  $("wandToggle").addEventListener("change", (e) => {
    state.wand = e.target.checked;
    if (state.query) runSearch();
  });

  $("mmrToggle").addEventListener("change", (e) => {
    state.mmr = e.target.checked;
    if (state.query) runSearch();
  });

  $("expandToggle").addEventListener("change", (e) => {
    state.expand = e.target.checked;
    if (state.query) runSearch();
  });

  // Sample chips
  document.querySelectorAll(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("queryInput").value = chip.dataset.q;
      state.query = chip.dataset.q;
      state.page = 1;
      state.categories.clear();
      state.source = null;
      $("clearBtn").classList.remove("hidden");
      hideSuggest();
      runSearch();
    });
  });

  // Query input & autocomplete
  let suggestTimer = null;
  $("queryInput").addEventListener("input", (e) => {
    const val = e.target.value;
    $("clearBtn").classList.toggle("hidden", !val);
    clearTimeout(suggestTimer);
    if (!val.trim()) {
      hideSuggest();
      return;
    }
    suggestTimer = setTimeout(() => fetchSuggestions(val.trim()), 110);
  });

  $("queryInput").addEventListener("keydown", (e) => {
    const dropdown = $("suggestDropdown");
    if (!dropdown.classList.contains("hidden") && state.suggestions.length) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.selectedSuggest = (state.selectedSuggest + 1) % state.suggestions.length;
        renderSuggestions();
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        state.selectedSuggest =
          (state.selectedSuggest - 1 + state.suggestions.length) % state.suggestions.length;
        renderSuggestions();
        return;
      }
      if (e.key === "Escape") {
        hideSuggest();
        return;
      }
      if (e.key === "Enter" && state.selectedSuggest >= 0) {
        e.preventDefault();
        const chosen = state.suggestions[state.selectedSuggest].text;
        $("queryInput").value = chosen;
        state.query = chosen;
        state.page = 1;
        hideSuggest();
        runSearch();
        return;
      }
    }
    if (e.key === "Enter") {
      e.preventDefault();
      triggerSearch();
    }
  });

  $("searchBtn").addEventListener("click", triggerSearch);
  $("clearBtn").addEventListener("click", () => {
    $("queryInput").value = "";
    state.query = "";
    $("clearBtn").classList.add("hidden");
    hideSuggest();
    $("queryInput").focus();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-box-wrap")) hideSuggest();
  });

  function triggerSearch() {
    const q = $("queryInput").value.trim();
    if (!q) return;
    state.query = q;
    state.page = 1;
    hideSuggest();
    runSearch();
  }

  async function fetchSuggestions(prefix) {
    try {
      const res = await fetch(`/api/suggest?q=${encodeURIComponent(prefix)}&limit=7`);
      if (!res.ok) return;
      state.suggestions = await res.json();
      state.selectedSuggest = -1;
      renderSuggestions();
    } catch {
      hideSuggest();
    }
  }

  function renderSuggestions() {
    const ul = $("suggestDropdown");
    if (!state.suggestions.length) {
      hideSuggest();
      return;
    }
    ul.innerHTML = state.suggestions
      .map(
        (item, idx) => `
      <li class="suggest-item ${idx === state.selectedSuggest ? "selected" : ""}" data-idx="${idx}">
        <span>${esc(item.text)}</span>
        <span class="suggest-kind">${esc(item.kind)}</span>
      </li>`
      )
      .join("");
    ul.querySelectorAll(".suggest-item").forEach((li) => {
      li.addEventListener("click", () => {
        const text = state.suggestions[Number(li.dataset.idx)].text;
        $("queryInput").value = text;
        state.query = text;
        state.page = 1;
        hideSuggest();
        runSearch();
      });
    });
    ul.classList.remove("hidden");
  }

  function hideSuggest() {
    $("suggestDropdown").classList.add("hidden");
    state.selectedSuggest = -1;
  }

  // Facets
  async function loadInitialFacets() {
    try {
      const res = await fetch("/api/facets");
      if (res.ok) renderFacets(await res.json());
    } catch {}
  }

  function renderFacets(facets) {
    const hasFilter = state.categories.size > 0 || Boolean(state.source);
    $("resetFiltersBtn").classList.toggle("hidden", !hasFilter);

    const srcEl = $("facetSources");
    const sources = Object.entries(facets.sources || {});
    srcEl.innerHTML = sources.length
      ? sources
          .map(
            ([src, count]) => `
        <button class="facet-item ${state.source === src ? "active" : ""}" data-src="${esc(src)}">
          <span>${esc(src)}</span>
          <span class="facet-count">${count}</span>
        </button>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">No sources</div>`;

    srcEl.querySelectorAll(".facet-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.dataset.src;
        state.source = state.source === val ? null : val;
        state.page = 1;
        if (state.query) runSearch();
        else loadInitialFacets();
      });
    });

    const catEl = $("facetCategories");
    const cats = Object.entries(facets.categories || {}).slice(0, 14);
    catEl.innerHTML = cats.length
      ? cats
          .map(
            ([cat, count]) => `
        <button class="facet-item ${state.categories.has(cat) ? "active" : ""}" data-cat="${esc(cat)}">
          <span>${esc(cat)}</span>
          <span class="facet-count">${count}</span>
        </button>`
          )
          .join("")
      : `<div class="muted" style="font-size:12px;">No categories</div>`;

    catEl.querySelectorAll(".facet-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cat = btn.dataset.cat;
        if (state.categories.has(cat)) state.categories.delete(cat);
        else state.categories.add(cat);
        state.page = 1;
        if (state.query) runSearch();
        else loadInitialFacets();
      });
    });
  }

  $("resetFiltersBtn").addEventListener("click", () => {
    state.categories.clear();
    state.source = null;
    state.page = 1;
    if (state.query) runSearch();
    else loadInitialFacets();
  });

  // Search execution
  async function runSearch() {
    const params = new URLSearchParams({
      q: state.query,
      mode: state.mode,
      page: String(state.page),
      page_size: "10",
      ann_mode: state.annMode,
      quant: state.quant,
      wand: String(state.wand),
      mmr: String(state.mmr),
      expand: String(state.expand),
      answer: "true",
    });
    if (state.source) params.set("source", state.source);
    state.categories.forEach((c) => params.append("category", c));

    const listEl = $("resultsList");
    listEl.innerHTML = `<div class="empty-state">Searching…</div>`;

    try {
      const res = await fetch(`/api/search?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.lastResponse = data;
      renderSearchResponse(data);
    } catch (err) {
      listEl.innerHTML = `<div class="empty-state"><div class="empty-title">Search failed</div><p>${esc(err.message)}</p></div>`;
    }
  }

  function renderSearchResponse(data) {
    // Did you mean banner
    const dym = $("didYouMeanBanner");
    if (data.corrected_query) {
      dym.innerHTML = `Showing results for <strong>${esc(data.corrected_query)}</strong>. No matches for "${esc(data.query)}".`;
      dym.classList.remove("hidden");
    } else if (data.did_you_mean) {
      dym.innerHTML = `Did you mean <button id="dymBtn">${esc(data.did_you_mean)}</button>?`;
      dym.classList.remove("hidden");
      $("dymBtn").addEventListener("click", () => {
        $("queryInput").value = data.did_you_mean;
        state.query = data.did_you_mean;
        state.page = 1;
        runSearch();
      });
    } else {
      dym.classList.add("hidden");
    }

    // Meta bar + latency breakdown + smart badges
    $("metaBar").classList.remove("hidden");
    const wand = data.wand || {};
    const badges = [
      data.query_intent ? `<span class="smart-badge intent">intent: ${esc(data.query_intent)}</span>` : "",
      data.cache_hit ? `<span class="smart-badge cache">CACHE HIT</span>` : "",
      wand.used_wand ? `<span class="smart-badge">BMW pruned ${wand.prune_ratio_pct}% blocks (${wand.blocks_decoded}/${wand.blocks_total})</span>` : "",
      data.quant_mode === "sq8" ? `<span class="smart-badge">SQ8 INT8</span>` : "",
      data.mmr_applied ? `<span class="smart-badge">MMR</span>` : "",
      data.bloom_skips > 0 ? `<span class="smart-badge">bloom skipped: ${data.bloom_skips}</span>` : "",
      data.expanded_terms?.length
        ? `<span class="smart-badge">expanded: +${esc(data.expanded_terms.join(", +"))}</span>`
        : "",
    ].join("");
    $("resultSummary").innerHTML =
      `Found <strong>${data.total_hits}</strong> result${data.total_hits === 1 ? "" : "s"} ` +
      `via <strong>${esc(data.mode)}</strong> (${esc(data.vector_backend)} · ${esc(data.ann_mode)} · ${esc(data.quant_mode || "fp32")})${badges}`;
    $("latencyPill").textContent = `${data.latency.total_ms.toFixed(2)} ms ▾`;

    // Answer card: sentences quoted from the top results, with citations
    const ansEl = $("answerCard");
    if (data.answer && data.answer.citations?.length) {
      const citButtons = data.answer.citations
        .map(
          (c) => `<button class="cit-pill" data-doc-id="${esc(c.doc_id)}">[${c.index}] ${esc(c.title.slice(0, 42))}${c.title.length > 42 ? "…" : ""}</button>`
        )
        .join("");
      ansEl.innerHTML = `
        <div class="answer-header">
          <span>Answer (${data.answer.citations.length} cited source${data.answer.citations.length === 1 ? "" : "s"})</span>
          <span class="muted" style="font-weight:500;text-transform:none;">extractive · quoted from sources</span>
        </div>
        <p class="answer-text">${esc(data.answer.summary)}</p>
        <div class="cit-list">${citButtons}</div>
      `;
      ansEl.querySelectorAll(".cit-pill").forEach((btn) => {
        btn.addEventListener("click", () => openDocDrawer(btn.dataset.docId));
      });
      ansEl.classList.remove("hidden");
    } else if (data.answer && data.answer.abstained && data.page === 1) {
      ansEl.innerHTML = `
        <div class="answer-header"><span>Answer</span></div>
        <p class="answer-text muted">${esc(data.answer.summary)} The results below are the closest matches, not an answer.</p>
      `;
      ansEl.classList.remove("hidden");
    } else {
      ansEl.classList.add("hidden");
    }

    $("latencyBreakdown").innerHTML = `
      <span>Parse: <strong>${data.latency.parse_ms.toFixed(2)} ms</strong></span>
      <span>BM25F: <strong>${data.latency.bm25_ms.toFixed(2)} ms</strong></span>
      <span>Vector: <strong>${data.latency.vector_ms.toFixed(2)} ms</strong></span>
      <span>Fusion: <strong>${data.latency.fusion_ms.toFixed(2)} ms</strong></span>
      <span>Snippets: <strong>${data.latency.snippet_ms.toFixed(2)} ms</strong></span>
    `;

    renderFacets(data.facets || {});

    const listEl = $("resultsList");
    if (!data.hits.length) {
      listEl.innerHTML = `
        <div class="empty-state">
          <div class="empty-title">No matching documents</div>
          <p>Try switching to <strong>Hybrid (RRF)</strong> or <strong>Vector</strong> mode, removing filters, or checking spelling.</p>
        </div>`;
      $("pagination").classList.add("hidden");
      return;
    }

    listEl.innerHTML = data.hits
      .map((hit) => {
        const authors = (hit.authors || []).slice(0, 3).join(", ");
        const pills = [
          `<span class="pill">${esc(hit.source)}</span>`,
          hit.year ? `<span class="pill">${hit.year}</span>` : "",
          ...(hit.categories || []).slice(0, 3).map((c) => `<span class="pill">${esc(c)}</span>`),
        ].join("");
        const b = hit.breakdown;
        return `
        <article class="hit-card">
          <div class="hit-header">
            <div class="hit-title" data-doc-id="${esc(hit.doc_id)}">${hit.title_highlight}</div>
            <div class="hit-score-badge">${b.final_score.toFixed(4)}</div>
          </div>
          <div class="hit-meta">
            ${pills}
            ${authors ? `<span>· ${esc(authors)}</span>` : ""}
          </div>
          <p class="hit-snippet">${hit.snippet}</p>
          <div class="hit-footer">
            <button class="link-btn toggle-breakdown">Score breakdown</button>
            <button class="link-btn open-doc" data-doc-id="${esc(hit.doc_id)}">Inspect &amp; Similar docs</button>
            ${hit.url && hit.url.startsWith("http") ? `<a class="link-btn" href="${esc(hit.url)}" target="_blank" rel="noopener">Source ↗</a>` : ""}
            <button class="link-btn danger delete-doc" data-doc-id="${esc(hit.doc_id)}">Delete</button>
          </div>
          <div class="breakdown-box hidden">
            <div class="metric-chip"><div class="k">BM25F Score</div><div class="v">${b.bm25_score.toFixed(3)} ${b.bm25_rank ? `(#${b.bm25_rank})` : "(—)"}</div></div>
            <div class="metric-chip"><div class="k">Vector Cosine</div><div class="v">${b.vector_score.toFixed(3)} ${b.vector_rank ? `(#${b.vector_rank})` : "(—)"}</div></div>
            <div class="metric-chip"><div class="k">RRF Score</div><div class="v">${b.rrf_score.toFixed(5)}</div></div>
            <div class="metric-chip"><div class="k">Phrase Boost</div><div class="v">+${b.phrase_boost.toFixed(2)}</div></div>
          </div>
        </article>`;
      })
      .join("");

    listEl.querySelectorAll(".toggle-breakdown").forEach((btn) => {
      btn.addEventListener("click", () => {
        const box = btn.closest(".hit-card").querySelector(".breakdown-box");
        box.classList.toggle("hidden");
      });
    });

    listEl.querySelectorAll(".hit-title, .open-doc").forEach((el) => {
      el.addEventListener("click", () => openDocDrawer(el.dataset.docId));
    });

    listEl.querySelectorAll(".delete-doc").forEach((btn) => {
      btn.addEventListener("click", () => deleteDocument(btn.dataset.docId));
    });

    renderPagination(data.total_hits, data.page, data.page_size);
  }

  $("latencyPill").addEventListener("click", () => {
    $("latencyBreakdown").classList.toggle("hidden");
  });

  function renderPagination(total, page, pageSize) {
    const pages = Math.ceil(total / pageSize);
    const el = $("pagination");
    if (pages <= 1) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    let html = "";
    if (page > 1) html += `<button class="btn-ghost" data-page="${page - 1}">← Prev</button>`;
    html += `<span class="muted" style="align-self:center;font-size:13px;">Page ${page} of ${pages}</span>`;
    if (page < pages) html += `<button class="btn-ghost" data-page="${page + 1}">Next →</button>`;
    el.innerHTML = html;
    el.querySelectorAll("button[data-page]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.page = Number(btn.dataset.page);
        runSearch();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  // Document drawer + More Like This
  async function openDocDrawer(docId) {
    const drawer = $("detailDrawer");
    drawer.classList.remove("hidden");
    $("drawerTitle").textContent = "Loading…";
    $("drawerBody").innerHTML = "";
    try {
      const res = await fetch(`/api/docs/${encodeURIComponent(docId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const { document: doc, similar } = await res.json();
      $("drawerTitle").textContent = doc.title;
      const tags = (doc.tags || []).map((t) => `<span class="pill">${esc(t)}</span>`).join(" ");
      const simHtml = (similar || [])
        .map(
          (s) => `
        <div class="similar-card" data-doc-id="${esc(s.doc_id)}">
          <div style="display:flex;justify-content:space-between;gap:8px;">
            <strong style="font-size:13.5px;color:#b7c8ff;">${esc(s.title)}</strong>
            <span class="hit-score-badge">${s.score.toFixed(3)}</span>
          </div>
          <div class="muted" style="font-size:12px;margin-top:4px;">${s.year || ""} · ${esc((s.categories || []).join(", "))}</div>
        </div>`
        )
        .join("");

      $("drawerBody").innerHTML = `
        <div class="hit-meta">
          <span class="pill">${esc(doc.doc_id)}</span>
          <span class="pill">${esc(doc.source)}</span>
          ${doc.year ? `<span class="pill">${doc.year}</span>` : ""}
          ${tags}
        </div>
        ${doc.authors?.length ? `<p class="muted" style="font-size:12.5px;">Authors: ${esc(doc.authors.join(", "))}</p>` : ""}
        <p>${esc(doc.body)}</p>
        ${doc.url?.startsWith("http") ? `<p><a class="btn-ghost" style="display:inline-block;" href="${esc(doc.url)}" target="_blank" rel="noopener">Open Original ↗</a></p>` : ""}
        <h4 style="margin-top:24px;font-size:12px;text-transform:uppercase;letter-spacing:0.05em;color:var(--muted);">More Like This (Vector Nearest Neighbors)</h4>
        ${simHtml || `<p class="muted">No similar documents found.</p>`}
      `;
      $("drawerBody").querySelectorAll(".similar-card").forEach((card) => {
        card.addEventListener("click", () => openDocDrawer(card.dataset.docId));
      });
    } catch (err) {
      $("drawerTitle").textContent = "Error";
      $("drawerBody").innerHTML = `<p>${esc(err.message)}</p>`;
    }
  }

  $("closeDrawer").addEventListener("click", () => $("detailDrawer").classList.add("hidden"));
  $("drawerBackdrop").addEventListener("click", () => $("detailDrawer").classList.add("hidden"));

  // Delete (tombstone)
  async function deleteDocument(docId) {
    try {
      const res = await fetch(`/api/docs/${encodeURIComponent(docId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const out = await res.json();
      showToast(`Tombstoned ${docId} (${out.tombstones} dead slots pending compaction)`);
      runSearch();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  }

  // Add Document Modal
  const openModal = () => $("addModal").classList.remove("hidden");
  const closeModal = () => $("addModal").classList.add("hidden");
  $("openAddModal").addEventListener("click", openModal);
  $("closeAddModal").addEventListener("click", closeModal);
  $("cancelAddModal").addEventListener("click", closeModal);

  $("addDocForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = {
      doc_id: fd.get("doc_id").trim(),
      title: fd.get("title").trim(),
      body: fd.get("body").trim(),
      categories: fd.get("category").trim() ? [fd.get("category").trim()] : [],
      year: fd.get("year") ? Number(fd.get("year")) : null,
      tags: fd.get("tags")
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean),
      url: fd.get("url").trim(),
      source: "custom",
    };
    try {
      const res = await fetch("/api/docs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const out = await res.json();
      closeModal();
      e.target.reset();
      showToast(`Indexed "${payload.title}" (${out.active_docs} active docs)`);
      loadInitialFacets();
    } catch (err) {
      showToast(`Index failed: ${err.message}`);
    }
  });

  // Benchmarks & Stats
  async function loadStats() {
    try {
      const res = await fetch("/api/stats");
      const s = await res.json();
      const comp = s.compression || {};
      const bseg = s.binary_segment || {};
      const quant = s.quantization || {};
      const bloom = s.bloom || {};
      const cache = s.cache || {};
      const wal = s.wal || {};
      const cards = [
        ["Active Docs", s.active_docs, `${s.tombstones} tombstones`],
        ["Vocabulary", s.vocab_size.toLocaleString(), `${s.total_postings.toLocaleString()} postings`],
        ["Vector + HNSW", s.vector_backend, `dim=${s.vector_dim} · ${s.hnsw_layers} HNSW layers`],
        ["Binary VByte Seg", bseg.enabled ? `${bseg.doc_id_compression_ratio || 1}× doc IDs` : "off", `${bseg.total_blocks || 0} blocks · mmap=${bseg.mmapped ? "yes" : "no"}`],
        ["SQ8 Quantization", quant.enabled ? `${quant.compression_ratio || 1}× RAM` : "off", `${quant.ram_saved_pct || 0}% saved · cos=${quant.reconstruction_cosine || 1}`],
        ["VByte Compression", `${comp.compression_ratio || 1}×`, `${comp.space_saved_pct || 0}% saved vs int32`],
        ["Bloom Filter", `${bloom.negative_skips || 0} skips`, `FPR ${((bloom.estimated_fpr || 0) * 100).toFixed(2)}% · ${Math.round((bloom.size_bytes || 0) / 1024)} KB`],
        ["LRU Query Cache", `${((cache.hit_rate || 0) * 100).toFixed(1)}% hit`, `${cache.size || 0}/${cache.max_size || 0} · v${cache.version || 0}`],
        ["WAL Durability", `seq #${wal.sequence || 0}`, `${wal.pending_entries || 0} pending replay`],
        ["Tail Latency", `${s.latency_p95_ms} ms`, `p50 ${s.latency_p50_ms} · p99 ${s.latency_p99_ms} ms`],
      ];
      $("statsGrid").innerHTML = cards
        .map(
          ([label, val, sub]) => `
        <div class="stat-card">
          <div class="stat-label">${esc(label)}</div>
          <div class="stat-value">${esc(val)}</div>
          <div class="stat-sub">${esc(sub)}</div>
        </div>`
        )
        .join("");
    } catch {}
  }

  async function loadEvalReport() {
    try {
      const res = await fetch("/api/eval");
      const report = await res.json();
      if (!report.available) {
        $("evalMeta").textContent = report.message;
        return;
      }
      $("evalMeta").textContent =
        `${report.corpus_docs} docs · ${report.num_queries} queries · backend: ${report.vector_backend}`;

      $("evalChart").innerHTML = report.results
        .map(
          (r) => `
        <div class="bar-row">
          <span>${esc(r.label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(r["ndcg@10"] * 100).toFixed(1)}%"></div></div>
          <strong style="font-family:ui-monospace,monospace;">${r["ndcg@10"].toFixed(3)}</strong>
        </div>`
        )
        .join("");

      const tbody = $("evalTable").querySelector("tbody");
      tbody.innerHTML = report.results
        .map(
          (r) => `
        <tr class="${r.mode === "hybrid" ? "highlight-row" : ""}">
          <td>${esc(r.label)}</td>
          <td>${r["ndcg@10"].toFixed(4)}</td>
          <td>${r["mrr@10"].toFixed(4)}</td>
          <td>${r["recall@10"].toFixed(4)}</td>
          <td>${r["precision@5"].toFixed(4)}</td>
          <td>${r.p50_ms.toFixed(2)}</td>
          <td>${r.p95_ms.toFixed(2)}</td>
          <td>${r.p99_ms.toFixed(2)}</td>
          <td>${r.qps.toFixed(1)}</td>
        </tr>`
        )
        .join("");
    } catch {}
  }

  $("refreshStatsBtn").addEventListener("click", () => {
    loadStats();
    loadEvalReport();
  });

  $("compactBtn").addEventListener("click", async () => {
    const res = await fetch("/api/index/compact", { method: "POST" });
    if (res.ok) {
      const out = await res.json();
      showToast(`Compacted index: reclaimed ${out.tombstones_reclaimed} tombstone(s)`);
      loadStats();
    }
  });

  $("checkpointBtn").addEventListener("click", async () => {
    const res = await fetch("/api/index/checkpoint", { method: "POST" });
    if (res.ok) {
      const out = await res.json();
      showToast(`Checkpointed snapshot (${(out.disk_bytes / 1024).toFixed(1)} KB) & truncated WAL`);
      loadStats();
    }
  });

  // Boot
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => document.body.classList.toggle("read-only", Boolean(h.read_only)))
    .catch(() => {});
  loadInitialFacets();
})();
