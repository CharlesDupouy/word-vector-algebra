(() => {
  const engine = new window.BrowserWordEmbeddingEngine();

  const state = {
    terms: [
      { word: "king", sign: 1, weight: 1 },
      { word: "man", sign: -1, weight: 1 },
      { word: "woman", sign: 1, weight: 1 },
    ],
    k: 8,
    excludeInputs: true,
    newTermSign: 1,
    suggestItems: [],
    suggestIndex: -1,
  };

  const els = {
    modelMetaText: document.getElementById("model-meta-text"),
    localGloveFile: document.getElementById("local-glove-file"),
    loadingBarWrap: document.getElementById("loading-bar-wrap"),
    loadingStatusText: document.getElementById("loading-status-text"),
    loadingPctText: document.getElementById("loading-pct-text"),
    loadingFill: document.getElementById("loading-fill"),
    presetList: document.getElementById("preset-list"),
    quickExprForm: document.getElementById("quick-expr-form"),
    quickExprInput: document.getElementById("quick-expr-input"),
    calculateBtn: document.getElementById("calculate-btn"),
    termsList: document.getElementById("terms-list"),
    newTermSign: document.getElementById("new-term-sign"),
    newWordInput: document.getElementById("new-word-input"),
    addWordBtn: document.getElementById("add-word-btn"),
    suggestList: document.getElementById("suggest-list"),
    kSlider: document.getElementById("k-slider"),
    kValue: document.getElementById("k-value"),
    kModeTag: document.getElementById("k-mode-tag"),
    excludeInputs: document.getElementById("exclude-inputs"),
    clearBtn: document.getElementById("clear-btn"),
    statusBanner: document.getElementById("status-banner"),
    resultsSection: document.getElementById("results-section"),
    formulaEcho: document.getElementById("formula-echo"),
    normEcho: document.getElementById("norm-echo"),
    topWord: document.getElementById("top-word"),
    topCosine: document.getElementById("top-cosine"),
    topL2: document.getElementById("top-l2"),
    nnComparisonNote: document.getElementById("nn-comparison-note"),
    neighborsHeading: document.getElementById("neighbors-heading"),
    neighborsTbody: document.getElementById("neighbors-tbody"),
    pcaVariance: document.getElementById("pca-variance"),
    pcaSvg: document.getElementById("pca-svg"),
  };

  function formatExpression(terms) {
    if (!terms.length) return "";
    return terms
      .map((t, idx) => {
        const w = t.weight !== 1 ? `${t.weight}*${t.word}` : t.word;
        if (idx === 0) return t.sign < 0 ? `- ${w}` : w;
        return t.sign < 0 ? ` - ${w}` : ` + ${w}`;
      })
      .join("");
  }

  function parseExpressionText(raw) {
    const cleaned = raw.replace(/−/g, "-").trim();
    if (!cleaned) return [];
    const tokens = cleaned.match(/[+-]|[^\s+-]+/g) || [];
    const parsed = [];
    let currentSign = 1;

    for (const tok of tokens) {
      if (tok === "+") {
        currentSign = 1;
        continue;
      }
      if (tok === "-") {
        currentSign = -1;
        continue;
      }
      let weight = 1;
      let word = tok.toLowerCase();
      const multMatch = word.match(/^(\d+(?:\.\d+)?)\*(.+)$/);
      if (multMatch) {
        weight = Math.min(10, Math.max(0.1, parseFloat(multMatch[1])));
        word = multMatch[2];
      }
      if (word) {
        parsed.push({ word, sign: currentSign, weight });
        currentSign = 1;
      }
    }
    return parsed;
  }

  function syncExpressionInput() {
    els.quickExprInput.value = formatExpression(state.terms);
    const normalizedCurrent = formatExpression(state.terms).replace(/\s+/g, " ").trim();
    els.presetList.querySelectorAll(".preset-btn").forEach((btn) => {
      const preset = btn.dataset.expr.replace(/\s+/g, " ").trim();
      btn.classList.toggle("is-active", preset === normalizedCurrent);
    });
  }

  function renderTerms() {
    els.termsList.innerHTML = "";
    state.terms.forEach((term, idx) => {
      const chip = document.createElement("div");
      chip.className = `term-chip ${term.sign > 0 ? "is-add" : "is-sub"}`;

      const signBtn = document.createElement("button");
      signBtn.type = "button";
      signBtn.className = `sign-toggle ${term.sign > 0 ? "is-add" : "is-sub"}`;
      signBtn.textContent = term.sign > 0 ? "+" : "−";
      signBtn.title = "Flip sign (+ / −)";
      signBtn.setAttribute("aria-label", `Flip sign for ${term.word}`);
      signBtn.addEventListener("click", () => {
        state.terms[idx].sign *= -1;
        onTermsChanged();
      });

      const wordSpan = document.createElement("span");
      wordSpan.className = "term-word";
      wordSpan.textContent = term.word;

      const weightSel = document.createElement("select");
      weightSel.className = "weight-select";
      weightSel.setAttribute("aria-label", `Weight for ${term.word}`);
      [0.5, 1, 1.5, 2].forEach((val) => {
        const opt = document.createElement("option");
        opt.value = String(val);
        opt.textContent = `×${val}`;
        if (Math.abs(term.weight - val) < 1e-6) opt.selected = true;
        weightSel.appendChild(opt);
      });
      if (![0.5, 1, 1.5, 2].some((v) => Math.abs(v - term.weight) < 1e-6)) {
        const customOpt = document.createElement("option");
        customOpt.value = String(term.weight);
        customOpt.textContent = `×${term.weight}`;
        customOpt.selected = true;
        weightSel.appendChild(customOpt);
      }
      weightSel.addEventListener("change", () => {
        state.terms[idx].weight = parseFloat(weightSel.value);
        onTermsChanged();
      });

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "chip-remove";
      removeBtn.textContent = "×";
      removeBtn.setAttribute("aria-label", `Remove ${term.word}`);
      removeBtn.addEventListener("click", () => {
        state.terms.splice(idx, 1);
        onTermsChanged();
      });

      chip.append(signBtn, wordSpan, weightSel, removeBtn);
      els.termsList.appendChild(chip);
    });
    syncExpressionInput();
  }

  function showError(message, unknownWords = []) {
    els.statusBanner.innerHTML = "";
    const msg = document.createElement("span");
    msg.textContent = message;
    els.statusBanner.appendChild(msg);

    if (unknownWords.length) {
      const detail = document.createElement("div");
      detail.style.marginTop = "6px";
      unknownWords.forEach((item) => {
        const line = document.createElement("span");
        line.style.marginRight = "12px";
        line.textContent = `Unknown "${item.word}"`;
        if (item.suggestions && item.suggestions.length) {
          line.textContent += " — try: ";
          detail.appendChild(line);
          item.suggestions.forEach((sug) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "hint-chip";
            btn.textContent = sug;
            btn.addEventListener("click", () => {
              state.terms.forEach((t) => {
                if (t.word.toLowerCase() === item.word.toLowerCase()) {
                  t.word = sug;
                }
              });
              onTermsChanged();
            });
            detail.appendChild(btn);
          });
        } else {
          detail.appendChild(line);
        }
      });
      els.statusBanner.appendChild(detail);
    }
    els.statusBanner.hidden = false;
  }

  function clearError() {
    els.statusBanner.hidden = true;
    els.statusBanner.innerHTML = "";
  }

  function calculate() {
    if (!engine.ready) return;
    if (!state.terms.length) {
      showError("Add at least one word to calculate.");
      els.resultsSection.style.opacity = "0.45";
      return;
    }

    const data = engine.arithmetic(state.terms, state.k, state.excludeInputs);
    if (!data.ok) {
      showError(data.error || "Calculation failed.", data.unknown_words || []);
      els.resultsSection.style.opacity = "0.45";
      return;
    }

    clearError();
    els.resultsSection.style.opacity = "1";
    renderResults(data);
  }

  function renderResults(data) {
    els.formulaEcho.textContent = formatExpression(data.expression);
    els.normEcho.textContent = `‖r‖ = ${data.result_norm.toFixed(3)}`;

    if (data.top_result) {
      els.topWord.textContent = data.top_result.word;
      els.topCosine.textContent = data.top_result.cosine.toFixed(4);
      els.topL2.textContent = data.top_result.euclidean_distance.toFixed(4);
    }

    const raw = data.raw_nn_without_exclusion;
    if (
      data.exclude_inputs &&
      raw &&
      raw.is_input &&
      data.top_result &&
      raw.word !== data.top_result.word
    ) {
      els.nnComparisonNote.hidden = false;
      els.nnComparisonNote.textContent =
        `Raw 1-NN without input exclusion returns "${raw.word}" (cosine ${raw.cosine.toFixed(3)}) ` +
        `because the resultant vector remains close to an input operand. Excluding inputs reveals "${data.top_result.word}".`;
    } else if (!data.exclude_inputs && raw && raw.is_input) {
      els.nnComparisonNote.hidden = false;
      els.nnComparisonNote.textContent =
        `Input exclusion is off: rank 1 snapped back to the input word "${raw.word}". Enable input exclusion to find novel concepts.`;
    } else {
      els.nnComparisonNote.hidden = true;
    }

    els.neighborsHeading.textContent =
      data.k === 1
        ? "Top 1 nearest neighbor (1-NN)"
        : `Top ${data.neighbors.length} nearest neighbors (k-NN)`;

    els.neighborsTbody.innerHTML = "";
    data.neighbors.forEach((row) => {
      const tr = document.createElement("tr");

      const tdRank = document.createElement("td");
      tdRank.className = "rank-cell";
      tdRank.textContent = String(row.rank);

      const tdWord = document.createElement("td");
      tdWord.className = "word-cell";
      const inspectBtn = document.createElement("button");
      inspectBtn.type = "button";
      inspectBtn.className = "word-inspect-btn";
      inspectBtn.textContent = row.word;
      inspectBtn.title = `Inspect neighbors of "${row.word}"`;
      inspectBtn.addEventListener("click", () => {
        state.terms = [{ word: row.word, sign: 1, weight: 1 }];
        onTermsChanged();
      });
      tdWord.appendChild(inspectBtn);

      if (row.is_input) {
        const badge = document.createElement("span");
        badge.className = "input-badge";
        badge.textContent = "input";
        tdWord.appendChild(badge);
      }

      const tdCos = document.createElement("td");
      tdCos.className = "num-cell";
      tdCos.textContent = row.cosine.toFixed(4);

      const tdL2 = document.createElement("td");
      tdL2.className = "num-cell";
      tdL2.textContent = row.euclidean_distance.toFixed(4);

      const tdBar = document.createElement("td");
      tdBar.className = "bar-cell";
      const track = document.createElement("div");
      track.className = "sim-track";
      const fill = document.createElement("div");
      fill.className = "sim-fill";
      const pct = Math.max(0, Math.min(100, row.cosine * 100));
      fill.style.width = `${pct.toFixed(1)}%`;
      track.appendChild(fill);
      tdBar.appendChild(track);

      const tdActions = document.createElement("td");
      tdActions.className = "actions-col";
      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "mini-op-btn is-add";
      addBtn.textContent = "+";
      addBtn.title = `Add "${row.word}" to expression`;
      addBtn.addEventListener("click", () => {
        state.terms.push({ word: row.word, sign: 1, weight: 1 });
        onTermsChanged();
      });

      const subBtn = document.createElement("button");
      subBtn.type = "button";
      subBtn.className = "mini-op-btn is-sub";
      subBtn.textContent = "−";
      subBtn.title = `Subtract "${row.word}" from expression`;
      subBtn.addEventListener("click", () => {
        state.terms.push({ word: row.word, sign: -1, weight: 1 });
        onTermsChanged();
      });
      tdActions.append(addBtn, subBtn);

      tr.append(tdRank, tdWord, tdCos, tdL2, tdBar, tdActions);
      els.neighborsTbody.appendChild(tr);
    });

    renderPcaPlot(data.projection_2d);
  }

  function renderPcaPlot(proj) {
    const svg = els.pcaSvg;
    svg.innerHTML = "";
    if (!proj || !proj.points || !proj.points.length) return;

    const [v1, v2] = proj.explained_variance_pct || [0, 0];
    els.pcaVariance.textContent = `2D PCA of active ${engine.dim}d vectors (PC1 ${v1}% · PC2 ${v2}%)`;

    const W = 460;
    const H = 380;
    const pad = 48;

    const xs = proj.points.map((p) => p.x);
    const ys = proj.points.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = Math.max(maxX - minX, 0.25);
    const spanY = Math.max(maxY - minY, 0.25);

    const mapX = (x) => pad + ((x - minX) / spanX) * (W - 2 * pad);
    const mapY = (y) => H - pad - ((y - minY) / spanY) * (H - 2 * pad);

    const ns = "http://www.w3.org/2000/svg";
    const mk = (tag, attrs = {}) => {
      const el = document.createElementNS(ns, tag);
      Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
      return el;
    };

    const zeroX = mapX(0);
    const zeroY = mapY(0);
    if (zeroX >= pad && zeroX <= W - pad) {
      svg.appendChild(
        mk("line", {
          x1: zeroX,
          y1: pad / 2,
          x2: zeroX,
          y2: H - pad / 2,
          stroke: "#DDD8CE",
          "stroke-width": 1,
        })
      );
    }
    if (zeroY >= pad && zeroY <= H - pad) {
      svg.appendChild(
        mk("line", {
          x1: pad / 2,
          y1: zeroY,
          x2: W - pad / 2,
          y2: zeroY,
          stroke: "#DDD8CE",
          "stroke-width": 1,
        })
      );
    }

    const resultant = proj.points.find((p) => p.role === "resultant");
    if (resultant) {
      const rx = mapX(resultant.x);
      const ry = mapY(resultant.y);
      proj.points.forEach((p) => {
        if (p.role === "add" || p.role === "sub") {
          svg.appendChild(
            mk("line", {
              x1: mapX(p.x),
              y1: mapY(p.y),
              x2: rx,
              y2: ry,
              stroke: p.role === "add" ? "#93C5FD" : "#FCA5A5",
              "stroke-width": 1.25,
              "stroke-dasharray": "4 3",
            })
          );
        }
      });
    }

    const placedLabels = [];
    const order = ["neighbor", "add", "sub", "resultant"];
    const sortedPoints = [...proj.points].sort(
      (a, b) => order.indexOf(a.role) - order.indexOf(b.role)
    );

    sortedPoints.forEach((p) => {
      const cx = mapX(p.x);
      const cy = mapY(p.y);

      if (p.role === "resultant") {
        const size = 6;
        svg.appendChild(
          mk("polygon", {
            points: `${cx},${cy - size} ${cx + size},${cy} ${cx},${cy + size} ${cx - size},${cy}`,
            fill: "#1D4ED8",
            stroke: "#FFFFFF",
            "stroke-width": 1.5,
          })
        );
      } else {
        const fill =
          p.role === "add" ? "#1D4ED8" : p.role === "sub" ? "#B91C1C" : "#18181B";
        const r = p.role === "neighbor" ? 4 : 5;
        svg.appendChild(
          mk("circle", {
            cx,
            cy,
            r,
            fill,
            stroke: "#FFFFFF",
            "stroke-width": 1.2,
          })
        );
      }

      const offsets = [
        [8, -7],
        [8, 12],
        [-8, -7],
        [-8, 12],
        [0, -13],
        [0, 17],
      ];
      let chosen = offsets[0];
      for (const [dx, dy] of offsets) {
        const lx = cx + dx;
        const ly = cy + dy;
        const collides = placedLabels.some(
          (b) => Math.abs(b.x - lx) < 54 && Math.abs(b.y - ly) < 13
        );
        if (!collides) {
          chosen = [dx, dy];
          break;
        }
      }

      const lx = cx + chosen[0];
      const ly = cy + chosen[1];
      placedLabels.push({ x: lx, y: ly });

      const textAnchor = chosen[0] < 0 ? "end" : chosen[0] === 0 ? "middle" : "start";
      const label = mk("text", {
        x: Math.max(8, Math.min(W - 8, lx)),
        y: Math.max(14, Math.min(H - 8, ly)),
        "text-anchor": textAnchor,
        "font-family": "IBM Plex Mono, monospace",
        "font-size": p.role === "resultant" ? 11.5 : 10.5,
        "font-weight": p.role === "resultant" || p.role !== "neighbor" ? 600 : 400,
        fill:
          p.role === "add" || p.role === "resultant"
            ? "#1D4ED8"
            : p.role === "sub"
              ? "#B91C1C"
              : "#18181B",
      });
      label.textContent = p.label;
      svg.appendChild(label);
    });
  }

  function onTermsChanged() {
    renderTerms();
    calculate();
  }

  function addWordFromInput(wordOverride = null) {
    const raw = (wordOverride ?? els.newWordInput.value).trim().toLowerCase();
    if (!raw) return;
    state.terms.push({ word: raw, sign: state.newTermSign, weight: 1 });
    els.newWordInput.value = "";
    hideSuggestions();
    onTermsChanged();
  }

  function hideSuggestions() {
    els.suggestList.hidden = true;
    els.suggestList.innerHTML = "";
    els.newWordInput.setAttribute("aria-expanded", "false");
    state.suggestItems = [];
    state.suggestIndex = -1;
  }

  function renderSuggestions(items) {
    state.suggestItems = items;
    state.suggestIndex = -1;
    els.suggestList.innerHTML = "";
    if (!items.length) {
      hideSuggestions();
      return;
    }
    items.forEach((word, i) => {
      const li = document.createElement("li");
      li.role = "option";
      li.textContent = word;
      li.addEventListener("mousedown", (e) => {
        e.preventDefault();
        addWordFromInput(word);
      });
      li.addEventListener("mouseenter", () => {
        state.suggestIndex = i;
        updateSuggestHighlight();
      });
      els.suggestList.appendChild(li);
    });
    els.suggestList.hidden = false;
    els.newWordInput.setAttribute("aria-expanded", "true");
  }

  function updateSuggestHighlight() {
    Array.from(els.suggestList.children).forEach((li, idx) => {
      li.classList.toggle("is-highlighted", idx === state.suggestIndex);
    });
  }

  function updateMetaHeader() {
    els.modelMetaText.textContent =
      `${engine.modelLabel} · ${engine.dim}d · ${engine.words.length.toLocaleString()} words`;
  }

  function updateLoadingProgress(text, pct) {
    els.loadingStatusText.textContent = text;
    els.loadingPctText.textContent = `${pct}%`;
    els.loadingFill.style.width = `${pct}%`;
  }

  // Event wiring
  els.presetList.addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    state.terms = parseExpressionText(btn.dataset.expr);
    onTermsChanged();
  });

  els.quickExprForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const parsed = parseExpressionText(els.quickExprInput.value);
    if (!parsed.length) {
      showError("Type an expression like: king - man + woman");
      return;
    }
    state.terms = parsed;
    onTermsChanged();
  });

  els.newTermSign.addEventListener("click", () => {
    state.newTermSign *= -1;
    const isAdd = state.newTermSign > 0;
    els.newTermSign.textContent = isAdd ? "+" : "−";
    els.newTermSign.classList.toggle("is-add", isAdd);
    els.newTermSign.classList.toggle("is-sub", !isAdd);
  });

  els.addWordBtn.addEventListener("click", () => addWordFromInput());

  els.newWordInput.addEventListener("input", () => {
    const q = els.newWordInput.value.trim();
    if (!q) {
      hideSuggestions();
      return;
    }
    renderSuggestions(engine.suggest(q, 8));
  });

  els.newWordInput.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" && state.suggestItems.length) {
      e.preventDefault();
      state.suggestIndex = (state.suggestIndex + 1) % state.suggestItems.length;
      updateSuggestHighlight();
    } else if (e.key === "ArrowUp" && state.suggestItems.length) {
      e.preventDefault();
      state.suggestIndex =
        (state.suggestIndex - 1 + state.suggestItems.length) % state.suggestItems.length;
      updateSuggestHighlight();
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (state.suggestIndex >= 0 && state.suggestItems[state.suggestIndex]) {
        addWordFromInput(state.suggestItems[state.suggestIndex]);
      } else {
        addWordFromInput();
      }
    } else if (e.key === "Escape") {
      hideSuggestions();
    }
  });

  els.newWordInput.addEventListener("blur", () => {
    setTimeout(hideSuggestions, 120);
  });

  els.kSlider.addEventListener("input", () => {
    state.k = parseInt(els.kSlider.value, 10);
    els.kValue.textContent = String(state.k);
    els.kModeTag.textContent = state.k === 1 ? "1-NN" : "k-NN";
    calculate();
  });

  els.excludeInputs.addEventListener("change", () => {
    state.excludeInputs = els.excludeInputs.checked;
    calculate();
  });

  els.clearBtn.addEventListener("click", () => {
    state.terms = [];
    renderTerms();
    clearError();
    els.resultsSection.style.opacity = "0.45";
    els.formulaEcho.textContent = "—";
    els.normEcho.textContent = "";
    els.topWord.textContent = "—";
    els.topCosine.textContent = "—";
    els.topL2.textContent = "—";
    els.nnComparisonNote.hidden = true;
    els.neighborsTbody.innerHTML = "";
    els.pcaSvg.innerHTML = "";
  });

  els.localGloveFile.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    els.loadingBarWrap.hidden = false;
    els.calculateBtn.disabled = true;
    try {
      await engine.loadFromLocalFile(file, {
        onStatus: updateLoadingProgress,
      });
      updateMetaHeader();
      els.loadingBarWrap.hidden = true;
      els.calculateBtn.disabled = false;
      clearError();
      calculate();
    } catch (err) {
      els.loadingBarWrap.hidden = true;
      els.calculateBtn.disabled = false;
      showError(err.message || "Could not parse local GloVe file.");
    }
  });

  async function init() {
    renderTerms();
    try {
      await engine.loadDefault({ onStatus: updateLoadingProgress });
      updateMetaHeader();
      els.loadingBarWrap.hidden = true;
      els.calculateBtn.disabled = false;
      calculate();
    } catch (err) {
      els.modelMetaText.textContent = "Load failed";
      els.loadingBarWrap.hidden = true;
      showError(
        `Could not download embeddings (${err.message}). If opening index.html via file://, serve the docs/ folder over HTTP or load a local GloVe file.`
      );
    }
  }

  init();
})();
