/**
 * Pure-browser GloVe embedding engine for static hosting (GitHub Pages).
 * Downloads a compact int8-quantized binary pack into the browser session,
 * caches it in IndexedDB, and runs vector arithmetic + k-NN + 2D PCA locally.
 */
(() => {
  const DB_NAME = "word-vector-algebra-cache";
  const DB_VERSION = 1;
  const STORE_NAME = "bundles";
  const CACHE_KEY = "glove-100d-50k-v1";
  const WORD_RE = /^[a-z]+(?:[-'][a-z]+)*$/;

  function openCacheDb() {
    if (!("indexedDB" in window)) return Promise.resolve(null);
    return new Promise((resolve) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    });
  }

  async function readFromDb(key) {
    const db = await openCacheDb();
    if (!db) return null;
    return new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  }

  async function writeToDb(key, value) {
    const db = await openCacheDb();
    if (!db) return;
    return new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  }

  async function fetchBinaryWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch ${url} (${res.status})`);
    }
    const total = parseInt(res.headers.get("content-length") || "0", 10);
    if (!res.body) {
      const buf = await res.arrayBuffer();
      if (onProgress) onProgress(buf.byteLength, buf.byteLength);
      return buf;
    }

    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onProgress) onProgress(received, total);
    }

    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out.buffer;
  }

  function levenshtein(a, b) {
    const m = a.length;
    const n = b.length;
    const dp = new Array(n + 1);
    for (let j = 0; j <= n; j++) dp[j] = j;
    for (let i = 1; i <= m; i++) {
      let prev = dp[0];
      dp[0] = i;
      for (let j = 1; j <= n; j++) {
        const tmp = dp[j];
        dp[j] =
          a[i - 1] === b[j - 1]
            ? prev
            : 1 + Math.min(prev, dp[j], dp[j - 1]);
        prev = tmp;
      }
    }
    return dp[n];
  }

  /**
   * Symmetric Jacobi eigenvalue decomposition for small Gram matrices (m <= 30).
   * Returns eigenvalues and eigenvectors sorted by descending eigenvalue.
   */
  function jacobiEigen(matrix) {
    const n = matrix.length;
    const a = matrix.map((row) => Float64Array.from(row));
    const v = Array.from({ length: n }, (_, i) => {
      const row = new Float64Array(n);
      row[i] = 1;
      return row;
    });

    for (let iter = 0; iter < 80; iter++) {
      let maxVal = 0;
      let p = 0;
      let q = 1;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const absVal = Math.abs(a[i][j]);
          if (absVal > maxVal) {
            maxVal = absVal;
            p = i;
            q = j;
          }
        }
      }
      if (maxVal < 1e-12) break;

      const app = a[p][p];
      const aqq = a[q][q];
      const apq = a[p][q];
      const tau = (aqq - app) / (2 * apq);
      const t =
        tau >= 0
          ? 1 / (tau + Math.sqrt(1 + tau * tau))
          : -1 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t);
      const s = t * c;

      a[p][p] = app - t * apq;
      a[q][q] = aqq + t * apq;
      a[p][q] = 0;
      a[q][p] = 0;

      for (let k = 0; k < n; k++) {
        if (k === p || k === q) continue;
        const akp = a[k][p];
        const akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[p][k] = a[k][p];
        a[k][q] = s * akp + c * akq;
        a[q][k] = a[k][q];
      }

      for (let k = 0; k < n; k++) {
        const vkp = v[k][p];
        const vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }

    const pairs = [];
    for (let i = 0; i < n; i++) {
      pairs.push({
        val: Math.max(0, a[i][i]),
        vec: v.map((row) => row[i]),
      });
    }
    pairs.sort((x, y) => y.val - x.val);
    return pairs;
  }

  class BrowserWordEmbeddingEngine {
    constructor() {
      this.words = [];
      this.wordToIdx = new Map();
      this.vectors = new Float32Array(0);
      this.dim = 100;
      this.modelLabel = "GloVe Wiki + Gigaword 6B (quantized 50k)";
      this.ready = false;
    }

    async loadDefault({ onStatus } = {}) {
      if (onStatus) onStatus("Checking browser cache…", 0);
      const cached = await readFromDb(CACHE_KEY);
      if (cached && cached.words && cached.buffer) {
        if (onStatus) onStatus("Unpacking cached embeddings…", 95);
        this._decodePackedBinary(cached.words, cached.buffer);
        this.modelLabel = "GloVe Wiki + Gigaword 6B (50k · cached)";
        if (onStatus) onStatus("Ready", 100);
        return;
      }

      if (onStatus) onStatus("Downloading vocabulary…", 5);
      const vocabRes = await fetch("./assets/vocab-50k.json");
      if (!vocabRes.ok) {
        throw new Error(`Could not load vocabulary (${vocabRes.status})`);
      }
      const words = await vocabRes.json();

      const buffer = await fetchBinaryWithProgress(
        "./assets/glove100-50k-int8.bin",
        (loaded, total) => {
          const mb = (loaded / 1e6).toFixed(1);
          const totMb = total ? (total / 1e6).toFixed(1) : "5.2";
          const pct = total ? Math.min(92, Math.round((loaded / total) * 85) + 8) : 50;
          if (onStatus) onStatus(`Downloading embeddings (${mb} / ${totMb} MB)…`, pct);
        }
      );

      if (onStatus) onStatus("Dequantizing vectors…", 94);
      this._decodePackedBinary(words, buffer);
      this.modelLabel = "GloVe Wiki + Gigaword 6B (50k · int8)";

      // Persist asynchronously for faster repeat sessions.
      writeToDb(CACHE_KEY, { words, buffer });
      if (onStatus) onStatus("Ready", 100);
    }

    _decodePackedBinary(words, buffer) {
      const view = new DataView(buffer);
      const magic = String.fromCharCode(
        view.getUint8(0),
        view.getUint8(1),
        view.getUint8(2),
        view.getUint8(3)
      );
      if (magic !== "GLV1") {
        throw new Error("Invalid embedding binary header");
      }
      const count = view.getUint32(4, true);
      const dim = view.getUint32(8, true);

      const scalesOffset = 12;
      const quantOffset = scalesOffset + count * 4;
      const scales = new Float32Array(buffer, scalesOffset, count);
      const quantized = new Int8Array(buffer, quantOffset, count * dim);

      const vectors = new Float32Array(count * dim);
      for (let i = 0; i < count; i++) {
        const scale = scales[i] / 127.0;
        const base = i * dim;
        let normSq = 0;
        for (let d = 0; d < dim; d++) {
          const val = quantized[base + d] * scale;
          vectors[base + d] = val;
          normSq += val * val;
        }
        const invNorm = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 0;
        for (let d = 0; d < dim; d++) {
          vectors[base + d] *= invNorm;
        }
      }

      this.words = words.slice(0, count);
      this.wordToIdx = new Map();
      for (let i = 0; i < this.words.length; i++) {
        this.wordToIdx.set(this.words[i], i);
      }
      this.dim = dim;
      this.vectors = vectors;
      this.ready = true;
    }

    async loadFromLocalFile(file, { onStatus, maxWords = 200000 } = {}) {
      let stream = file.stream();
      if (file.name.endsWith(".gz")) {
        if (typeof DecompressionStream === "undefined") {
          throw new Error("This browser does not support DecompressionStream for .gz files.");
        }
        stream = stream.pipeThrough(new DecompressionStream("gzip"));
      }
      const textStream = stream.pipeThrough(new TextDecoderStream());
      const reader = textStream.getReader();

      const words = [];
      const rowChunks = [];
      let dim = 0;
      let leftover = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = leftover + value;
        const lines = chunk.split("\n");
        leftover = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trimEnd();
          if (!trimmed) continue;
          const spaceIdx = trimmed.indexOf(" ");
          if (spaceIdx <= 0) continue;
          const word = trimmed.slice(0, spaceIdx);
          if (!WORD_RE.test(word)) continue;

          const parts = trimmed.slice(spaceIdx + 1).split(" ");
          if (!dim) dim = parts.length;
          if (parts.length !== dim) continue;

          const row = new Float32Array(dim);
          let normSq = 0;
          for (let d = 0; d < dim; d++) {
            const v = parseFloat(parts[d]);
            row[d] = v;
            normSq += v * v;
          }
          const invNorm = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 0;
          for (let d = 0; d < dim; d++) row[d] *= invNorm;

          words.push(word);
          rowChunks.push(row);
          if (words.length >= maxWords) break;
        }

        if (onStatus && words.length % 10000 < 2000) {
          onStatus(`Parsing local embeddings (${words.length.toLocaleString()} words)…`, 60);
        }
        if (words.length >= maxWords) {
          await reader.cancel();
          break;
        }
      }

      if (!words.length || !dim) {
        throw new Error("No valid word vectors found in the selected file.");
      }

      const flat = new Float32Array(words.length * dim);
      for (let i = 0; i < words.length; i++) {
        flat.set(rowChunks[i], i * dim);
      }

      this.words = words;
      this.wordToIdx = new Map();
      for (let i = 0; i < words.length; i++) {
        this.wordToIdx.set(words[i], i);
      }
      this.dim = dim;
      this.vectors = flat;
      this.modelLabel = `Local file (${file.name})`;
      this.ready = true;
      if (onStatus) onStatus("Ready", 100);
    }

    suggest(prefix, limit = 8) {
      const q = prefix.trim().toLowerCase();
      if (!q || !this.ready) return [];
      const results = [];
      const seen = new Set();

      if (this.wordToIdx.has(q)) {
        results.push(q);
        seen.add(q);
      }
      for (let i = 0; i < this.words.length && results.length < limit; i++) {
        const w = this.words[i];
        if (!seen.has(w) && w.startsWith(q)) {
          results.push(w);
          seen.add(w);
        }
      }
      for (let i = 0; i < this.words.length && results.length < limit; i++) {
        const w = this.words[i];
        if (!seen.has(w) && w.includes(q)) {
          results.push(w);
          seen.add(w);
        }
      }
      return results;
    }

    closestHints(word, n = 4) {
      const q = word.toLowerCase();
      const candidates = [];
      const scanLimit = Math.min(this.words.length, 50000);
      for (let i = 0; i < scanLimit; i++) {
        const w = this.words[i];
        if (Math.abs(w.length - q.length) <= 2) {
          const dist = levenshtein(q, w);
          if (dist <= Math.max(2, Math.floor(q.length * 0.4))) {
            candidates.push({ word: w, dist, rank: i });
          }
        }
      }
      candidates.sort((a, b) => a.dist - b.dist || a.rank - b.rank);
      return candidates.slice(0, n).map((c) => c.word);
    }

    arithmetic(terms, k = 8, excludeInputs = true) {
      if (!this.ready) {
        return { ok: false, error: "Embeddings are still loading." };
      }

      const cleanTerms = terms
        .map((t) => ({
          word: t.word.trim().toLowerCase(),
          sign: t.sign >= 0 ? 1 : -1,
          weight: Number(t.weight) || 1,
        }))
        .filter((t) => t.word.length > 0);

      if (!cleanTerms.length) {
        return { ok: false, error: "Add at least one word to calculate." };
      }

      const unknown = [];
      for (const t of cleanTerms) {
        if (!this.wordToIdx.has(t.word)) {
          unknown.push({
            word: t.word,
            suggestions: this.closestHints(t.word),
          });
        }
      }
      if (unknown.length) {
        return {
          ok: false,
          error: "One or more words are outside the loaded vocabulary.",
          unknown_words: unknown,
        };
      }

      const D = this.dim;
      const result = new Float32Array(D);
      const inputIndices = new Set();

      for (const t of cleanTerms) {
        const idx = this.wordToIdx.get(t.word);
        inputIndices.add(idx);
        const factor = t.sign * t.weight;
        const base = idx * D;
        for (let d = 0; d < D; d++) {
          result[d] += factor * this.vectors[base + d];
        }
      }

      let normSq = 0;
      for (let d = 0; d < D; d++) normSq += result[d] * result[d];
      const norm = Math.sqrt(normSq);
      if (norm < 1e-6) {
        return {
          ok: false,
          error:
            "The expression vectors cancelled out to zero (norm ≈ 0). Add another word or change a sign.",
        };
      }

      const resultUnit = new Float32Array(D);
      for (let d = 0; d < D; d++) resultUnit[d] = result[d] / norm;

      const N = this.words.length;
      const kClamped = Math.max(1, Math.min(k, N - (excludeInputs ? inputIndices.size : 0)));

      // Track raw 1-NN without exclusion and top-k heap simultaneously in one pass.
      let rawBestIdx = 0;
      let rawBestSim = -Infinity;
      const topList = [];
      let minTopSim = -Infinity;

      for (let i = 0; i < N; i++) {
        const base = i * D;
        let sim = 0;
        for (let d = 0; d < D; d++) {
          sim += this.vectors[base + d] * resultUnit[d];
        }

        if (sim > rawBestSim) {
          rawBestSim = sim;
          rawBestIdx = i;
        }

        if (excludeInputs && inputIndices.has(i)) continue;

        if (topList.length < kClamped) {
          topList.push({ idx: i, sim });
          if (topList.length === kClamped) {
            topList.sort((a, b) => b.sim - a.sim);
            minTopSim = topList[topList.length - 1].sim;
          }
        } else if (sim > minTopSim) {
          topList[topList.length - 1] = { idx: i, sim };
          topList.sort((a, b) => b.sim - a.sim);
          minTopSim = topList[topList.length - 1].sim;
        }
      }
      topList.sort((a, b) => b.sim - a.sim);

      const neighbors = topList.map((item, idx) => ({
        rank: idx + 1,
        word: this.words[item.idx],
        cosine: Number(item.sim.toFixed(4)),
        euclidean_distance: Number(Math.sqrt(Math.max(0, 2 - 2 * item.sim)).toFixed(4)),
        is_input: inputIndices.has(item.idx),
      }));

      const rawTop1 = {
        word: this.words[rawBestIdx],
        cosine: Number(rawBestSim.toFixed(4)),
        euclidean_distance: Number(Math.sqrt(Math.max(0, 2 - 2 * rawBestSim)).toFixed(4)),
        is_input: inputIndices.has(rawBestIdx),
      };

      const projection = this._projectPca2d(cleanTerms, resultUnit, neighbors);

      return {
        ok: true,
        expression: cleanTerms,
        k: kClamped,
        exclude_inputs: excludeInputs,
        result_norm: Number(norm.toFixed(4)),
        top_result: neighbors[0] || null,
        raw_nn_without_exclusion: rawTop1,
        neighbors,
        projection_2d: projection,
      };
    }

    _projectPca2d(terms, resultUnit, neighbors) {
      const D = this.dim;
      const points = [];
      const seenRoleWord = new Set();

      for (const t of terms) {
        const role = t.sign > 0 ? "add" : "sub";
        const key = `${role}:${t.word}`;
        if (!seenRoleWord.has(key)) {
          seenRoleWord.add(key);
          const idx = this.wordToIdx.get(t.word);
          points.push({
            label: t.word,
            role,
            vec: this.vectors.subarray(idx * D, (idx + 1) * D),
          });
        }
      }

      points.push({ label: "Resultant", role: "resultant", vec: resultUnit });

      const inputWords = new Set(terms.map((t) => t.word));
      for (const nb of neighbors) {
        if (!inputWords.has(nb.word)) {
          const idx = this.wordToIdx.get(nb.word);
          points.push({
            label: nb.word,
            role: "neighbor",
            vec: this.vectors.subarray(idx * D, (idx + 1) * D),
          });
        }
      }

      const m = points.length;
      if (m < 2) {
        return {
          explained_variance_pct: [0, 0],
          points: points.map((p) => ({ label: p.label, role: p.role, x: 0, y: 0 })),
        };
      }

      const mean = new Float64Array(D);
      for (const p of points) {
        for (let d = 0; d < D; d++) mean[d] += p.vec[d] / m;
      }

      const centered = points.map((p) => {
        const c = new Float64Array(D);
        for (let d = 0; d < D; d++) c[d] = p.vec[d] - mean[d];
        return c;
      });

      const gram = Array.from({ length: m }, () => new Float64Array(m));
      let totalVar = 0;
      for (let i = 0; i < m; i++) {
        for (let j = i; j < m; j++) {
          let dot = 0;
          for (let d = 0; d < D; d++) dot += centered[i][d] * centered[j][d];
          gram[i][j] = dot;
          gram[j][i] = dot;
        }
        totalVar += gram[i][i];
      }

      if (totalVar < 1e-12) {
        return {
          explained_variance_pct: [0, 0],
          points: points.map((p) => ({ label: p.label, role: p.role, x: 0, y: 0 })),
        };
      }

      const eig = jacobiEigen(gram);
      const s0 = Math.sqrt(eig[0].val);
      const s1 = eig.length > 1 ? Math.sqrt(eig[1].val) : 0;
      const pct0 = Number(((eig[0].val / totalVar) * 100).toFixed(1));
      const pct1 = eig.length > 1 ? Number(((eig[1].val / totalVar) * 100).toFixed(1)) : 0;

      return {
        explained_variance_pct: [pct0, pct1],
        points: points.map((p, i) => ({
          label: p.label,
          role: p.role,
          x: Number((eig[0].vec[i] * s0).toFixed(4)),
          y: Number((eig.length > 1 ? eig[1].vec[i] * s1 : 0).toFixed(4)),
        })),
      };
    }
  }

  window.BrowserWordEmbeddingEngine = BrowserWordEmbeddingEngine;
})();
