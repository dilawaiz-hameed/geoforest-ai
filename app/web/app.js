(function () {
  "use strict";

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const RM = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const TOKEN_KEY = "geoforest_bearer_token";
  const USER_KEY = "geoforest_username";

  let token = sessionStorage.getItem(TOKEN_KEY) || "";
  let currentUser = sessionStorage.getItem(USER_KEY) || "";
  let healthState = null;
  let healthLatencyMs = 0;
  let samplesCatalog = [];
  let coverageData = null;
  let labSummary = null;
  let selectedAreaId = "indus-hills";

  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("on");
    clearTimeout(toast.h);
    toast.h = setTimeout(() => t.classList.remove("on"), 2400);
  }

  function copyText(text, label) {
    const done = () => toast(label + " copied");
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.cssText = "position:fixed;opacity:0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy") ? done() : toast("Copy blocked by browser.");
      } catch (_e) {
        toast("Copy blocked by browser.");
      }
      ta.remove();
    };
    try {
      navigator.clipboard.writeText(text).then(done, fallback);
    } catch (_e) {
      fallback();
    }
  }

  function downloadFile(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function authFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (token) headers.set("Authorization", "Bearer " + token);
    const resp = await fetch(url, { ...options, headers });
    if (resp.status === 401 && healthState && healthState.auth_required) {
      sessionStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(USER_KEY);
      token = "";
      currentUser = "";
      $("#gate").classList.remove("gone");
      $("#gateErr").textContent = "Session expired or credentials required. Please sign in.";
      throw new Error("Authentication required");
    }
    return resp;
  }

  const sampleImageCache = new Map();
  const thumbUrlCache = new Map();
  const labPatchCache = new Map();
  const THEME_KEY = "geoforest_theme";

  /* Theme toggle (persisted in localStorage, zero pointermove overhead) */
  const root = document.documentElement;
  const savedTheme = localStorage.getItem(THEME_KEY);
  if (savedTheme === "dark" || savedTheme === "light") root.dataset.theme = savedTheme;
  function curTheme() {
    return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function paintTheme() {
    $("#themeTxt").textContent = curTheme() === "dark" ? "Dark" : "Light";
  }
  $("#themeBtn").onclick = () => {
    const next = curTheme() === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem(THEME_KEY, next);
    paintTheme();
  };
  paintTheme();

  /* Router */
  const titles = {
    detect: ["Module 1", "Detect and count"],
    batch: ["Module 2 (M0)", "Batch ingestion"],
    coverage: ["Module 3 (M3)", "Area coverage & sample atlas"],
    lab: ["Module 4", "Training & validation lab"],
    status: ["Module 5", "Service status"],
  };

  function show(view) {
    if (!titles[view]) view = "detect";
    $$(".view").forEach((s) => s.classList.toggle("on", s.id === "v-" + view));
    $$(".nav button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
    $("#crumb").textContent = titles[view][0];
    $("#pageTitle").textContent = titles[view][1];
    if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
    $("#main").scrollTop = 0;
    if (view === "coverage" && !coverageData) loadCoverage();
    if (view === "lab") {
      if (!labSummary) loadLab();
      else {
        drawStage();
        drawBars();
      }
    }
  }
  $$(".nav button").forEach((b) => (b.onclick = () => show(b.dataset.view)));
  addEventListener("hashchange", () => show(location.hash.slice(1)));

  /* Real health + login gate */
  async function loadHealth() {
    const t0 = performance.now();
    try {
      const resp = await fetch("/health");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      healthState = await resp.json();
      healthLatencyMs = Math.round(performance.now() - t0);
      paintHealth();
      return healthState;
    } catch (err) {
      healthState = null;
      $("#sidePillTxt").textContent = "Service unreachable";
      $("#topPillTxt").textContent = "Offline";
      ["#sidePill .dot", "#topPill .dot", "#stDot"].forEach((s) => {
        const el = $(s);
        if (el) el.className = "dot off";
      });
      $("#stTitle").textContent = "Service unreachable";
      $("#detNote").className = "callout bad";
      $("#detNote").innerHTML = "<b>Offline.</b> Could not reach <span class='mono'>/health</span> (" + err.message + ").";
      return null;
    }
  }

  function paintHealth() {
    const h = healthState;
    if (!h) return;
    const real = Boolean(h.is_real_model);
    $("#stubBanner").hidden = real;
    ["#sidePill .dot", "#topPill .dot", "#stDot"].forEach((s) => {
      const el = $(s);
      if (el) el.className = "dot" + (real ? "" : " warn");
    });
    $("#sidePillTxt").textContent = real ? "Online · " + h.detector : "Online · stub detector";
    $("#topPillTxt").textContent =
      (real ? "Real model" : "Stub") + " · " + (h.build_sha || "local").slice(0, 7);

    const signOutBtn = $("#signOut");
    if (h.auth_required) {
      signOutBtn.hidden = false;
      signOutBtn.innerHTML =
        '<svg><use href="#i-out"/></svg>Sign out' + (currentUser ? " (" + currentUser + ")" : "");
    } else {
      signOutBtn.hidden = true;
    }

    const kv = [
      ["status", h.status],
      ["detector", h.detector],
      ["is_real_model", String(real)],
      ["auth_required", String(Boolean(h.auth_required))],
      ["needs_gsd", String(Boolean(h.needs_gsd))],
      ["fixed_tile_size", h.fixed_tile_size ? h.fixed_tile_size + " px" : "flexible"],
      ["api_version", h.version],
      ["build_sha", (h.build_sha || "local").slice(0, 12)],
      ["health_rtt", healthLatencyMs + " ms"],
    ];
    $("#miniKv").innerHTML = kv
      .slice(0, 6)
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
      .join("");
    $("#stKv").innerHTML = kv.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    $("#stTitle").textContent = real
      ? "Service online — " + h.detector
      : "Service online — placeholder stub";

    const noteHtml = real
      ? h.fixed_tile_size
        ? `<b>Fine-tuned detector active (${h.detector}).</b> Trained on US NEON at simulated 0.37 m; tile size locked to ${h.fixed_tile_size} px (40 m at 0.305 m/px) and GSD is required.`
        : `<b>Real pretrained detector active (${h.detector}).</b> Runs live on CPU on the server; counts reconcile across overlapping tiles.`
      : "<b>Pipeline check, not a measurement.</b> The active server runs the lightweight stub detector (e.g. 512 MB free-tier host).";

    const cls = "callout" + (real ? (h.fixed_tile_size ? " warn" : "") : " bad");
    $("#detNote").className = cls;
    $("#detNote").innerHTML = noteHtml;
    $("#stNote").className = cls;
    $("#stNote").innerHTML = noteHtml;

    const tileEl = $("#tile");
    if (h.fixed_tile_size) {
      tileEl.min = Math.min(128, h.fixed_tile_size);
      tileEl.value = h.fixed_tile_size;
      tileEl.disabled = true;
    } else {
      tileEl.disabled = false;
    }
    updParams();
  }

  $("#loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#loginBtn");
    const err = $("#gateErr");
    err.textContent = "";
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span>Signing in';
    try {
      const resp = await fetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("#u").value.trim(), password: $("#p").value }),
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || "Invalid credentials");
      }
      const data = await resp.json();
      token = data.token;
      currentUser = data.username;
      sessionStorage.setItem(TOKEN_KEY, token);
      sessionStorage.setItem(USER_KEY, currentUser);
      $("#p").value = "";
      $("#gate").classList.add("gone");
      paintHealth();
      await initProtectedData();
      toast("Signed in as " + currentUser);
    } catch (ex) {
      err.textContent = ex.message || "Sign-in failed";
    } finally {
      btn.disabled = false;
      btn.textContent = "Sign in";
    }
  });

  $("#signOut").onclick = () => {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(USER_KEY);
    token = "";
    currentUser = "";
    $("#gateErr").textContent = "";
    $("#gate").classList.remove("gone");
    toast("Signed out");
  };
  $("#refreshHealth").onclick = async () => {
    await loadHealth();
    toast("Health refreshed");
  };

  /* Exact tiling.py origins() calculation */
  function tileOrigins(length, tileSize, overlap) {
    if (length <= tileSize) return [0];
    const step = Math.max(1, Math.round(tileSize * (1 - overlap)));
    const n = Math.ceil((length - tileSize) / step) + 1;
    const out = [];
    for (let i = 0; i < n; i++) out.push(Math.min(i * step, length - tileSize));
    return [...new Set(out)];
  }
  function computeTiles(w, h, tileSize, overlap) {
    const xs = tileOrigins(w, tileSize, overlap);
    const ys = tileOrigins(h, tileSize, overlap);
    const list = [];
    for (const y of ys) {
      for (const x of xs) {
        list.push({ x0: x, y0: y, x1: Math.min(w, x + tileSize), y1: Math.min(h, y + tileSize) });
      }
    }
    return list;
  }

  /* MODULE 1: DETECT & COUNT (REAL IMAGES + REAL /detect) */
  const baseCv = $("#base");
  const bctx = baseCv.getContext("2d");
  const overCv = $("#over");
  const octx = overCv.getContext("2d");

  const D = {
    width: 600,
    height: 400,
    rawBlob: null,
    sampleId: null,
    filename: "",
    sampleMeta: null,
    tiles: [],
    detections: [],
    lastResp: null,
    hover: -1,
    running: false,
  };
  let overlayRaf = 0;
  function scheduleOverlay() {
    if (overlayRaf) return;
    overlayRaf = requestAnimationFrame(() => {
      overlayRaf = 0;
      drawOverlay();
    });
  }

  function setStep(name) {
    const order = ["load", "tile", "detect", "merge", "count"];
    const k = order.indexOf(name);
    $$("#stepper span").forEach((el, i) => {
      el.classList.toggle("on", i === k);
      el.classList.toggle("done", i < k);
    });
  }

  function updParams() {
    const T = +$("#tile").value;
    const ov = +$("#ovl").value;
    const iou = +$("#iou").value;
    const gsd = parseFloat($("#gsd").value);
    $("#tileO").textContent = T + " px";
    $("#ovlO").textContent = ov.toFixed(2);
    $("#iouO").textContent = iou.toFixed(2);
    if (healthState && healthState.fixed_tile_size) {
      $("#tileHint").textContent = `Fixed by fine-tuned model: ${healthState.fixed_tile_size} px (40 m at 0.305 m/px)`;
    } else if (!Number.isNaN(gsd) && gsd > 0) {
      $("#tileHint").textContent = `${T} px ≈ ${(T * gsd).toFixed(1)} m at ${gsd.toFixed(3)} m/px`;
    } else {
      $("#tileHint").textContent = `${T} px sliding window`;
    }
    D.tiles = computeTiles(D.width, D.height, T, ov);
    drawOverlay();
  }
  ["tile", "ovl", "iou"].forEach((id) => $("#" + id).addEventListener("input", updParams));
  $("#gsd").addEventListener("input", () => {
    $("#gsdSrc").textContent = "manual";
    updParams();
  });

  function drawOverlay() {
    const c = octx;
    c.clearRect(0, 0, D.width, D.height);
    if ($("#showGrid").checked && (D.rawBlob || D.sampleId)) {
      c.strokeStyle = "rgba(255,255,255,.34)";
      c.lineWidth = Math.max(1, Math.min(2, D.width / 600));
      c.setLineDash([8, 6]);
      for (const t of D.tiles) {
        c.strokeRect(t.x0 + 0.5, t.y0 + 0.5, t.x1 - t.x0 - 1, t.y1 - t.y0 - 1);
      }
      c.setLineDash([]);
    }
    const showScore = $("#showScore").checked;
    const lw = Math.max(1.5, Math.min(3, D.width / 420));
    const fontPx = Math.max(10, Math.min(14, Math.round(D.width / 65)));
    D.detections.forEach((d, idx) => {
      const hi = idx === D.hover;
      c.strokeStyle = hi ? "#ffffff" : "#6dff9e";
      c.lineWidth = hi ? lw * 2.2 : lw;
      c.strokeRect(d.x0, d.y0, d.x1 - d.x0, d.y1 - d.y0);
      if (showScore || hi) {
        c.fillStyle = "rgba(6,24,14,.75)";
        c.fillRect(d.x0, Math.max(0, d.y0 - fontPx - 4), fontPx * 3.1, fontPx + 4);
        c.fillStyle = "#ffffff";
        c.font = `600 ${fontPx}px ui-monospace,monospace`;
        c.fillText(d.score.toFixed(2), d.x0 + 3, Math.max(fontPx, d.y0 - 3));
      }
    });
  }
  $("#showGrid").onchange = drawOverlay;
  $("#showScore").onchange = drawOverlay;

  async function decodeImageBlob(blob) {
    const url = URL.createObjectURL(blob);
    try {
      return await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error("Could not decode image"));
        el.src = url;
      });
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function paintDecodedImage(img) {
    D.width = img.naturalWidth;
    D.height = img.naturalHeight;
    baseCv.width = D.width;
    baseCv.height = D.height;
    overCv.width = D.width;
    overCv.height = D.height;
    bctx.drawImage(img, 0, 0);
  }

  function resetDetectionOutputs() {
    D.detections = [];
    D.lastResp = null;
    D.hover = -1;
    $("#sCount").textContent = "0";
    $("#sRaw").textContent = "0";
    $("#sDup").textContent = "0";
    $("#sTiles").textContent = "0";
    $("#inv").innerHTML =
      '<span class="chip mut">Waiting</span><span>Press Detect &amp; count to run the real server pipeline.</span>';
    $("#elapsed").textContent = "";
    $("#rows").innerHTML =
      '<tr><td colspan="6" style="text-align:center;color:var(--faint);padding:20px">No detection run yet.</td></tr>';
    $("#meta").textContent = "{}";
  }

  async function selectSample(sampleId) {
    const meta = samplesCatalog.find((s) => s.id === sampleId);
    if (!meta) return;
    $$(".sample-card").forEach((c) => c.classList.toggle("active", c.dataset.id === sampleId));
    $("#hudR").textContent = "Loading scene...";
    $("#runBtn").disabled = true;
    try {
      const isTif = /\.tiff?$/i.test(meta.filename);
      let img = sampleImageCache.get(sampleId);
      if (!img) {
        const prevUrl = `/samples/${encodeURIComponent(sampleId)}/image${isTif ? "?preview=true" : ""}`;
        const prevResp = await authFetch(prevUrl);
        if (!prevResp.ok) throw new Error("Failed to load sample");
        img = await decodeImageBlob(await prevResp.blob());
        sampleImageCache.set(sampleId, img);
      }
      paintDecodedImage(img);
      D.rawBlob = null;
      D.sampleId = sampleId;
      D.filename = meta.filename;
      D.sampleMeta = meta;
      resetDetectionOutputs();

      if (meta.gsd_m != null) {
        $("#gsd").value = meta.gsd_m;
        $("#gsdSrc").textContent = isTif ? "GeoTIFF" : "sample";
      } else {
        $("#gsd").value = "";
        $("#gsdSrc").textContent = "unknown";
      }
      $("#sceneTitle").textContent = meta.title;
      $("#sceneSub").textContent = `${meta.area_label} · ${D.width} × ${D.height} px · ${meta.source} (${meta.licence})`;
      $("#hudL").textContent = `${meta.area_label} · ${meta.acquisition_date || "n/a"} · ${meta.licence}`;
      $("#hudR").textContent = `${D.width} × ${D.height} px ready`;

      const noteEl = $("#sceneNote");
      noteEl.style.display = "block";
      noteEl.className = "callout" + (meta.has_ground_truth ? "" : " warn");
      noteEl.innerHTML = `<b>${meta.land_cover}.</b> ${meta.note}`;

      setStep("load");
      $("#runBtn").disabled = false;
      updParams();
    } catch (ex) {
      toast(ex.message || "Could not load sample");
      $("#hudR").textContent = "Load error";
    }
  }

  async function loadUserFile(file) {
    if (!/\.(png|jpe?g|tiff?)$/i.test(file.name)) {
      toast("Unsupported file type — use PNG, JPG, or GeoTIFF");
      return;
    }
    if (file.size > 32 * 1024 * 1024) {
      toast("File exceeds 32 MB limit");
      return;
    }
    $$(".sample-card").forEach((c) => c.classList.remove("active"));
    $("#hudR").textContent = "Reading upload...";
    $("#runBtn").disabled = true;
    try {
      const isTif = /\.tiff?$/i.test(file.name);
      let geoGsd = null;
      let geoCrs = null;
      let bands = "3";
      let dtype = "uint8";

      if (isTif) {
        const fd = new FormData();
        fd.append("file", file, file.name);
        const prevResp = await authFetch("/preview", { method: "POST", body: fd });
        if (!prevResp.ok) {
          const body = await prevResp.json().catch(() => ({}));
          throw new Error(body.detail || "HTTP " + prevResp.status);
        }
        paintDecodedImage(await decodeImageBlob(await prevResp.blob()));
        geoGsd = prevResp.headers.get("X-Geo-GSD");
        geoCrs = prevResp.headers.get("X-Geo-CRS");
        bands = prevResp.headers.get("X-Source-Bands") || "3";
        dtype = prevResp.headers.get("X-Source-Dtype") || "uint8";
      } else {
        // Decode PNG/JPEG directly in the browser (0 ms network round-trip)
        paintDecodedImage(await decodeImageBlob(file));
      }

      D.rawBlob = file;
      D.sampleId = null;
      D.filename = file.name;
      D.sampleMeta = null;
      resetDetectionOutputs();

      if (geoGsd) {
        $("#gsd").value = parseFloat(geoGsd);
        $("#gsdSrc").textContent = "from GeoTIFF";
      } else {
        $("#gsd").value = "";
        $("#gsdSrc").textContent = "manual";
      }
      $("#sceneTitle").textContent = file.name;
      $("#sceneSub").textContent = `Uploaded scene · ${D.width} × ${D.height} px · ${bands} bands (${dtype})` + (geoCrs ? ` · ${geoCrs}` : "");
      $("#hudL").textContent = `User upload · ${(file.size / 1024).toFixed(0)} KB`;
      $("#hudR").textContent = "Uploaded — ready to detect";
      $("#sceneNote").style.display = "none";
      setStep("load");
      $("#runBtn").disabled = false;
      updParams();
    } catch (ex) {
      toast(ex.message || "Could not load file");
      $("#hudR").textContent = "Upload error";
    }
  }

  function renderSampleStrip(areaFilter = "all") {
    const items = samplesCatalog.filter(
      (s) => s.recommended_for && s.recommended_for.includes("detect") && (areaFilter === "all" || s.area === areaFilter)
    );
    $("#sampleStrip").innerHTML = items
      .map(
        (s) => `
      <button type="button" class="sample-card${D.sampleMeta && D.sampleMeta.id === s.id ? " active" : ""}" data-id="${s.id}">
        <b>${s.title}</b>
        <span>${s.area_label} · ${s.width}×${s.height}</span>
        <div class="tag-row">
          <span class="chip${s.area === "swat" ? " warn" : s.area === "neon" ? "" : " mut"}">${s.land_cover}</span>
          ${s.gsd_m ? `<span class="chip mut mono">${s.gsd_m} m</span>` : ""}
        </div>
      </button>`
      )
      .join("");
    $$(".sample-card", $("#sampleStrip")).forEach((btn) => {
      btn.onclick = () => selectSample(btn.dataset.id);
    });
  }

  $$("#areaFilter button").forEach((b) => {
    b.onclick = () => {
      $$("#areaFilter button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderSampleStrip(b.dataset.area);
    };
  });

  async function runDetect() {
    if (D.running || (!D.rawBlob && !D.sampleId)) return;
    D.running = true;
    const btn = $("#runBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span>Detecting...';
    setStep("tile");
    $("#hudR").textContent = D.sampleId ? "Running detection on server..." : "Uploading & running detection...";
    $("#inv").innerHTML = '<span class="chip mut"><span class="spinner"></span>Running real pipeline on server</span>';

    try {
      const params = new URLSearchParams({
        tile_size: String(+$("#tile").value),
        overlap: String(+$("#ovl").value),
        iou_threshold: String(+$("#iou").value),
      });
      const gsdVal = parseFloat($("#gsd").value);
      if (!Number.isNaN(gsdVal) && gsdVal > 0) params.set("gsd", String(gsdVal));

      setStep("detect");
      let resp;
      if (D.sampleId) {
        resp = await authFetch(
          `/samples/${encodeURIComponent(D.sampleId)}/detect?` + params.toString(),
          { method: "POST" }
        );
      } else {
        const fd = new FormData();
        fd.append("file", D.rawBlob, D.filename || "scene.png");
        resp = await authFetch("/detect?" + params.toString(), { method: "POST", body: fd });
      }
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || "HTTP " + resp.status);
      }
      setStep("merge");
      const data = await resp.json();
      D.lastResp = data;
      D.detections = data.detections || [];
      D.tiles = computeTiles(data.scene_width, data.scene_height, data.tile_size, data.overlap);
      setStep("count");

      $("#sCount").textContent = data.count;
      $("#sRaw").textContent = data.raw_count;
      $("#sDup").textContent = data.duplicates_removed;
      $("#sTiles").textContent = data.tile_count;

      const ok = data.count + data.duplicates_removed === data.raw_count;
      $("#inv").innerHTML = `<span class="chip ${ok ? "" : "bad"}">${ok ? "Invariant passed" : "Check failed"}</span><span class="mono">count ${data.count} + duplicates_removed ${data.duplicates_removed} = raw_count ${data.raw_count}</span>`;
      $("#elapsed").textContent = `elapsed ${data.elapsed_s.toFixed(2)} s | ${data.detector_name}${data.is_real_model ? "" : " | PLACEHOLDER"}`;
      $("#hudR").textContent = `${data.count} trees · ${data.elapsed_s.toFixed(2)} s`;

      if (D.detections.length === 0) {
        $("#rows").innerHTML =
          '<tr><td colspan="6" style="text-align:center;color:var(--faint);padding:20px">0 detections above threshold.</td></tr>';
      } else {
        $("#rows").innerHTML = D.detections
          .map(
            (d, i) => `<tr data-i="${i}"><td>${d.id}</td><td class="mono">${d.x0.toFixed(1)}</td><td class="mono">${d.y0.toFixed(1)}</td><td class="mono">${d.x1.toFixed(1)}</td><td class="mono">${d.y1.toFixed(1)}</td><td class="mono">${d.score.toFixed(3)}</td></tr>`
          )
          .join("");
      }

      const metaCopy = { ...data };
      delete metaCopy.detections;
      metaCopy.scene = D.filename;
      metaCopy.build_sha = healthState ? healthState.build_sha : "local";
      $("#meta").textContent = JSON.stringify(metaCopy, null, 2);
      drawOverlay();
      toast(`Counted ${data.count} crowns (${data.duplicates_removed} merged)`);
    } catch (ex) {
      $("#inv").innerHTML = `<span class="chip bad">Error</span><span>${ex.message}</span>`;
      $("#hudR").textContent = "Detection failed";
      toast(ex.message || "Detection failed");
    } finally {
      D.running = false;
      btn.disabled = false;
      btn.innerHTML = '<svg><use href="#i-play"/></svg>Detect &amp; count';
    }
  }

  $("#runBtn").onclick = runDetect;
  $("#rows").addEventListener("mouseover", (e) => {
    const tr = e.target.closest("tr[data-i]");
    const next = tr ? +tr.dataset.i : -1;
    if (next !== D.hover) {
      D.hover = next;
      scheduleOverlay();
    }
  });
  $("#rows").addEventListener("mouseleave", () => {
    if (D.hover !== -1) {
      D.hover = -1;
      scheduleOverlay();
    }
  });

  function buildCsv() {
    if (!D.lastResp) return "";
    return (
      "id,x0,y0,x1,y1,score\n" +
      D.detections
        .map((d) => `${d.id},${d.x0.toFixed(1)},${d.y0.toFixed(1)},${d.x1.toFixed(1)},${d.y1.toFixed(1)},${d.score.toFixed(4)}`)
        .join("\n")
    );
  }
  $("#copyCsv").onclick = () => {
    const csv = buildCsv();
    if (!csv) return toast("Run detection first");
    copyText(csv, "CSV");
  };
  $("#dlCsv").onclick = () => {
    const csv = buildCsv();
    if (!csv) return toast("Run detection first");
    const stem = (D.filename || "geoforest").replace(/\.[^.]+$/, "");
    downloadFile(csv, stem + "_detections.csv", "text/csv;charset=utf-8");
  };
  $("#copyMeta").onclick = () => copyText($("#meta").textContent, "Run metadata");

  /* Drag-and-drop single scene */
  const drop = $("#drop");
  const fileIn = $("#file");
  drop.onclick = (e) => {
    if (e.target !== fileIn) fileIn.click();
  };
  drop.onkeydown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileIn.click();
    }
  };
  fileIn.onchange = () => fileIn.files[0] && loadUserFile(fileIn.files[0]);
  ["dragover", "dragenter"].forEach((ev) =>
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.remove("over");
    })
  );
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) loadUserFile(f);
  });

  /* MODULE 2: REAL M0 BATCH INGESTION */
  let batchArea = "all";
  let lastManifest = "";
  $$("#batchAreaSeg button").forEach((b) => {
    b.onclick = () => {
      $$("#batchAreaSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      batchArea = b.dataset.barea;
    };
  });

  async function runBatch(uploadedFiles = null) {
    const btn = $("#batchRun");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span>Ingesting...';
    $("#batchMsg").textContent = "Running real Module M0 ingestion on server...";

    try {
      const params = new URLSearchParams({
        include_edge_cases: String($("#batchEdge").checked),
        run_detection: String($("#batchDetect").checked),
      });
      let opts = { method: "POST" };
      if (uploadedFiles && uploadedFiles.length) {
        const fd = new FormData();
        for (const f of uploadedFiles) fd.append("files", f, f.name);
        opts.body = fd;
      } else {
        params.set("area", batchArea);
      }

      const resp = await authFetch("/batch/ingest?" + params.toString(), opts);
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || "HTTP " + resp.status);
      }
      const data = await resp.json();
      const s = data.summary;
      $("#bTot").textContent = s.total;
      $("#bAcc").textContent = s.accepted;
      $("#bNorm").textContent = s.normalised;
      $("#bRej").textContent = s.rejected;
      $("#batchMsg").textContent = `Completed: ${s.accepted} accepted (${s.normalised} normalised to 8-bit RGB), ${s.rejected} rejected.`;

      $("#batchRows").innerHTML = data.items
        .map((r) => {
          const badge =
            r.status === "accepted"
              ? '<span class="chip">Accepted</span>'
              : r.status === "normalised"
              ? '<span class="chip warn">Normalised -> 8-bit RGB</span>'
              : `<span class="chip bad">Rejected: ${r.reason || "invalid"}</span>`;
          const countPart = r.count != null ? ` · <b>${r.count} trees</b>` : "";
          const size = r.width && r.height ? `${r.width}×${r.height}` : "-";
          const bd = r.bands != null ? `${r.bands} ch · ${r.dtype}` : "-";
          return `<tr>
            <td class="mono">${r.file}</td>
            <td class="mono">${size}</td>
            <td>${bd}</td>
            <td class="mono">${r.crs || "-"}</td>
            <td class="mono">${r.gsd_m != null ? Number(r.gsd_m).toFixed(3) : "-"}</td>
            <td class="mono">${r.sha256 || "-"}</td>
            <td>${badge}${countPart}</td>
          </tr>`;
        })
        .join("");

      lastManifest = data.manifest_jsonl || "";
      $("#manifest").textContent = lastManifest || "(no accepted scenes in manifest)";
      toast(`Batch complete: ${s.accepted}/${s.total} accepted`);
    } catch (ex) {
      $("#batchMsg").textContent = "Error: " + ex.message;
      toast(ex.message || "Batch failed");
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<svg><use href="#i-play"/></svg>Run M0 batch on area pack';
    }
  }

  $("#batchRun").onclick = () => runBatch(null);
  $("#copyMan").onclick = () => {
    if (!lastManifest) return toast("Run ingestion first");
    copyText(lastManifest, "JSONL manifest");
  };
  $("#dlMan").onclick = () => {
    if (!lastManifest) return toast("Run ingestion first");
    downloadFile(lastManifest + "\n", "geoforest_provenance_manifest.jsonl", "application/x-ndjson");
  };

  const bDrop = $("#batchDrop");
  const bFile = $("#batchFiles");
  bDrop.onclick = (e) => {
    if (e.target !== bFile) bFile.click();
  };
  bFile.onchange = () => bFile.files.length && runBatch(bFile.files);
  ["dragover", "dragenter"].forEach((ev) =>
    bDrop.addEventListener(ev, (e) => {
      e.preventDefault();
      bDrop.classList.add("over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    bDrop.addEventListener(ev, (e) => {
      e.preventDefault();
      bDrop.classList.remove("over");
    })
  );
  bDrop.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) runBatch(e.dataTransfer.files);
  });

  /* MODULE 3: AREA COVERAGE & SAMPLE ATLAS */
  async function loadCoverage() {
    try {
      const resp = await authFetch("/coverage");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      coverageData = await resp.json();
      renderCoverage();
    } catch (ex) {
      toast("Failed to load coverage: " + ex.message);
    }
  }

  function renderCoverage() {
    if (!coverageData) return;
    const t = coverageData.totals;
    $("#cCells").textContent = t.cells.toLocaleString();
    $("#cTrees").textContent = t.trees.toLocaleString();
    $("#cBlocks").textContent = t.blocks;
    $("#cS2").textContent = t.cells_with_sentinel2.toLocaleString();

    /* Crisp Northern Pakistan schematic geospatial coverage map (accurate relative lon/lat projection) */
    const pins = [
      { id: "dir", label: "Dir (0 cells · FYP-2)", x: 165, y: 120, color: "#9aa8a0", r: 11 },
      { id: "swat", label: "Swat Valley (70,000 cells)", x: 295, y: 115, color: "#f0b64a", r: 17 },
      { id: "indus-hills", label: "Indus Hills (79,892 cells · m1-m8)", x: 470, y: 92, color: "#4fd493", r: 19 },
      { id: "galiyat-margalla", label: "Galiyat / Margalla (no sharp VHR)", x: 495, y: 235, color: "#ff7a70", r: 11 },
      { id: "neon", label: "US NEON Benchmark (38 plots)", x: 705, y: 155, color: "#3cc9c4", r: 16 },
    ];

    $("#covMap").innerHTML = `
      <svg viewBox="0 0 820 290" role="img" aria-label="Study area coverage schematic map">
        <defs>
          <linearGradient id="mg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1d563c" stop-opacity=".4"/><stop offset="100%" stop-color="#0b2217" stop-opacity=".1"/></linearGradient>
        </defs>
        <rect x="8" y="8" width="585" height="274" rx="16" fill="url(#mg)" stroke="rgba(255,255,255,.14)"/>
        <text x="24" y="34" fill="rgba(232,245,238,.78)" font-size="12" font-weight="700" letter-spacing="1.2">NORTHERN PAKISTAN STUDY CORRIDOR (33.8°N – 35.6°N, 71.6°E – 73.6°E)</text>
        <path d="M55,145 Q180,60 320,82 T555,70 L565,248 Q420,258 290,220 T65,235 Z" fill="rgba(79,212,147,.07)" stroke="rgba(79,212,147,.25)" stroke-dasharray="5 4"/>
        <path d="M525,36 Q465,110 420,165 T360,270" fill="none" stroke="rgba(111,208,211,.35)" stroke-width="2.5"/>
        <text x="372" y="264" fill="rgba(111,208,211,.65)" font-size="10.5">Indus / Swat river valleys</text>
        <rect x="610" y="8" width="202" height="274" rx="16" fill="rgba(60,201,196,.08)" stroke="rgba(60,201,196,.25)"/>
        <text x="626" y="34" fill="rgba(232,245,238,.78)" font-size="11.5" font-weight="700" letter-spacing="1">REFERENCE BENCHMARK</text>
        <text x="626" y="54" fill="rgba(155,184,169,.85)" font-size="11">NeonTreeEvaluation (US)</text>
        <text x="626" y="70" fill="rgba(155,184,169,.85)" font-size="11">38 plots · 1,779 crowns</text>
        ${pins
          .map(
            (p) => `
          <g class="map-pin" data-area="${p.id}">
            <circle cx="${p.x}" cy="${p.y}" r="${p.r + 7}" fill="${p.color}" opacity=".18"/>
            <circle cx="${p.x}" cy="${p.y}" r="${p.r}" fill="${p.color}" stroke="#ffffff" stroke-width="${selectedAreaId === p.id ? 3 : 1.5}"/>
            <text x="${p.x}" y="${p.y + p.r + 16}" text-anchor="middle" fill="#e8f5ee" font-size="11.5" font-weight="650">${p.label}</text>
          </g>`
          )
          .join("")}
      </svg>`;

    $$(".map-pin", $("#covMap")).forEach((g) => {
      g.onclick = () => selectArea(g.dataset.area);
    });

    $("#areaCards").innerHTML = coverageData.areas
      .map((a) => {
        const chipCls =
          a.status === "covered_and_evaluated" || a.status === "benchmark"
            ? ""
            : a.status === "covered_unverified"
            ? " warn"
            : " bad";
        return `<div class="area-card${selectedAreaId === a.id ? " active" : ""}" data-area="${a.id}">
          <span class="chip${chipCls}">${a.status_label}</span>
          <h4>${a.name}</h4>
          <p>${a.cells > 0 ? a.cells.toLocaleString() + " Sentinel-2 cells · " + a.blocks + " blocks" : a.status === "benchmark" ? a.blocks + " annotated US plots" : "0 cells in FYP-1"}</p>
          <p style="margin-top:4px">${a.sample_ids.length} bundled test sample${a.sample_ids.length === 1 ? "" : "s"}</p>
        </div>`;
      })
      .join("");
    $$(".area-card", $("#areaCards")).forEach((el) => {
      el.onclick = () => selectArea(el.dataset.area);
    });

    selectArea(selectedAreaId);
  }

  async function selectArea(areaId) {
    selectedAreaId = areaId;
    $$(".area-card").forEach((el) => el.classList.toggle("active", el.dataset.area === areaId));
    const area = coverageData.areas.find((a) => a.id === areaId);
    if (!area) return;

    const chipCls =
      area.status === "covered_and_evaluated" || area.status === "benchmark"
        ? ""
        : area.status === "covered_unverified"
        ? " warn"
        : " bad";
    $("#areaDetail").innerHTML = `
      <span class="chip${chipCls}">${area.status_label}</span>
      <h3 style="margin-top:8px">${area.name}</h3>
      <dl class="kv">
        <dt>Coordinates</dt><dd>${area.lat.toFixed(2)}°N, ${area.lon.toFixed(2)}°E</dd>
        <dt>Sentinel-2 cells</dt><dd>${area.cells.toLocaleString()}</dd>
        <dt>Blocks / plots</dt><dd>${area.blocks}</dd>
        <dt>VHR imagery</dt><dd>${area.vhr_source}</dd>
        <dt>Licence</dt><dd>${area.licence}</dd>
        <dt>Hand labels</dt><dd>${area.hand_labels}</dd>
        ${area.detector_f1 != null ? `<dt>Original F1</dt><dd>${area.detector_f1.toFixed(2)}</dd>` : ""}
        ${area.finetuned_f1 != null ? `<dt>Fine-tuned F1</dt><dd>${area.finetuned_f1.toFixed(2)}</dd>` : ""}
      </dl>
      <div class="callout${chipCls} mt"><b>Honest scope note.</b> ${area.caveat}</div>
    `;

    const areaSamples = samplesCatalog.filter((s) => s.area === areaId);
    $("#atlasTitle").textContent = `${area.name} — Test Samples (${areaSamples.length})`;
    $("#atlasSub").textContent =
      areaSamples.length > 0
        ? "Real images bundled in the repository — click any card to load it directly into Detect & Count."
        : "No VHR imagery available for this area in FYP-1 (tracked honestly for FYP-2 acquisition).";

    if (!areaSamples.length) {
      $("#atlasGrid").innerHTML =
        '<div class="callout bad" style="grid-column:1/-1"><b>Coverage gap recorded.</b> No sample images exist for this area yet; see FYP-2 acquisition plan in Training Lab.</div>';
      return;
    }

    $("#atlasGrid").innerHTML = areaSamples
      .map(
        (s) => `
      <div class="thumb-card">
        <img data-sample-thumb="${s.id}" alt="${s.title}">
        <div class="tc-body">
          <b>${s.title}</b>
          <span>${s.land_cover} · ${s.width}×${s.height} · ${s.gsd_m || "?"} m</span>
          <button type="button" class="btn mt" style="padding:6px 10px;font-size:12px;margin-top:auto" data-open-sample="${s.id}">Open in Detect</button>
        </div>
      </div>`
      )
      .join("");

    $$("[data-open-sample]", $("#atlasGrid")).forEach((btn) => {
      btn.onclick = async () => {
        show("detect");
        await selectSample(btn.dataset.openSample);
      };
    });

    for (const img of $$("[data-sample-thumb]", $("#atlasGrid"))) {
      const sid = img.dataset.sampleThumb;
      if (thumbUrlCache.has(sid)) {
        img.src = thumbUrlCache.get(sid);
        continue;
      }
      authFetch(`/samples/${encodeURIComponent(sid)}/image?thumb=true`)
        .then((r) => (r.ok ? r.blob() : null))
        .then((blob) => {
          if (blob) {
            const url = URL.createObjectURL(blob);
            thumbUrlCache.set(sid, url);
            img.src = url;
          }
        })
        .catch(() => {});
    }
  }

  /* MODULE 4: TRAINING LAB (REAL CSVs + REAL m1-m8 BLIND-COUNT LAB) */
  let stage = 1;
  let dsKey = "neon";

  async function loadLab() {
    try {
      const resp = await authFetch("/lab/summary");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      labSummary = await resp.json();
      drawStage();
      drawBars();
      await loadRealPatch($("#patchPick").value);
    } catch (ex) {
      toast("Failed to load lab summary: " + ex.message);
    }
  }

  function getStages() {
    const lt = labSummary ? labSummary.label_transfer : { cells: 149892, blocks: 60, trees: 189442 };
    const n = labSummary ? labSummary.neon : { plots: 38, orig_037_f1: 0.5, ft_037_f1: 0.68, orig_010_centre_f1: 0.7, ft_037_iou04_f1: 0.67 };
    return [
      {
        k: "Sentinel-2",
        t: "Sentinel-2 cross-resolution label transfer",
        p: "Weak labels from pretrained DeepForest on Maxar VHR tiles transferred onto the 10 m Sentinel-2 grid (FR19–FR21, SC5).",
        li: [
          `${lt.cells.toLocaleString()} cells across ${lt.blocks} blocks (${lt.trees.toLocaleString()} detected trees)`,
          `79,892 cells in Indus Hills + 70,000 in Swat (144,892 matched with Sentinel-2 L2A)`,
          "Weak detector labels, not ground truth — density model beats NDVI is FYP-2 SC6",
        ],
        vis: "blocks",
      },
      {
        k: "NEON benchmark",
        t: "US NEON benchmark & 0.37 m fine-tune",
        p: `${n.plots} annotated US plots (1,779 crowns) downsampled to simulated 0.37 m; fine-tuned 10 epochs on Kaggle GPU.`,
        li: [
          `Original DeepForest at 0.37 m: F1 ${n.orig_037_f1.toFixed(2)}`,
          `Fine-tuned DeepForest at 0.37 m: F1 ${n.ft_037_f1.toFixed(2)} (strict IoU 0.4 F1 ${n.ft_037_iou04_f1.toFixed(2)})`,
          `Native 0.10 m reference: F1 ${n.orig_010_centre_f1.toFixed(2)} (centre) / 0.69 (IoU 0.4)`,
        ],
        vis: "neon",
        ds: "neon",
      },
      {
        k: "Pakistan hills",
        t: "Pakistan hill patches (m1–m8) domain shift",
        p: "Eight 40 m × 40 m Maxar patches (~0.36 m) hand-counted by two team members. The US fine-tune did not transfer.",
        li: [
          "Original DeepForest: F1 0.45 (vs Abeer) / 0.44 (vs Nashwa)",
          "US Fine-tuned DeepForest: F1 0.41 / 0.44 (worse despite matching total counts)",
          "No hand-labelled accuracy figure exists for Swat; no Dir imagery yet",
        ],
        vis: "pak",
        ds: "pak",
      },
      {
        k: "Occlusion & humans",
        t: "Blind human labelling & canopy occlusion",
        p: "Two team members counted m1–m8 independently (m5–m8 blind without suggestions). Dense crowns impose a physical ceiling.",
        li: [
          "Sparse/open m1–m4: human agreement F1 0.78; DeepForest F1 0.47 / 0.44",
          "Dense m5–m8: human agreement drops to F1 0.58; detector precision falls to 0.37–0.39",
          "Try counting any real patch m1–m8 blind in the interactive lab below",
        ],
        vis: "pak2",
        ds: "strata",
      },
      {
        k: "Next: FYP-2",
        t: "FYP-2 continuation plan",
        p: "The bottleneck is local ground-truth data and agreed annotation rules, not larger detectors.",
        li: [
          "Train M4 Sentinel-2 density model vs. NDVI baseline on spatially blocked splits (SC6)",
          "Expand two-person blind local annotations (including Swat/Dir) & local fine-tuning",
          "Deliver M5 multitemporal forest cover mapping & RESOLVE operational user testing",
        ],
        vis: "next",
      },
    ];
  }

  function visHTML(v) {
    if (v === "blocks") {
      return (
        `<div class="eyebrow" style="margin-bottom:8px">60 label-transfer blocks (32 Indus Hills + 28 Swat = 149,892 cells)</div><div class="blocks">` +
        Array.from({ length: 60 }, (_, i) => `<i style="--v:${18 + ((i * 29) % 68)}"></i>`).join("") +
        `</div>`
      );
    }
    if (v === "neon") {
      return (
        `<div class="eyebrow" style="margin-bottom:8px">38 US NEON evaluation plots (fine-tuned improves 36 of 38)</div><div class="blocks">` +
        Array.from({ length: 38 }, (_, i) => `<i style="--v:${i < 36 ? 78 : 22}"></i>`).join("") +
        `</div>`
      );
    }
    if (v === "pak" || v === "pak2") {
      const h = v === "pak2";
      const counts = labSummary ? labSummary.pakistan_hills.patch_counts : {};
      return (
        `<div class="eyebrow" style="margin-bottom:8px">${h ? "Click any patch to load in Blind-Count Lab below" : "Eight real 40 m Indus Hill patches (click to inspect)"}</div><div class="patches">` +
        [1, 2, 3, 4, 5, 6, 7, 8]
          .map((n) => {
            const pid = "m" + n;
            const c = counts[pid] || {};
            const bg =
              n <= 4
                ? "radial-gradient(circle at 30% 30%,#2fa36b,#14573a)"
                : "radial-gradient(circle at 30% 30%,#c79a3a,#6d4f12)";
            return `<button type="button" data-jump-patch="${pid}" style="background:${bg}"><span>${pid}<small>${c.abeer || "?"}/${c.nashwa || "?"}</small></span></button>`;
          })
          .join("") +
        `</div>`
      );
    }
    return `<div class="eyebrow" style="margin-bottom:8px">FYP-2 milestones</div><div class="row">${["M4 Density vs NDVI (SC6)", "Local blind labels", "M5 Cover mapping", "RESOLVE user test"]
      .map((x) => `<span class="chip">${x}</span>`)
      .join("")}</div>`;
  }

  function drawStage() {
    const stages = getStages();
    const s = stages[stage - 1];
    $("#stage").innerHTML = `<div><div class="eyebrow">Stage ${stage}</div><h3>${s.t}</h3><p>${s.p}</p><ul>${s.li
      .map((l) => `<li>${l}</li>`)
      .join("")}</ul></div><div class="vis">${visHTML(s.vis)}</div>`;
    $("#stageChip").textContent = `Stage ${stage} of 5`;
    const tl = $("#tl");
    tl.setAttribute("aria-valuenow", String(stage));
    $("#tlFill").style.width = ((stage - 1) / 4) * 100 + "%";
    $$(".tl-node", tl).forEach((n, i) => {
      n.classList.toggle("cur", i + 1 === stage);
      n.classList.toggle("past", i + 1 < stage);
    });
    $$(".tl-lab", tl).forEach((n, i) => n.classList.toggle("cur", i + 1 === stage));
    $$("[data-jump-patch]", $("#stage")).forEach((btn) => {
      btn.onclick = () => {
        $("#patchPick").value = btn.dataset.jumpPatch;
        loadRealPatch(btn.dataset.jumpPatch);
        $("#lblCv").scrollIntoView({ behavior: "smooth", block: "center" });
      };
    });
  }

  (function buildTl() {
    const tl = $("#tl");
    const labels = ["Sentinel-2", "NEON benchmark", "Pakistan hills", "Occlusion & humans", "Next: FYP-2"];
    labels.forEach((lab, i) => {
      const x = (i / 4) * 100;
      tl.insertAdjacentHTML(
        "beforeend",
        `<div class="tl-node" style="left:${x}%" data-n="${i + 1}">${i + 1}</div><div class="tl-lab" style="left:${x}%">${lab}</div>`
      );
    });
    function pick(e) {
      const r = tl.getBoundingClientRect();
      const f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      setStage(Math.round(f * 4) + 1);
    }
    let drag = false;
    tl.addEventListener("pointerdown", (e) => {
      drag = true;
      tl.setPointerCapture(e.pointerId);
      pick(e);
    });
    tl.addEventListener("pointermove", (e) => {
      if (drag) pick(e);
    });
    tl.addEventListener("pointerup", () => (drag = false));
    tl.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowUp") {
        e.preventDefault();
        setStage(stage + 1);
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
        e.preventDefault();
        setStage(stage - 1);
      }
    });
  })();

  function setStage(n) {
    n = Math.max(1, Math.min(5, n));
    if (n === stage) return;
    stage = n;
    drawStage();
    const ds = getStages()[n - 1].ds;
    if (ds) setDs(ds);
  }

  function getDatasets() {
    const n = labSummary ? labSummary.neon : { orig_037_f1: 0.5, ft_037_f1: 0.68, ft_037_iou04_f1: 0.67, orig_010_iou04_f1: 0.69 };
    const p = labSummary ? labSummary.pakistan_hills : { orig_f1_vs_abeer: 0.45, ft_f1_vs_abeer: 0.41, dark_spot_f1_vs_abeer: 0.23 };
    return {
      neon: {
        bars: [
          ["Original 0.37 m", n.orig_037_f1, "var(--muted)"],
          ["Fine-tuned 0.37 m (centre)", n.ft_037_f1, "var(--accent)"],
          ["Fine-tuned 0.37 m (IoU 0.4)", n.ft_037_iou04_f1, "var(--accent-2)"],
          ["Original 0.10 m (IoU 0.4)", n.orig_010_iou04_f1, "var(--accent-2)", "ref"],
        ],
        delta: "+0.18 F1",
        dc: "var(--good)",
        dt: "Fine-tuning lifts 38-plot US NEON F1 from 0.50 to 0.68 (IoU 0.4 F1 0.67), nearly matching native 0.10 m imagery (0.69).",
        note: "<b>Committed evidence.</b> Computed from results/finetune_neon_summary.csv &amp; results/neon_deepforest*.csv.",
      },
      pak: {
        bars: [
          ["Dark-spot baseline", p.dark_spot_f1_vs_abeer, "var(--faint)"],
          ["Original DeepForest", p.orig_f1_vs_abeer, "var(--muted)"],
          ["US Fine-tuned DeepForest", p.ft_f1_vs_abeer, "var(--warn)"],
        ],
        delta: "-0.04 F1",
        dc: "var(--bad)",
        dt: "On 8 Indus Hill patches (m1–m8, Maxar ~0.36 m), the US fine-tune drops from 0.45 to 0.41 against Abeer (0.44 vs Nashwa).",
        note: "<b>Negative transfer documented honestly.</b> No method reached F1 0.7 on local hill terrain.",
      },
      strata: {
        bars: [
          ["Sparse/Open (m1–m4) Human", 0.78, "var(--accent)"],
          ["Sparse/Open (m1–m4) DeepForest", 0.47, "var(--accent-2)"],
          ["Dense (m5–m8) Human", 0.58, "var(--warn)"],
          ["Dense (m5–m8) DeepForest", 0.44, "var(--bad)"],
        ],
        delta: "0.78 → 0.58",
        dc: "var(--warn)",
        dt: "Stratifying by canopy density (P4, W10) shows even human agreement falls by 0.20 F1 on closed dense hill canopies.",
        note: "<b>Physical occlusion limit.</b> Individual crown separation degrades sharply in dense shadowed hill canopy.",
      },
      human: {
        bars: [
          ["Abeer vs Nashwa (m1–m4)", 0.78, "var(--accent)"],
          ["Abeer vs Nashwa (m5–m8)", 0.58, "var(--warn)"],
        ],
        delta: "0.78 / 0.58",
        dc: "var(--text)",
        dt: "Abeer marked 255 crowns and Nashwa marked 228 crowns across m1–m8 (m5–m8 counted blind without proposals).",
        note: "<b>Proposed rule for FYP-2.</b> Patches where two human labellers disagree below F1 0.70 are reported as not countable at 0.36 m.",
      },
    };
  }

  function setDs(k) {
    dsKey = k;
    $$("#dsSeg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.ds === k)));
    drawBars();
  }
  $$("#dsSeg button").forEach((b) => (b.onclick = () => setDs(b.dataset.ds)));

  function drawBars() {
    const d = getDatasets()[dsKey];
    let h = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => (h += `<div class="gl" style="bottom:${v * 100}%"><span>${v.toFixed(2)}</span></div>`));
    d.bars.forEach(
      ([_l, v, c, cls]) =>
        (h += `<div class="bar ${cls || ""}" style="--c:${c}"><div class="val">${v.toFixed(2)}</div><div class="col" data-h="${v * 100}"></div></div>`)
    );
    const el = $("#bars");
    el.innerHTML = h;
    $("#barLabels").innerHTML = d.bars.map((b) => `<div>${b[0]}</div>`).join("");
    requestAnimationFrame(() =>
      requestAnimationFrame(() =>
        $$(".col", el).forEach((c) => (c.style.height = "calc((100% - 28px) * " + c.dataset.h / 100 + ")"))
      )
    );
    $("#delta").textContent = d.delta;
    $("#delta").style.color = d.dc;
    $("#deltaTxt").textContent = d.dt;
    $("#dsNote").className = "callout" + (dsKey === "pak" ? " bad" : dsKey === "strata" || dsKey === "human" ? " warn" : "");
    $("#dsNote").innerHTML = d.note;
  }

  /* Real Blind-Count Labelling Lab (m1-m8) */
  const lc = $("#lblCv");
  const lx = lc.getContext("2d");
  const L = { patch: null, img: null, marks: [], mode: 1 };

  async function loadRealPatch(patchId) {
    try {
      let cached = labPatchCache.get(patchId);
      if (!cached) {
        const [metaResp, imgResp] = await Promise.all([
          authFetch(`/lab/patches/${encodeURIComponent(patchId)}`),
          authFetch(`/lab/patches/${encodeURIComponent(patchId)}/image`),
        ]);
        if (!metaResp.ok || !imgResp.ok) throw new Error("Failed to load patch " + patchId);
        const patch = await metaResp.json();
        const img = await decodeImageBlob(await imgResp.blob());
        cached = { patch, img };
        labPatchCache.set(patchId, cached);
      }
      L.patch = cached.patch;
      L.img = cached.img;
      L.marks = [];
      L.mode = 1;
      lc.width = cached.patch.width;
      lc.height = cached.patch.height;
      lblPaint();
    } catch (ex) {
      toast(ex.message || "Could not load patch");
    }
  }

  function matchF1(userMarks, refPoints) {
    if (!userMarks.length || !refPoints.length) return 0;
    const used = new Set();
    let tp = 0;
    for (const m of userMarks) {
      let best = -1;
      let bestDist = Infinity;
      refPoints.forEach((r, idx) => {
        if (used.has(idx)) return;
        const dist = Math.hypot(m.x - r.x, m.y - r.y);
        if (dist <= r.r && dist < bestDist) {
          bestDist = dist;
          best = idx;
        }
      });
      if (best >= 0) {
        used.add(best);
        tp++;
      }
    }
    const prec = tp / userMarks.length;
    const rec = tp / refPoints.length;
    return prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
  }

  function lblPaint() {
    if (!L.img || !L.patch) return;
    lx.drawImage(L.img, 0, 0, lc.width, lc.height);

    if (L.mode === 2) {
      if ($("#showDfProp").checked) {
        lx.strokeStyle = "#58e08e";
        lx.lineWidth = 2.5;
        for (const b of L.patch.proposals.deepforest || []) {
          lx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
        }
      }
      if ($("#showAbeer").checked) {
        lx.strokeStyle = "#4ec5ff";
        lx.lineWidth = 2.5;
        for (const h of L.patch.human_marks.abeer || []) {
          lx.beginPath();
          lx.arc(h.x, h.y, Math.max(10, h.diameter / 2), 0, Math.PI * 2);
          lx.stroke();
        }
      }
      if ($("#showNashwa").checked) {
        lx.strokeStyle = "#ff7eb6";
        lx.lineWidth = 2.5;
        for (const h of L.patch.human_marks.nashwa || []) {
          lx.beginPath();
          lx.arc(h.x, h.y, Math.max(10, h.diameter / 2), 0, Math.PI * 2);
          lx.stroke();
        }
      }
    }

    L.marks.forEach((m, i) => {
      lx.beginPath();
      lx.arc(m.x, m.y, 11, 0, Math.PI * 2);
      lx.fillStyle = "rgba(255,216,74,.92)";
      lx.fill();
      lx.strokeStyle = "#3a2c00";
      lx.lineWidth = 2;
      lx.stroke();
      lx.fillStyle = "#221800";
      lx.font = "700 11px system-ui";
      lx.textAlign = "center";
      lx.textBaseline = "middle";
      lx.fillText(String(i + 1), m.x, m.y + 0.5);
    });

    $$("#lblSteps span").forEach((s) => s.classList.toggle("on", +s.dataset.l === L.mode));
    $("#lblHelp").textContent =
      L.mode === 1
        ? `Real patch ${L.patch.patch_id} (${L.patch.stratum}, 40 m × 40 m). Click every tree crown you see—no model boxes or human marks are shown until you submit.`
        : `Revealed real overlays for ${L.patch.patch_id}. Compare your blind marks against real DeepForest detections and team hand counts.`;
    $("#lblSubmit").hidden = L.mode !== 1;
    $("#lblUndo").hidden = L.mode !== 1;
    $("#lblClear").hidden = L.mode !== 1;
    $("#lblRevealControls").hidden = L.mode !== 2;

    let kv = `<dt>Patch</dt><dd>${L.patch.patch_id} (${L.patch.stratum})</dd><dt>Your blind marks</dt><dd>${L.marks.length}</dd>`;
    if (L.mode === 2) {
      const dfPts = (L.patch.proposals.deepforest || []).map((b) => ({
        x: (b[0] + b[2]) / 2,
        y: (b[1] + b[3]) / 2,
        r: Math.max(18, Math.hypot(b[2] - b[0], b[3] - b[1]) / 2),
      }));
      const abPts = (L.patch.human_marks.abeer || []).map((h) => ({ x: h.x, y: h.y, r: Math.max(20, h.diameter / 2) }));
      const naPts = (L.patch.human_marks.nashwa || []).map((h) => ({ x: h.x, y: h.y, r: Math.max(20, h.diameter / 2) }));
      kv += `<dt>DeepForest boxes</dt><dd>${dfPts.length}</dd>`;
      kv += `<dt>Abeer hand marks</dt><dd>${abPts.length}</dd>`;
      kv += `<dt>Nashwa hand marks</dt><dd>${naPts.length}</dd>`;
      kv += `<dt>Your F1 vs Abeer</dt><dd>${matchF1(L.marks, abPts).toFixed(2)}</dd>`;
      kv += `<dt>Your F1 vs Nashwa</dt><dd>${matchF1(L.marks, naPts).toFixed(2)}</dd>`;
      kv += `<dt>Your F1 vs DeepForest</dt><dd>${matchF1(L.marks, dfPts).toFixed(2)}</dd>`;
    }
    $("#lblKv").innerHTML = kv;
  }

  lc.addEventListener("pointerdown", (e) => {
    if (!L.patch || L.mode !== 1) return;
    const r = lc.getBoundingClientRect();
    const x = ((e.clientX - r.left) * lc.width) / r.width;
    const y = ((e.clientY - r.top) * lc.height) / r.height;
    const idx = L.marks.findIndex((m) => Math.hypot(m.x - x, m.y - y) < 16);
    if (idx >= 0) L.marks.splice(idx, 1);
    else L.marks.push({ x, y });
    lblPaint();
  });
  $("#lblUndo").onclick = () => {
    L.marks.pop();
    lblPaint();
  };
  $("#lblClear").onclick = () => {
    L.marks = [];
    lblPaint();
  };
  $("#lblSubmit").onclick = () => {
    if (!L.marks.length) return toast("Place at least one blind mark first");
    L.mode = 2;
    lblPaint();
  };
  $("#lblReset").onclick = () => {
    L.marks = [];
    L.mode = 1;
    lblPaint();
  };
  ["showDfProp", "showAbeer", "showNashwa"].forEach((id) => ($("#" + id).onchange = lblPaint));
  $("#patchPick").onchange = (e) => loadRealPatch(e.target.value);

  /* Boot sequence */
  async function initProtectedData() {
    const hashView = location.hash.slice(1) || "detect";
    show(hashView);
    const resp = await authFetch("/samples");
    if (!resp.ok) throw new Error("Could not load sample catalog");
    const data = await resp.json();
    samplesCatalog = data.samples || [];
    renderSampleStrip("all");
    if (samplesCatalog.length) {
      const first = samplesCatalog.find((s) => s.id === "indus_hill_scene") || samplesCatalog[0];
      selectSample(first.id);
    }
  }

  (async function boot() {
    const h = await loadHealth();
    if (!h) return;
    if (h.auth_required && !token) {
      $("#gate").classList.remove("gone");
      return;
    }
    try {
      await initProtectedData();
    } catch (_e) {
      /* authFetch already opens the sign-in gate on 401 */
    }
  })();
})();
