(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const types = {car: "Ô tô", motorcycle: "Xe máy", truck: "Xe tải", bus: "Xe buýt"};
  const modes = {traffic: "Chế độ thường", traffic_fullframe: "Chế độ 2 · Toàn khung"};
  let state, stream = {}, telemetry = null, records = [], revision = -1, thresholdTimer, noticeTimer;
  let configDirty = false, sessionApplied = false, sourceSample = "", still = false, seeking = false;
  let loading = false, query = "", filter = "";
  let sessionRevision = 0;
  const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
  const filename = (path) => String(path || "").split(/[\\/]/).pop();
  const scanTime = (row) => new Date(row.recorded_at).toLocaleTimeString("vi-VN", {hour12: false});
  const clockTime = (s) => [Math.floor(s / 60), Math.floor(s % 60)].map(n => String(n).padStart(2, "0")).join(":");
  function notice(message, isError = false) {
    const box = $("#notice");
    box.textContent = message;
    box.classList.toggle("error", isError);
    box.classList.remove("hidden");
    // Dialogs are in the browser's top layer.
    (document.querySelector("dialog[open]") || document.body).append(box);
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => box.classList.add("hidden"), isError ? 8000 : 3000);
  }
  const requestJson = async (url, options = {}) => {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw Error(data.detail || "Yêu cầu thất bại");
    return data;
  };
  const post = (url, body) => requestJson(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const guarded = fn => async (...args) => { try { return await fn(...args); } catch (e) { notice(e.message, true); } };
  function option(label, value, candidate = null) {
    const item = document.createElement("option");
    item.value = value || "";
    if (!candidate) item.textContent = label;
    else {
      const statusMark = candidate.status === "ready" ? "●" : "○";
      const size = candidate.size_mb == null ? "—" : `${candidate.size_mb.toFixed(2)} MB`;
      item.textContent = `${statusMark} ${candidate.filename} · ${size} · ${candidate.status}`;
    }
    return item;
  }

  function refreshModelSelect(module, arch = null, { selectedPath = null, chooseDefault = false } = {}) {
    if (!state) return;
    const select = $(`#${module}-model`);
    const all = state.weights[module] || [];
    const candidateArch = module === "m1" ? arch || $("#m1-arch").value : module === "m3" ? arch || $("#m3-arch").value : null;
    const filtered = candidateArch ? all.filter((entry) => entry.arch === candidateArch) : all;
    const old = selectedPath || select.value;
    select.replaceChildren(option("Tự dùng trọng số mặc định", ""));
    for (const candidate of filtered) {
      const node = option("", candidate.path, candidate);
      node.dataset.status = candidate.status;
      select.append(node);
    }
    if (!chooseDefault && old && ![...select.options].some((item) => item.value === old)) {
      const filename = String(old).split(/[\\/]/).pop();
      select.append(option("", old, { filename, size_mb: null, status: "ready" }));
    }
    if (chooseDefault) {
      const ready = filtered.filter((candidate) => candidate.status === "ready");
      const preferred = ready.find((candidate) => candidate.is_default) || ready[0];
      select.value = preferred?.path || "";
    } else if (old && [...select.options].some((item) => item.value === old)) {
      select.value = old;
    }
    return select.value;
  }

  function selectReadyDefault(module, arch = null) {
    return refreshModelSelect(module, arch, { chooseDefault: true });
  }

  function updateApplyButton() {
    const button = $("#apply-button");
    if (!button) return;
    button.classList.toggle("dirty", configDirty);
    button.textContent = configDirty
      ? "Áp dụng thay đổi *"
      : sessionApplied ? "Đã áp dụng" : "Áp dụng";
  }

  function markConfigDirty({ clearPreset = false } = {}) {
    if (clearPreset) $("#preset-select").value = "";
    configDirty = true;
    updateApplyButton();
  }

  function fillState(data) {
    state = data;
    const preset = $("#preset-select");
    preset.replaceChildren(option("Tùy chỉnh", ""));
    for (const item of data.presets) {
      const node = option(item.label, item.preset_id);
      preset.append(node);
    }
    for (const module of ["m1", "m2", "m3"]) refreshModelSelect(module);
    const sampleSelect = $("#sample-select");
    sampleSelect.replaceChildren(option("Chọn video trong samples/", ""));
    const selected = sourceSample || data.samples?.[0]?.path || "";
    for (const sample of data.samples || []) sampleSelect.append(option(sample.name, sample.path));
    sampleSelect.value = selected;
    sourceSample = sampleSelect.value;
    applyConfigToForm(data.config || {});
    updateModeFields();
    const session = data.session || {};
    sessionApplied = Boolean(session.loaded);
    const loaded = Object.entries(session.info?.models || {});
    $("#loaded-models").hidden = !sessionApplied || !loaded.length;
    $("#loaded-models").textContent = "Đang chạy · " + loaded.map(([module, path]) =>
      module.toUpperCase() + " " + filename(path)).join(" · ");
    const provider = session.info?.active_provider;
    $("#provider-badge").textContent = provider === "CUDAExecutionProvider" ? "CUDA" : provider === "CPUExecutionProvider" ? "CPU" : provider === "mixed" ? "CUDA / CPU" : "—";
    $("#provider-badge").title = Object.entries(session.info?.model_providers || {}).map(([m,p]) => m.toUpperCase() + " · " + p).join("\n");
    updateApplyButton();
    reflectStream(data.stream || {});
  }

  function applyConfigToForm(config) {
    for (const [field, value] of Object.entries({
      mode: config.mode, "view-mode": config.view_mode, provider: config.provider,
      "m1-arch": config.m1_arch, "m3-arch": config.m3_arch,
      "m1-conf": config.m1_conf, "m2-conf": config.m2_conf,
      "max-plate-batch": config.max_plate_batch,
    })) {
      const element = $(`#${field}`);
      if (element && value != null) element.value = value;
    }
    $("#blur-plates").checked = Boolean(config.blur_plates);
    for (const module of ["m1", "m2", "m3"]) {
      refreshModelSelect(module, null, { selectedPath: config[`${module}_model_path`] || null,
        chooseDefault: !config[`${module}_model_path`] });
      const modelField = $(`#${module}-model`);
      const selectedPath = config[`${module}_model_path`];
      if (selectedPath && [...modelField.options].some((item) => item.value === selectedPath)) modelField.value = selectedPath;
    }
    updateRangeLabels();
    $("#preset-select").value = config.preset_id || "";
  }

  function updateRangeLabels() {
    for (const key of ["m1", "m2"]) $(`#${key}-conf-value`).value = Number($(`#${key}-conf`).value).toFixed(2);
  }

  function updateModeFields() {
    $("#view-mode").closest("label").hidden = $("#mode").value !== "traffic";
    renderPending();
    // The tiled reader uses its own fixed M2 detection threshold (0.35).
    $("#m2-conf").closest("label").classList.toggle("hidden", $("#mode").value === "traffic_fullframe");
    $("#m1-row").classList.toggle("hidden", $("#mode").value !== "traffic");
    renderHistory();
  }

  function currentConfig() {
    const numeric = (id) => Number($(`#${id}`).value);
    const batch = $("#max-plate-batch").value;
    const config = {
      mode: $("#mode").value,
      provider: $("#provider").value,
      view_mode: $("#view-mode").value,
      m1_arch: $("#m1-arch").value,
      m1_conf: numeric("m1-conf"),
      m2_conf: numeric("m2-conf"),
      m3_arch: $("#m3-arch").value,
      max_plate_batch: batch ? Number(batch) : null,
      blur_plates: $("#blur-plates").checked,
    };
    for (const module of ["m1", "m2", "m3"]) {
      const selected = $(`#${module}-model`).value;
      if (selected) config[`${module}_model_path`] = selected;
    }
    if ($("#preset-select").value) config.preset_id = $("#preset-select").value;
    return config;
  }


  function reflectStream(value) {
    stream = value;
    const active = !!value.active;
    $("#stream-pill").textContent = active ? (value.playing ? "LIVE" : "PAUSED") : "OFFLINE";
    $("#stream-pill").classList.toggle("live", active && value.playing);
    $("#play-pause").textContent = value.playing ? "Ⅱ" : "▶";
    if (active && value.kind === "video") {
      $("#realtime-sync").checked = value.realtime_sync;
      $("#loop-video").checked = value.loop;
    }
    $("#source-fps").textContent = active && value.video_fps ? value.video_fps.toFixed(1) : "—";
    $("#inference-fps").textContent = active ? Number(value.inference_fps || 0).toFixed(1) : "—";
    $("#top-fps").textContent = $("#inference-fps").textContent;
    $("#dropped-frames").textContent = value.dropped_frames || 0;
    $("#frame-caption").textContent = active ? value.displayed_frame_idx ?? "—" : "—";
    $("#play-time").textContent = clockTime(active && value.kind === "video" ? (value.current_frame_idx || 0) / value.video_fps : 0);
    $("#duration").textContent = clockTime(value.frame_count && value.video_fps ? value.frame_count / value.video_fps : 0);
    const seek = $("#seek");
    seek.disabled = !active || !value.frame_count;
    if (!seeking) { seek.max = Math.max(0,(value.frame_count || 0) - 1); seek.value = value.current_frame_idx || 0; }
    if (active) $("#source-label").textContent = value.kind === "camera" ? "Camera / RTSP" : filename(value.source);
  }

  function showMedia(id) {
    for (const image of $$(".media")) image.classList.toggle("hidden", image.id !== id);
    $("#viewer-placeholder").classList.toggle("hidden", id !== "preview-image");
  }
  function preview() {
    if (stream.active || still) return;
    const sample = $("#source-kind").value === "sample" && $("#sample-select").value;
    showMedia("preview-image");
    const img = $("#preview-image");
    if (sample) img.src = "/api/samples/preview?path=" + encodeURIComponent(sample);
    else { img.removeAttribute("src"); img.classList.add("hidden"); }
    $("#source-label").textContent = sample ? "Xem trước · " + filename(sample) : "Chưa kết nối";
    $("#preview-caption").textContent = sample ? "Phát video mẫu" : "Mở nguồn giám sát";
    $("#top-latency").textContent = "—";
    setTelemetry(null);
  }
  function showStream() {
    still = false;
    showMedia("stream-image");
    if (!$("#stream-image").getAttribute("src")) connectMjpeg();
  }
  function connectMjpeg() {
    $("#stream-image").src = "/api/stream/mjpeg?boxes=" + $("#show-boxes").checked + "&t=" + Date.now();
  }
  function refreshSourceForm() {
    const kind = $("#source-kind").value;
    $$(".source-field").forEach(el => { el.hidden = !el.dataset.kind.split(" ").includes(kind); });
  }
  function openSourceDialog() {
    refreshSourceForm();
    $("#source-dialog").showModal();
  }
  async function refreshState() { fillState(await requestJson("/api/state")); }
  async function loadOnnx() {
    if (loading) return false;
    loading = true;
    sessionRevision++;
    $("#mode").disabled = $("#preset-select").disabled = $("#apply-button").disabled = true;
    $("#apply-button").textContent = "Đang nạp…";
    try {
      await post("/api/session/load", {...currentConfig(), keep_source: !!stream.active});
      configDirty = false;
      await refreshState();
      setTelemetry(null);
      if (stream.active) connectMjpeg();
      return true;
    } catch (e) {
      await refreshState();
      notice(e.message, true);
      return false;
    } finally {
      loading = false;
      $("#mode").disabled = $("#preset-select").disabled = $("#apply-button").disabled = false;
      updateApplyButton();
    }
  }
  async function openInput() {
    const kind = $("#source-kind").value;
    if ((!sessionApplied || configDirty) && !await loadOnnx()) return;
    let result;
    if (kind === "sample") {
      if (!sourceSample) throw Error("Hãy chọn video mẫu.");
      result = await post("/api/stream/video", {
        path: sourceSample, realtime_sync: $("#realtime-sync").checked, loop: $("#loop-video").checked,
      });
    } else if (kind === "video" || kind === "image") {
      const file = $(kind === "image" ? "#image-file" : "#video-file").files[0];
      if (!file) throw Error("Hãy chọn tệp trước khi mở nguồn.");
      const form = new FormData();
      form.append("file", file);
      form.append("realtime_sync", $("#realtime-sync").checked);
      form.append("loop", $("#loop-video").checked);
      if (kind === "image") {
        if (stream.active) await control("stop");
        const data = await requestJson("/api/infer/image?include_crops=false", {method: "POST", body: form});
        still = true;
        $("#result-image").src = imageDataUrl(data.annotated_image_base64);
        showMedia("result-image");
        $("#source-label").textContent = file.name;
        renderTelemetry(data);
      } else result = await requestJson("/api/stream/video", {method: "POST", body: form});
    } else {
      result = await post("/api/stream/camera", {source: $("#camera-source").value.trim()});
    }
    if (result) { setTelemetry(null); reflectStream(result); showStream(); }
    $("#source-dialog").close();
  }
  async function control(action, extra = {}) {
    if (!stream.active) return;
    const result = await post("/api/stream/control", {action, ...extra});
    reflectStream(result);
    if (["restart","seek","stop"].includes(action)) { setTelemetry(null); }
    if (action === "stop") { $("#stream-image").removeAttribute("src"); still = false; preview(); }
  }
  function renderTelemetry(data) {
    $("#top-latency").textContent = Number(data.timing_ms?.total || 0).toFixed(1);
    setTelemetry(data);
  }
  function setTelemetry(data) {
    telemetry = data;
    renderPending();
    drawBoxes();
  }
  function renderPending() {
    const list = $("#pending-list");
    const vehicles = telemetry?.mode === "traffic" && $("#mode").value === "traffic" &&
      !telemetry.blur_plates_active && !$("#blur-plates").checked ? telemetry.vehicles || [] : [];
    const rows = vehicles.filter(v => !v.is_locked && (v.plate_display || v.plate_text));
    // Keep the same button while a track is visible so polling preserves focus and clicks.
    const remaining = new Map(Array.from(list.children, el => [el.dataset.track, el]));
    for (const row of rows) {
      const id = String(row.track_id);
      const button = remaining.get(id) || document.createElement("button");
      remaining.delete(id);
      if (!button.parentNode) {
        button.type = "button";
        button.className = "event";
        button.dataset.track = id;
        button.innerHTML = '<strong class="plate"></strong><small class="event-meta"></small>';
        list.append(button);
      }
      button.firstElementChild.textContent = row.plate_display || row.plate_text;
      button.lastElementChild.textContent = `${types[row.vehicle_class] || "Xe"} #${id} · ${row.votes} phiếu`;
      button.onclick = () => {
        const fields = [ ["Biển đang xác nhận", row.plate_display || row.plate_text],
          ["Loại phương tiện", types[row.vehicle_class]], ["Track ID", id],
          ["Số phiếu", row.votes], ["Chuỗi OCR thô", row.raw_text] ];
        $("#detail-content").innerHTML = "<dl>" + fields.map(([key, value]) =>
          `<dt>${key}</dt><dd>${escapeHtml(value ?? "—")}</dd>`).join("") + "</dl>";
        $("#detail-dialog").showModal();
      };
    }
    remaining.forEach(el => el.remove());
    $("#pending-plates").hidden = !rows.length;
  }
  function drawBoxes() {
    const canvas = $("#boxes");
    const {width:w,height:h} = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,w,h);
    if (!still || !telemetry?.frame_hw || !$("#show-boxes").checked || !w || !h) return;
    const [ih,iw] = telemetry.frame_hw;
    const scale = Math.min(w/iw,h/ih), dx = (w-iw*scale)/2, dy = (h-ih*scale)/2;
    function box(coords, color, label) {
      if (!coords) return;
      const [l,t,r,b] = coords;
      const x = dx+l*scale, y=dy+t*scale;
      ctx.strokeStyle=color; ctx.lineWidth=1.5; ctx.strokeRect(x,y,(r-l)*scale,(b-t)*scale);
      if (!label) return;
      ctx.font="600 12px 'Segoe UI', sans-serif";
      const labelY = Math.max(dy,y-19);
      ctx.fillStyle="#0b1726ed"; ctx.fillRect(x,labelY,ctx.measureText(label).width+10,18);
      ctx.fillStyle=color; ctx.fillText(label,x+5,labelY+13);
    }
    for (const v of telemetry.vehicles || []) {
      const label = telemetry.blur_plates_active ? "" : (v.plate_display || "");
      if (telemetry.mode === "traffic_fullframe") {
        box(v.plate_box, v.is_locked ? "#4be141" : "#ffdc00", label);
        continue;
      }
      box(v.vehicle_box,"#58e4bb",`#${v.track_id} ${types[v.vehicle_class] || "Chưa rõ"} ${label}`.trim());
      box(v.plate_box,v.is_locked ? "#ffdc75" : "#92caf5");
    }
  }
  if (window.ResizeObserver) new ResizeObserver(drawBoxes).observe($("#viewport"));
  else window.addEventListener("resize", drawBoxes);
  $("#show-boxes").onchange = () => { if (stream.active) connectMjpeg(); drawBoxes(); };
  function snapshot() {
    const image = $(".media:not(.hidden)");
    if (!image?.naturalWidth) throw Error("Chưa có khung hình để chụp.");
    const c=document.createElement("canvas"), overlay=$("#boxes");
    c.width=image.naturalWidth; c.height=image.naturalHeight;
    const ctx=c.getContext("2d");
    ctx.drawImage(image,0,0);
    if (image.id !== "preview-image" && overlay.width && overlay.height) {
      const scale=Math.min(overlay.width/c.width,overlay.height/c.height);
      ctx.drawImage(overlay,(overlay.width-c.width*scale)/2,(overlay.height-c.height*scale)/2,
                    c.width*scale,c.height*scale,0,0,c.width,c.height);
    }
    c.toBlob(blob => {
      if (!blob) return;
      const link=document.createElement("a"); link.href=URL.createObjectURL(blob);
      link.download="VN-EdgeAlpr-frame.jpg"; link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    }, "image/jpeg", .92);
  }

  const imageDataUrl = encoded => encoded ? "data:image/jpeg;base64," + encoded : "";


  const normalized = s => String(s || "").toLocaleUpperCase().replace(/[^\p{L}\d]/gu,"");
  function eventCard(row, showPlateCrop) {
    const plate = row.plate_display || row.plate_text;
    const crop = showPlateCrop
      ? (row.mode === "traffic_fullframe" ? row.primary_image_url : row.detail_image_url) : null;
    const type = row.vehicle_class;
    const score =
      `${row.votes} phiếu · ${Number(row.vote_score).toFixed(2)}`;
    return `<button class="event" data-id="${escapeHtml(row.capture_id)}"><img loading="lazy" class="thumb${crop ? " plate-thumb" : ""}" src="${escapeHtml(crop || row.primary_image_url)}" alt=""><span class="event-info"><strong class="plate">${escapeHtml(plate)}</strong><span class="event-meta"><span class="type ${escapeHtml(type)}">${types[type] || "Chưa rõ"}</span>${score}</span><small class="event-foot"><time>${scanTime(row)}</time><span>Chi tiết →</span></small></span></button>`;
  }
  function renderHistory() {
    const feed = records;
    $("#event-count").textContent = feed.length;
    const matches = r => (!filter || r.vehicle_class === filter)
      && normalized([r.plate_text,r.plate_display,r.track_id].join(" ")).includes(normalized(query));
    const fill = (target, rows) => {
      const visible=rows.filter(matches);
      target.innerHTML = visible.length ? visible.map(row => eventCard(row, target.id === "feed-list")).join("") :
        `<div class="empty-state"><span class="scan-icon" aria-hidden="true">···</span><b>${rows.length ? "Không tìm thấy bản ghi" : "Chưa có bản ghi"}</b><small>${rows.length ? "Thử đổi bộ lọc hoặc từ khóa." : "Ảnh chụp sẽ xuất hiện khi có kết quả nhận diện."}</small></div>`;
    };
    fill($("#feed-list"),feed);
    if (!$("#archive").classList.contains("hidden")) fill($("#archive-list"),records);
  }
  async function refreshHistory() {
    const result = await requestJson("/api/history");
    if (result.revision >= revision) { records=result.records; revision=result.revision; renderHistory(); }
  }
  async function showDetails(id) {
    const r=await requestJson("/api/history/"+encodeURIComponent(id)), tiled=r.mode==="traffic_fullframe";
    const images=[[r.primary_image_url,tiled ? "Biển số" : "Phương tiện"],[r.detail_image_url,tiled ? "Vùng ngữ cảnh" : "Biển số"]].filter(([url])=>url);
    const fields=
      [["Biển số chuẩn hóa",r.plate_text],["Chuỗi OCR thô",r.raw_text],["Loại phương tiện",types[r.vehicle_class]],["Số phiếu",r.votes],["Điểm tin cậy",r.vote_score?.toFixed(2)]];
    fields.push(["Chế độ quét",modes[r.mode]],["Thời điểm ghi nhận",new Date(r.recorded_at).toLocaleString("vi-VN")],["Track ID",r.track_id]);
    $("#detail-content").innerHTML = `<div class="detail-images">${images.map(([url,label])=>`<figure><img src="${escapeHtml(url)}" alt="${label}"><figcaption>${label}</figcaption></figure>`).join("")}</div><dl>${fields.map(([key,value])=>`<dt>${key}</dt><dd>${escapeHtml(value ?? "—")}</dd>`).join("")}</dl><div class="actions">${images.map(([url,label])=>`<a href="${escapeHtml(url)}" download>Tải ảnh ${label.toLowerCase()} ↓</a>`).join("")}</div>`;
    $("#detail-dialog").showModal();
  }
  function changeTab(history) {
    $("#live-view").classList.toggle("hidden",history); $("#archive").classList.toggle("hidden",!history);
    for (const [id,active] of [["#live-tab",!history],["#history-tab",history]]) {
      $(id).classList.toggle("selected",active); $(id).setAttribute("aria-pressed",active);
    }
    renderHistory(); drawBoxes();
  }
  $("#live-tab").onclick=()=>changeTab(false); $("#history-tab").onclick=()=>changeTab(true);
  $$("[data-filter]").forEach(select => {
    select.append(option("Tất cả",""),...["motorcycle","car","truck","bus"].map(k=>option(types[k],k)));
    select.onchange=()=>{ filter=select.value; $$("[data-filter]").forEach(s=>s.value=filter); renderHistory(); };
  });
  $$("[data-search]").forEach(input => input.oninput=()=>{query=input.value; $$("[data-search]").forEach(i=>i.value=query); renderHistory();});
  $$("[data-clear]").forEach(b=>b.onclick=guarded(async()=>{
    if (records.length && window.confirm("Xóa lịch sử và ảnh chụp của phiên này?")) { await requestJson("/api/history",{method:"DELETE"}); await refreshHistory(); }
  }));
  for (const id of ["#archive-list","#feed-list"]) $(id).onclick=guarded(async e=>{const hit=e.target.closest("[data-id]"); if(hit) await showDetails(hit.dataset.id);});
  $$("dialog").forEach(dialog => dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  }));
  $$("[data-close]").forEach(b=>b.onclick=()=>b.closest("dialog").close());
  $("#open-config").onclick=()=>$("#config-dialog").showModal();
  $("#open-source").onclick=openSourceDialog;
  $("#open-input").onclick=guarded(openInput);
  const play=guarded(async()=>{if(stream.active) await control(stream.playing?"pause":"play"); else if($("#source-kind").value==="sample" && sourceSample) await openInput(); else openSourceDialog();});
  $("#preview-play").onclick=play; $("#play-pause").onclick=play;
  $$("[data-stream]").forEach(b=>b.onclick=guarded(()=>control(b.dataset.stream)));
  $("#seek").onpointerdown=()=>{seeking=true;};
  $("#seek").onpointercancel=()=>{seeking=false;};
  $("#seek").onchange=guarded(async()=>{const n=Number($("#seek").value); seeking=false; await control("seek",{frame_idx:n});});
  $("#seek").onpointerup=()=>{seeking=false;};
  $("#snapshot").onclick=guarded(snapshot);
  $("#source-kind").onchange=()=>{if ($("#source-kind").value==="rtsp" && $("#camera-source").value==="0") $("#camera-source").value=""; if($("#source-kind").value==="webcam") $("#camera-source").value="0"; openSourceDialog();};
  $("#sample-select").onchange=()=>{sourceSample=$("#sample-select").value; preview();};
  $("#realtime-sync").onchange=guarded(()=>stream.kind==="video" && control("realtime_sync",{realtime_sync:$("#realtime-sync").checked}));
  $("#loop-video").onchange = guarded(() => stream.kind === "video" && control("loop", {loop: $("#loop-video").checked}));
  $("#apply-button").onclick=loadOnnx;
  $("#mode").onchange=async()=>{markConfigDirty({clearPreset:true}); updateModeFields(); await loadOnnx();};
  $("#blur-plates").onchange=guarded(async()=>{renderPending(); if(sessionApplied) await post("/api/session/privacy",{blur_plates:$("#blur-plates").checked});});



  $("#view-mode").addEventListener("change", () => markConfigDirty());
  $("#provider").addEventListener("change", () => markConfigDirty());
  for (const key of ["m1", "m2"]) {
    $(`#${key}-conf`).addEventListener("input", () => {
      updateRangeLabels();
      markConfigDirty();
    });
  }
  $("#max-plate-batch").addEventListener("input", () => markConfigDirty());
  $("#max-plate-batch").addEventListener("change", () => markConfigDirty());
  $("#m1-arch").addEventListener("change", (event) => {
    selectReadyDefault("m1", event.target.value);
    markConfigDirty({ clearPreset: true });
  });
  $("#m3-arch").addEventListener("change", (event) => {
    selectReadyDefault("m3", event.target.value);
    markConfigDirty({ clearPreset: true });
  });
  for (const module of ["m1", "m2", "m3"]) {
    $(`#${module}-model`).addEventListener("change", () => markConfigDirty({ clearPreset: true }));
  }
  $("#preset-select").addEventListener("change", async () => {
    const preset = state?.presets.find((item) => item.preset_id === $("#preset-select").value);
    if (!preset) {
      markConfigDirty();
      return;
    }
    $("#mode").value = preset.mode;
    $("#m1-arch").value = preset.m1_arch;
    $("#m3-arch").value = preset.m3_arch;
    updateModeFields();
    selectReadyDefault("m1", preset.m1_arch);
    selectReadyDefault("m2");
    selectReadyDefault("m3", preset.m3_arch);
    markConfigDirty();
    await loadOnnx();
  });

  async function poll() {
    const revisionAtRequest = sessionRevision;
    try {
      const data=await requestJson("/api/stream/latest");
      if (loading || revisionAtRequest !== sessionRevision) return;
      const wasActive = stream.active;
      reflectStream(data.stream);
      if (wasActive && !stream.active && !still) preview();
      if (stream.active) {
        showStream();
        if (data.mode) renderTelemetry(data); else { setTelemetry(null); }
      }
      if (data.history_revision!==revision) await refreshHistory();
    } catch { /* Reconnect after a transient network error. */ }
    finally { setTimeout(poll, stream.active ? 180 : 750); }
  }
  function tick() { $("#clock").textContent=new Date().toLocaleTimeString("vi-VN",{hour12:false}); }
  tick(); setInterval(tick,1000);
  guarded(async()=>{await refreshState(); if(stream.active) showStream(); else preview(); await refreshHistory();})().finally(poll);
})();
