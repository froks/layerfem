import { Viewer } from "./viewer.js";
import { Surface } from "./select.js";

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const num = (v, digits = 3) => Number(v.toPrecision(digits)).toLocaleString("en", { maximumFractionDigits: 4 });
const dark = matchMedia("(prefers-color-scheme: dark)");

const viewer = new Viewer($("view"));
let setup, part, geo, surface, result, stlFile, active = null, items = [], nextId = 1, tool = "plane", radius = 3, hover = null;

// ---------- talking to the server
async function api(url, options) {
  let r;
  try { r = await fetch(url, options); }
  catch { throw new Error("The LayerFEM server is not responding. Is it still running?"); }
  if (r.ok) return r;
  let detail = `Something went wrong (${r.status}).`;
  try { const d = (await r.json()).detail; if (typeof d === "string") detail = d; } catch { /* not JSON */ }
  throw new Error(detail);
}
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function unpack(response) {
  const buf = await response.arrayBuffer(), n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const types = { float32: Float32Array, uint8: Uint8Array, int32: Int32Array };
  for (const [k, a] of Object.entries(head.arrays)) head[k] = new types[a.type](buf, 4 + n + a.offset, a.length);
  return head;
}

async function busy(text, work) {
  if (!$("busy").hidden) return;
  const start = performance.now(), show = () => {
    const s = Math.floor((performance.now() - start) / 1000);
    $("busy-text").textContent = s > 1 ? `${text} ${s} s` : text;
  };
  say(""); show(); $("busy").hidden = false;
  const timer = setInterval(show, 500);
  try { await work(); } catch (e) { say(e.message); console.error(e); }
  finally { clearInterval(timer); $("busy").hidden = true; }
}
function say(text) { $("message").textContent = text; $("message").hidden = !text; }

// ---------- opening files
function open(file) {
  if (!file) return;
  if (/\.stl$/i.test(file.name)) return askSlice(file);
  $("stl").hidden = true;
  const form = new FormData(); form.append("file", file);
  busy("Reading G-code…", async () => loaded(await (await api("/api/model", { method: "POST", body: form })).json()));
}

function askSlice(file) {
  if (!setup.slicer) return say("An STL has no layers or infill to analyze. Slice it in your slicer and open the G-code.");
  stlFile = file; say("");
  $("stl-info").textContent = `${file.name}, with ${setup.slicer.slicer} for ${setup.slicer.machine}. The STL's own orientation is used, so rotate it beforehand if needed.`;
  $("stl").hidden = false;
}

$("slice").onclick = () => busy("Slicing…", async () => {
  const form = new FormData(); form.append("file", stlFile);
  for (const k of ["process", "filament", "infill", "pattern", "walls"]) form.append(k, $("s-" + k).value);
  await loaded(await (await api("/api/slice", { method: "POST", body: form })).json(), true);
});

async function loaded(summary, keepSetup) {
  // Re-slicing the same STL keeps supports and forces, to compare settings.
  const same = keepSetup && part && part.name === summary.name;
  if (!same) { items = []; active = null; $("preset").value = summary.preset; fillProps(); }
  part = summary;
  await fetchGeometry(same);
  for (const id of ["part", "setup", "material", "run", "toolbar"]) $(id).hidden = false;
  $("empty").hidden = true;
}

async function fetchGeometry(keepCamera) {
  geo = await unpack(await api(`/api/model/${part.id}/geometry`));
  surface = new Surface(geo.corners, geo.normals, part.element_size);
  for (const it of items) refreshFaces(it);
  viewer.setGeometry(geo, part.min, part.max, keepCamera);
  $("cut").min = part.min[2]; $("cut").max = part.max[2]; $("cut").value = part.max[2];
  viewer.set("cut", 1e9); $("cut-out").value = "all layers";
  clearResult(); showPart(); showItems(); marks();
}

function showPart() {
  $("part-name").textContent = part.name;
  const size = part.max.map((v, i) => num(v - part.min[i])).join(" × ");
  const facts = [`${size} mm`, `${num(part.volume_cm3)} cm³ of plastic`, `${num(part.layer_height)} mm layers`];
  if (part.walls) facts.push(`${part.walls} walls`);
  if (part.infill) facts.push(`${part.infill} ${part.pattern} infill`.trim());
  $("part-info").textContent = facts.join(", ") + (part.ignored_cm3 > 0.001 ? ". Supports, skirt and purge lines are left out." : ".");
  $("element").value = num(part.element_size[0]);
  $("part-mesh").textContent = `${part.elements.toLocaleString("en")} elements. For reliable numbers, aim for 4 or more across the thickness that bends.`;
}

$("element").onchange = () => busy("Meshing…", async () => {
  const old = part.element_size[0];
  try { part = { ...part, ...await (await post(`/api/model/${part.id}/mesh`, { element_size: Number($("element").value) || null })).json() }; }
  catch (e) { $("element").value = num(old); throw e; }
  await fetchGeometry(true);
});

// ---------- supports and forces
const DIRECTIONS = [["into", "Into the surface"], ["out", "Out of the surface"], ["0,0,-1", "Down (−Z)"], ["0,0,1", "Up (+Z)"],
  ["1,0,0", "+X"], ["-1,0,0", "−X"], ["0,1,0", "+Y"], ["0,-1,0", "−Y"], ["custom", "Custom"]];

function add(kind) {
  const it = { id: nextId++, kind, strokes: [], faces: [], newtons: 50, dir: "0,0,-1", custom: [1, 0, 0] };
  items.push(it); active = it; showItems(); marks();
}
$("add-fixed").onclick = () => add("fixed");
$("add-force").onclick = () => add("force");

function refreshFaces(it) { it.faces = [...new Set(it.strokes.flatMap(s => surface.faces(s)))]; }

function direction(it) {
  if (it.dir === "into" || it.dir === "out") {
    const n = it.faces.length ? surface.mean(it.faces).normal : [0, 0, 1];
    return n.map(v => it.dir === "into" ? -v : v);
  }
  const v = it.dir === "custom" ? it.custom : it.dir.split(",").map(Number), l = Math.hypot(...v);
  return l ? v.map(x => x / l) : [0, 0, 0];
}

const title = it => {
  const same = items.filter(i => i.kind === it.kind);
  return (it.kind === "fixed" ? "Support" : "Force") + (same.length > 1 ? ` ${same.indexOf(it) + 1}` : "");
};

function showItems() {
  $("items").innerHTML = items.length ? "" : `<p class="quiet">Mark where the part is held, then where it is loaded.</p>`;
  for (const it of items) {
    const on = it === active, el = document.createElement("div");
    el.className = "item" + (on ? " active" : "");
    const area = it.faces.length ? `${it.strokes.length} ${it.strokes.length === 1 ? "area" : "areas"}` : "no surface yet";
    el.innerHTML = `<div class="head"><span class="dot" style="background:var(--${it.kind})"></span><strong>${title(it)}</strong>
      <span class="quiet">${area}</span><button data-do="edit">${on ? "Done" : "Edit"}</button></div>` + (on ? `
      <p class="quiet">Click the part to select. Drag to turn the view.</p>
      <div class="seg"><button data-tool="plane" aria-pressed="${tool === "plane"}">Flat face</button><button data-tool="brush" aria-pressed="${tool === "brush"}">Spot</button></div>
      ${tool === "brush" ? `<label class="row">Spot radius (mm)<input type="number" data-f="radius" min="0.2" step="0.5" value="${radius}"></label>` : ""}
      ${it.kind === "force" ? `<label class="row">Force (N)<input type="number" data-f="newtons" min="0" step="any" value="${it.newtons}"></label>
      <p class="quiet" data-kg></p>
      <label class="row">Direction<select data-f="dir">${DIRECTIONS.map(([v, t]) => `<option value="${v}"${v === it.dir ? " selected" : ""}>${t}</option>`).join("")}</select></label>
      ${it.dir === "custom" ? `<div class="row vec">${["X", "Y", "Z"].map((a, i) => `<label>${a} <input type="number" step="any" data-axis="${i}" value="${it.custom[i]}"></label>`).join("")}</div>` : ""}` : ""}
      <div class="buttons"><button data-do="undo"${it.strokes.length ? "" : " disabled"}>Undo last area</button><button data-do="remove">Remove</button></div>` : "");
    const weight = () => { const p = el.querySelector("[data-kg]"); if (p) p.textContent = `Like a weight of ${num(it.newtons / 9.81)} kg.`; };
    weight();
    el.onclick = e => {
      const { do: action, tool: t } = e.target.dataset;
      if (t) { tool = t; showItems(); }
      if (action === "edit") { active = on ? null : it; showItems(); }
      if (action === "undo") { it.strokes.pop(); refreshFaces(it); changed(); }
      if (action === "remove") { items = items.filter(i => i !== it); active = null; changed(); }
    };
    el.oninput = e => {
      const { f, axis } = e.target.dataset, v = Number(e.target.value);
      if (axis) it.custom[axis] = v;
      else if (f === "radius") { radius = Math.max(v, .1); return; }
      else if (f === "newtons") { it.newtons = Math.max(v, 0); weight(); }
      else if (f === "dir") { it.dir = e.target.value; showItems(); }
      stale(); marks();
    };
    $("items").append(el);
  }
}
function changed() { stale(); showItems(); marks(); }

function marks() {
  const groups = items.filter(i => i.faces.length).map(it => {
    const g = { faces: it.faces, color: css("--" + it.kind), opacity: it === active || !result ? .75 : .35 };
    if (it.kind === "force" && it.newtons > 0) {
      const m = surface.mean(it.faces), dir = direction(it);
      if (Math.hypot(...dir)) g.arrow = { dir, at: m.at, outward: dir.reduce((s, v, i) => s + v * m.normal[i], 0) > .1 };
    }
    return g;
  });
  if (hover && active) groups.push({ faces: hover, color: css("--" + active.kind), opacity: .4 });
  viewer.setMarks(groups, geo.corners, geo.normals, result?.safety && !active ? { at: result.hotspot, color: css("--ink") } : null);
}

// ---------- pointer
const canvas = viewer.renderer.domElement;
let down = null, moveEvent = null;
canvas.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
canvas.addEventListener("pointerup", e => {
  const click = down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4 && e.button === 0;
  down = null;
  if (!click || !active) return;
  const hit = viewer.pick(e);
  if (!hit) return;
  active.strokes.push(surface.stroke(hit, tool, radius));
  hover = null; refreshFaces(active); changed();
});
canvas.addEventListener("pointermove", e => {
  if (down || !geo) return leave();
  if (!moveEvent) requestAnimationFrame(() => { const ev = moveEvent; moveEvent = null; if (ev && !down) point(ev); });
  moveEvent = e;
});
canvas.addEventListener("pointerleave", leave);
function leave() { moveEvent = null; $("tip").hidden = true; if (hover) { hover = null; marks(); } }

function point(e) {
  if (!active && !result) return;
  const hit = viewer.pick(e);
  if (active) {
    hover = hit ? surface.faces(surface.stroke(hit, tool, radius)) : null;
    return marks();
  }
  if (!hit || viewer.uniforms.warp.value) { $("tip").hidden = true; return; }
  let best = -1, dist = Infinity;
  const [x, y, z] = hit.point, { p0, p1, size } = geo;
  for (let i = 0; i < geo.feature.length; i++) {
    const d = ((p0[3 * i] + p1[3 * i]) / 2 - x) ** 2 + ((p0[3 * i + 1] + p1[3 * i + 1]) / 2 - y) ** 2 + (p0[3 * i + 2] - size[2 * i + 1] / 2 - z) ** 2;
    if (d < dist && !Number.isNaN(result.utilisation[i])) { dist = d; best = i; }
  }
  if (best < 0) return;
  $("tip").innerHTML = `<strong>${num(result.utilisation[best] * 100, 2)} % of strength</strong><br>Most critical: ${setup.modes[result.mode[best]]}
    <br>Along strand ${num(result.strand[best], 2)} MPa<br>Between layers ${num(result.layer[best], 2)} MPa`;
  $("tip").hidden = false;
  const box = $("view").getBoundingClientRect(), t = $("tip");
  t.style.left = Math.min(e.clientX - box.left + 14, box.width - t.offsetWidth - 6) + "px";
  t.style.top = Math.min(e.clientY - box.top + 14, box.height - t.offsetHeight - 6) + "px";
}

// ---------- material
const PROPS = [["E1", "Stiffness along strand", "MPa"], ["E2", "Stiffness across strands", "MPa"], ["E3", "Stiffness across layers", "MPa"],
  ["strand", "Strand strength", "MPa"], ["bond", "Strand-to-strand strength", "MPa"], ["layer", "Layer-to-layer strength", "MPa"],
  ["layer_shear", "Layer shear strength", "MPa"], ["compression", "Compressive strength", "MPa"], ["nu", "Poisson's ratio", ""]];
function fillProps() {
  const m = setup.materials[$("preset").value];
  $("props").innerHTML = PROPS.map(([k, t, u]) => `<label class="row">${t}${u && ` (${u})`}<input type="number" step="any" min="0" data-prop="${k}" value="${m[k]}"></label>`).join("");
}
$("preset").onchange = () => { fillProps(); stale(); };
$("props").oninput = stale;
const material = () => ({ ...setup.materials[$("preset").value],
  ...Object.fromEntries([...document.querySelectorAll("[data-prop]")].map(i => [i.dataset.prop, Number(i.value)])) });

// ---------- analysis
$("solve").onclick = () => {
  const empty = items.find(i => !i.faces.length);
  if (empty) { active = empty; showItems(); return say(`${title(empty)} has no surface yet. Click the part to select one, or remove it.`); }
  const forces = items.filter(i => i.kind === "force");
  busy("Analyzing…", async () => {
    const body = { material: material(), fixed: items.filter(i => i.kind === "fixed").flatMap(i => i.faces),
      loads: forces.map(i => ({ faces: i.faces, force: direction(i).map(v => v * i.newtons) })) };
    const r = await unpack(await post(`/api/model/${part.id}/solve`, body));
    result = r; result.mode_name = r.failure; active = null; hover = null;
    viewer.setDisplacement(r.d0, r.d1);
    $("warp-label").hidden = false;
    $("warp").value = 0; warp();
    colorOptions("utilisation"); showResult(forces); showItems(); marks();
  });
};

const ADVICE = {
  "layers separate": "Layers are pulled or sheared apart here. Reorienting the print so the load runs along the layers usually helps most.",
  "strands separate": "Neighbouring strands are pulled apart within a layer. More walls, or walls that follow the load, help.",
  "strand breaks": "The strands themselves are overloaded, which is the strongest direction of the print. Add material here: more walls, more infill or a thicker section.",
  "crushing": "The plastic is crushed here. Spread the load over a larger area or add walls and infill.",
};
function showResult(forces) {
  const s = result.safety, level = !s ? ["✓", "No stress"] : s < 1 ? ["✕", "Likely to break"] : s < 2 ? ["!", "Little margin"] : ["✓", "Likely to hold"];
  const total = forces.length === 1 && s ? `<dt>Estimated breaking force</dt><dd>${num(forces[0].newtons * s, 2)} N (${num(forces[0].newtons * s / 9.81, 2)} kg)</dd>` : "";
  const h = result.hotspot;
  $("result").innerHTML = `<p class="verdict">${level[0]} ${level[1]}</p>
    <p>${s ? `The part reaches its estimated strength at ${num(s, 2)}× this load.` : ""}</p>
    <dl>${total}<dt>First to fail</dt><dd>${result.mode_name}</dd>
    <dt>At height</dt><dd>${num(h[2] - part.min[2])} mm</dd>
    <dt>Largest movement</dt><dd>${num(result.max_displacement, 2)} mm</dd></dl>
    ${s ? `<p>${ADVICE[result.mode_name]}</p><button id="weak">Show weakest spot</button>` : ""}
    ${result.dropped_fraction > .001 ? `<p class="quiet">${num(result.dropped_fraction * 100, 2)} % of the plastic does not touch a supported piece and was left out.</p>` : ""}
    <p class="quiet">An estimate for one steady load on a well-bonded print. Allow a margin of 2 to 3, and test anything that matters.</p>
    <p class="quiet">${result.elements.toLocaleString("en")} elements, ${result.seconds} s.</p>`;
  $("result").hidden = false;
  if (s) $("weak").onclick = () => {  // cut the part open just above the critical strand
    colorOptions("utilisation");
    $("cut").value = Math.min(h[2] + part.layer_height * .6, part.max[2]); $("cut").oninput();
    $("warp").value = 0; warp();
  };
}
function stale() {
  if (!result) return;
  clearResult(); say("The setup changed. Analyze again to update the result.");
}
function clearResult() {
  result = null; say("");
  viewer.setDisplacement(null, null);
  $("result").hidden = $("warp-label").hidden = $("hide-label").hidden = $("tip").hidden = true;
  viewer.set("warp", 0); $("hide").value = 0; viewer.set("hideBelow", -1e9);
  colorOptions("feature");
}

// ---------- coloring
const FEATURE_GROUPS = [["Walls", [1, 2]], ["Solid layers", [3, 5, 6]], ["Infill", [4]], ["Other", [0, 7]]];
const palette = () => dark.matches
  ? { heat: ["#5a5f66", "#8f4a44", "#d2504a", "#f08a6c", "#ffe0d2"], signed: ["#6aabf1", "#2370cd", "#383838", "#b93c3d", "#f39a96"],
      groups: ["#338ced", "#00a888", "#e76624", "#8a8a8a"], modes: ["#338ced", "#e76624", "#00a888", "#8a8a8a"], none: "#2b2b2b" }
  : { heat: ["#e3e5e8", "#f6c0a6", "#ee7d5e", "#c93233", "#6f0f1b"], signed: ["#0e3d7e", "#519ced", "#e6e6e6", "#ec6a62", "#8c1a20"],
      groups: ["#257de0", "#00b894", "#f47230", "#9a9a9a"], modes: ["#257de0", "#f47230", "#00b894", "#9a9a9a"], none: "#cfcfcf" };

function colorOptions(selected) {
  const opts = result ? [["utilisation", "Stress vs. strength"], ["mode", "How it would fail"], ["layer", "Stress between layers"],
    ["strand", "Stress along strands"], ["bond", "Stress between strands"], ["move", "Movement"], ["feature", "Print feature"]] : [["feature", "Print feature"]];
  $("color").innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  $("color").value = selected; recolor();
}
$("color").onchange = recolor;
dark.addEventListener("change", () => { if (geo) { recolor(); marks(); } });

function recolor() {
  const by = $("color").value, n = geo.feature.length, v = new Float32Array(n), P = palette(), L = $("legend");
  const keys = (names, colors) => names.map((t, i) => `<div class="key"><i style="background:${colors[i]}"></i>${t}</div>`).join("");
  const bar = (name, stops, ticks) => `${name}<div class="bar" style="background:linear-gradient(90deg,${stops})"></div><div class="ticks">${ticks.map(t => `<span>${t}</span>`).join("")}</div>`;
  let stops;
  if (by === "feature") {
    const group = new Map(FEATURE_GROUPS.flatMap(([, ids], g) => ids.map(i => [i, g])));
    for (let i = 0; i < n; i++) v[i] = (group.get(geo.feature[i]) + .5) / 4;
    stops = { steps: P.groups }; L.innerHTML = keys(FEATURE_GROUPS.map(g => g[0]), P.groups);
  } else if (by === "mode") {
    for (let i = 0; i < n; i++) v[i] = Number.isNaN(result.utilisation[i]) ? NaN : (result.mode[i] + .5) / 4;
    stops = { steps: P.modes }; L.innerHTML = keys(setup.modes.map(m => m[0].toUpperCase() + m.slice(1)), P.modes);
  } else if (by === "utilisation" || by === "move") {
    let top = result.peak, name = "Share of strength used", unit = x => `${num(x * 100, 2)} %`;
    if (by === "move") { top = result.max_displacement; name = "Movement"; unit = x => `${num(x, 2)} mm`; }
    top = top || 1;
    for (let i = 0; i < n; i++) v[i] = Number.isNaN(result.utilisation[i]) ? NaN
      : (by === "move" ? Math.hypot(result.d0[3 * i], result.d0[3 * i + 1], result.d0[3 * i + 2]) : result.utilisation[i]) / top;
    stops = P.heat; L.innerHTML = bar(name, stops, [unit(0), unit(top / 2), unit(top)]);
  } else {
    const a = result[by], sorted = Float32Array.from(a.filter(x => !Number.isNaN(x)), Math.abs).sort(), top = sorted[Math.floor(sorted.length * .998)] || 1;
    for (let i = 0; i < n; i++) v[i] = Math.min(Math.max(.5 + a[i] / top / 2, 0), 1);
    stops = P.signed; L.innerHTML = bar(`${$("color").selectedOptions[0].text} (MPa)`, stops, [`${num(-top, 2)} pressed`, "0", `${num(top, 2)} pulled`]);
  }
  L.hidden = false;
  viewer.setColors(v, stops, P.none);
  $("hide-label").hidden = by !== "utilisation";
  hide();
}

function hide() {
  $("tip").hidden = true;
  const on = $("color").value === "utilisation", t = Number($("hide").value);
  viewer.set("hideBelow", on && t > 0 ? t : -1e9);
  if (on && result) $("hide-out").value = t ? `${num(t * result.peak * 100, 2)} %` : "off";
}
$("hide").oninput = hide;
$("cut").oninput = () => {
  $("tip").hidden = true;
  const z = Number($("cut").value), all = z >= part.max[2] - 1e-6;
  viewer.set("cut", all ? 1e9 : z + 1e-3); $("cut-out").value = all ? "all layers" : `${(z - part.min[2]).toFixed(1)} mm`;
};
function warp() {
  $("tip").hidden = true;
  const max = result?.max_displacement ? .25 * viewer.span / result.max_displacement : 0, w = $("warp").value ** 2 * max;
  viewer.set("warp", w); $("warp-out").value = w ? `${num(w, 2)}×` : "off";
}
$("warp").oninput = warp;

// ---------- start
$("open").onclick = () => $("file").click();
$("file").onchange = e => { open(e.target.files[0]); e.target.value = ""; };
addEventListener("dragover", e => { e.preventDefault(); $("view").classList.add("drop"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("view").classList.remove("drop"); });
addEventListener("drop", e => { e.preventDefault(); $("view").classList.remove("drop"); open(e.dataTransfer.files[0]); });

try {
  setup = await (await api("/api/setup")).json();
  const fill = (id, list, label = x => x) => { $(id).innerHTML = list.map(v => `<option value="${esc(v)}">${esc(label(v))}</option>`).join(""); };
  fill("preset", Object.keys(setup.materials));
  if (setup.slicer) {
    const short = v => v.split(" @")[0];
    fill("s-process", setup.slicer.process, short); fill("s-filament", setup.slicer.filament, short); fill("s-pattern", setup.slicer.patterns);
    $("s-process").value = setup.slicer.process.find(p => p.startsWith("0.20mm Standard")) || setup.slicer.process[0];
    $("s-filament").value = setup.slicer.filament.find(p => /^Anycubic PLA @/.test(p)) || setup.slicer.filament[0];
  }
} catch (e) { say(e.message); }
