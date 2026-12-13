// Runs the web page's script (zimage_consumer/ui/index.html) in Node, against a small fake
// DOM and a fake server whose answers the scenario holds and releases: for the tests of
// tests/test_ui_page.py that need the script itself, not only its text.
//
//     node tests/page_harness.js PAGE SCENARIO
//
// Prints one JSON object: what the scenario saw. A scenario is a function of `page` below.
"use strict";
const fs = require("fs");
const vm = require("vm");

const [pagePath, scenarioName] = process.argv.slice(2);
const html = fs.readFileSync(pagePath, "utf8");
const source = html.slice(html.indexOf("<script>") + "<script>".length, html.indexOf("</script>"));
const markup = html.slice(0, html.indexOf("<script>"));

process.on("unhandledRejection", (error) => { console.error(error && error.stack || error); process.exit(3); });

// ---- the fake DOM ---------------------------------------------------------------------
class Element {
  constructor(tag) {
    this.tagName = tag; this.children = []; this.dataset = {}; this.attributes = {};
    this.hidden = false; this.disabled = false; this.value = ""; this.title = ""; this.className = "";
    this._text = "";
    this.style = { setProperty() {} };
    const classes = new Set();
    this.classList = {
      toggle(name, on) { if (on === undefined) on = !classes.has(name); if (on) classes.add(name); else classes.delete(name); return on; },
      add(name) { classes.add(name); }, remove(name) { classes.delete(name); }, contains(name) { return classes.has(name); },
    };
  }
  get textContent() { return this._text + this.children.map((c) => typeof c === "string" ? c : c.textContent).join(""); }
  set textContent(text) { this._text = String(text); this.children = []; }
  set innerHTML(text) { this._text = ""; this.children = []; }
  get firstElementChild() { return this.children.find((c) => typeof c !== "string") || null; }
  get lastElementChild() { return [...this.children].reverse().find((c) => typeof c !== "string") || null; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ""; this.children = []; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  querySelector(selector) {
    const name = selector.replace(/^\./, "");
    return this.children.find((c) => typeof c !== "string" && c.classList.contains(name)) || null;
  }
  addEventListener(type, fn) { (this.listeners ||= {})[type] = fn; }
  focus() {} select() {} scrollIntoView() {}
}

// One page: its elements, storage, server and script, made again by load().
let elements, storage, session, documentListeners, windowListeners, context, events;
let held, pending, posts, requests, serverInfo, defaults, planFor, way, modelsState, reloaded, historyItems, reads, typed, texts, refuse;
let lostImages, deaf, uploads;  // the input images the server no longer has; see fetch; the ids asked for
let tabOpen, tabSizes;  // the tab the user is in ("text", "image"), and the sizes typed in the others
let refuseWrites = false;  // the browser refuses every write to its storage (blocked), or "new": new values only (full)

function newPage() {
  elements = new Map();
  // The page's elements with an id, hidden as the markup has them; the buttons of the
  // presets and of the modes, with their data attributes.
  for (const m of markup.matchAll(/<(\w+)\b([^>]*)\bid="([\w-]+)"([^>]*)>/g)) {
    const node = new Element(m[1]);
    node.hidden = /\shidden\b/.test(m[2] + m[4]);
    node.disabled = /\sdisabled\b/.test(m[2] + m[4]);
    elements.set(m[3], node);
  }
  for (const [id, attr] of [["presets", "preset"], ["mode", "mode"]]) {
    const block = markup.slice(markup.indexOf(`id="${id}"`));
    const inner = block.slice(0, block.indexOf("</div>"));
    for (const m of inner.matchAll(new RegExp(`<button\\b([^>]*)\\bdata-${attr}="(\\w+)"`, "g"))) {
      const b = new Element("button"); b.dataset[attr] = m[2]; b.disabled = /\sdisabled\b/.test(m[1]);
      elements.get(id).append(b);
    }
  }
  documentListeners = {};
  storage = new Map(); session = new Map();
  held = { plan: false, defaults: false, compare: false, info: false, image: false, check: false };
  lostImages = new Set(); deaf = false; uploads = [];
  pending = [];  // [{kind, body, release}] held answers, oldest first
  posts = [];  // the bodies of /api/generate, with how they were sent and what was wrong
  requests = [];  // every /api/plan body of the page's own plans
  way = null; modelsState = null; reloaded = 0; historyItems = []; reads = 0; refuse = null;
  // What the user typed or chose last, by the request's keys: what every request sent must
  // carry (INVALID: a value that must stop Generate). Kept by the user's actions below.
  typed = {};
  texts = {};  // the text typed into each field, as typed
  tabOpen = "text"; tabSizes = {};
  const own = elements, ownListeners = windowListeners = {};
  const document = {
    visibilityState: "visible",
    getElementById(id) { if (!own.has(id)) throw new Error(`no element #${id}`); return own.get(id); },
    createElement(tag) { return new Element(tag); },
    addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
  };
  // Each reads its map when called: reopen() puts the tab's maps back after newPage().
  const refused = () => { if (refuseWrites) throw new Error("QuotaExceededError: the storage is full"); };
  const store = (map) => ({ getItem: (k) => map().has(k) ? map().get(k) : null,
                            setItem: (k, v) => { refused(); map().set(k, String(v)); },
                            removeItem: (k) => { if (refuseWrites !== "new") refused(); map().delete(k); } });
  const localStorage = store(() => storage), sessionStorage = store(() => session);
  class EventSource { constructor() { this.onmessage = null; events = this; } }
  // The page's timers run FAST times faster, the harness's waits too (settle): their order is
  // the same, the tables take a fifth of the time.
  context = vm.createContext({
    document, localStorage, sessionStorage, fetch, EventSource, console, performance, Blob, AbortController,
    setTimeout: (fn, ms, ...args) => setTimeout(fn, (ms || 0) / FAST, ...args), clearTimeout,
    setInterval: (fn, ms, ...args) => setInterval(fn, (ms || 0) / FAST, ...args), clearInterval,
    navigator: {}, location: { reload() { reloaded++; } },
    addEventListener: (type, fn) => { (ownListeners[type] ||= []).push(fn); },  // the window's
  });
}

// ---- the fake server -------------------------------------------------------------------
const INPUTS = ["prompt", "width", "height", "mode", "vram_gib", "ram_gib", "image", "strength", "made_from"];

// What is wrong with sending `body` now: Generate's rule, checked from outside the page. The
// plan on screen must answer exactly these inputs, fit, and nothing that can change the
// request or its admission may be on its way (the comparison with Fastest may: it only offers
// a shortcut; an upload for the image tab may, in the text tab). Every field must be what the
// user typed, never a value drawn over it. The text tab sends nothing of the input image, the
// image tab nothing without one.
function wrong(body) {
  const shown = run("plan");
  const problems = [];
  const own = pending.filter((p) => !["compare", "check"].includes(p.kind) && !(p.signal && p.signal.aborted)
                                    && !(p.kind === "image" && tabOpen === "text"));
  if (tabOpen === "text") for (const k of ["image", "strength", "made_from"]) if (k in body) problems.push(`${k}: sent by the text tab`);
  if (tabOpen === "image" && !body.image) problems.push("the image tab without an image");
  if (own.length) problems.push(`${own.length} answer(s) still on their way`);
  const timer = run("planTimer");  // Node's own record of the timer: fired or cleared, it is destroyed
  if (timer && !timer._destroyed) problems.push("a plan still to be asked");
  if (!shown) problems.push("no plan");
  else {
    if (!shown.ok) problems.push("the plan refused it");
    for (const k of INPUTS) if (String(shown.asked[k]) !== String(body[k])) problems.push(`${k}: sent ${body[k]}, planned ${shown.asked[k]}`);
  }
  for (const [key, value] of Object.entries(typed)) {
    if (["image", "strength"].includes(key) && tabOpen === "text") continue;  // kept for the image tab
    if (value === INVALID) problems.push(`${key}: sent ${body[key]}, while the ${key} typed is not valid`);
    else if (body[key] !== value) problems.push(`${key}: sent ${body[key]}, typed ${value}`);
  }
  // The seed is no input of the plan: it must be the one on screen.
  if (body.seed !== elements.get("seed").value) problems.push(`seed: sent ${body.seed}, shown ${elements.get("seed").value}`);
  return problems;
}

// What a field's text gives, by the page's documented rules (not its code): a size is a
// multiple of 16 from 256 to 2048, a seed a whole number from 0 to 2^63 - 1.
const INVALID = "(not valid)";
function typedValue(id, text) {
  if (id === "seed") return /^[0-9]{1,19}$/.test(text.trim()) && BigInt(text.trim()) < 2n ** 63n ? BigInt(text.trim()).toString() : INVALID;
  const n = text.trim() === "" ? NaN : Number(text);
  return Number.isInteger(n) && n % 16 === 0 && n >= 256 && n <= 2048 ? n : INVALID;
}

function respond(data) { return { ok: true, statusText: "OK", json: async () => data }; }
function failure(error, more = {}) { return { ok: false, statusText: "Error", json: async () => ({ error, ...more }) }; }

// The input images: a file the user picks has the name of the image it is, which is also the id
// the server gives it; its pixels' digest, as a result's metadata has it, is `sha NAME`.
function picture(name, width = 512, height = 768, size = 1000) {
  const file = new Blob([name], { type: "image/png" });
  return Object.defineProperties(file, { answer: { value: { image: name, width, height } }, size: { value: size } });
}
// What the server says of `made_from` before it plans (server.App._check_source).
function otherSource(body) {
  if (body.made_from && body.made_from[0] !== `sha ${body.image}`)
    return failure(body.image ? "started from another image" : "started from an image", { other_source: true });
  return body.image && lostImages.has(body.image) ? failure("the input image is no longer on the server", { other_source: false }) : null;
}
// An answer held until its release(), or failed by release(error). Aborted, the request fails at
// once; `deaf`: its answer was already on its way, and comes.
function hold(waiting, answer, deaf = false) {
  return new Promise((resolve, reject) => {
    waiting.release = (error) => resolve(error ? failure(error) : answer());
    pending.push(waiting);
    if (waiting.signal && !deaf) waiting.signal.addEventListener("abort", () => {
      if (pending.includes(waiting)) pending.splice(pending.indexOf(waiting), 1);
      reject(new Error("aborted"));
    });
  });
}
function fetch(path, options = {}) {
  const file = options.body instanceof Blob;
  if (options.body && options.headers["Content-Type"] !== (file ? "application/octet-stream" : "application/json"))
    return Promise.reject(new Error(`${path}: sent as ${options.headers["Content-Type"]}`));
  const body = file ? options.body : options.body ? JSON.parse(options.body) : undefined;
  if (path === "/api/image") {
    const answer = file ? body.answer : { image: body.file, width: 1024, height: 1024 };
    uploads.push(answer.image);
    const kept = () => { lostImages.delete(answer.image); return respond(answer); };
    if (!held.image) return Promise.resolve(kept());
    return hold({ kind: "image", body, signal: options.signal }, kept, deaf);
  }
  if (path.startsWith("/api/image/")) {  // does the server still have it?
    const answer = { ok: !lostImages.has(path.slice("/api/image/".length)) };
    if (!held.check) return Promise.resolve(answer);
    return new Promise((resolve) => pending.push({ kind: "check", release: () => resolve(answer) }));
  }
  if (path === "/api/info") {
    if (!held.info) return Promise.resolve(respond(serverInfo));
    return new Promise((resolve) => pending.push({ kind: "info", body, release: () => resolve(respond(serverInfo)) }));
  }
  if (path === "/api/history") return Promise.resolve(respond(historyItems));
  if (path === "/api/models") return Promise.resolve(respond(JSON.parse(JSON.stringify(modelsState))));
  if (path === "/api/generate") {
    if (refuse) return Promise.resolve(failure(refuse));  // the server refused it: no image
    posts.push({ ...body, way, wrong: wrong(body) });
    // "New random seed for each image": the seed typed is sent once; the page draws the next.
    if (run("settings.newSeed")) delete typed.seed;
    return Promise.resolve(respond({ id: posts.length }));
  }
  if (path === "/api/plan" || path === "/api/defaults") {
    // The page's own plans ask with the budget on screen; the comparison with Fastest
    // (compareFastest) with another: no plan of these inputs, held only when held.compare.
    const own = path === "/api/defaults" || run("[settings.vram, settings.ram]").join() === [body.vram_gib, body.ram_gib].join();
    const kind = path === "/api/defaults" ? "defaults" : own ? "plan" : "compare";
    if (kind === "plan") requests.push(body);
    if (kind === "defaults") reads++;
    const free = { ...defaults };  // the free memory when it was asked
    const answer = () => kind === "defaults" ? respond(free) : otherSource(body) || respond({ ...planFor(body), asked: body });
    if (!held[kind]) return Promise.resolve(answer());
    return hold({ kind, body, signal: options.signal }, answer);
  }
  return Promise.reject(new Error(`unexpected ${path}`));
}

const run = (code) => vm.runInContext(code, context);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const FAST = 5;
const settle = () => sleep(250 / FAST);  // the plan's debounce (120 ms, at FAST) and the answers' microtasks

// ---- what the page shows, and what the user does -----------------------------------------
function find(node, test) {
  if (!node || typeof node === "string") return null;
  if (test(node)) return node;
  for (const child of node.children) { const hit = find(child, test); if (hit) return hit; }
  return null;
}
// The user is in the tab `name` from now on.
function entered(name) {
  if (name === tabOpen) return;
  tabSizes[tabOpen] = { width: typed.width, height: typed.height };
  delete typed.width; delete typed.height;
  for (const [key, value] of Object.entries(tabSizes[name] || {})) if (value !== undefined) typed[key] = value;
  tabOpen = name;
}
const page = {
  get generateDisabled() { return elements.get("generate").disabled; },
  get estimate() { return elements.get("estimate").textContent; },
  get budget() { return run("({ preset: settings.preset, vram: settings.vram, ram: settings.ram })"); },
  stored() { return storage.get("zic.settings") ?? null; },
  // The user's actions, as a browser delivers them; each notes what the user chose (typed).
  // A browser sends no click or input to a disabled control: nothing chosen, nothing typed.
  preset(name) {
    const button = elements.get("presets").children.find((b) => b.dataset.preset === name);
    if (button.disabled) return;
    delete typed.vram_gib; delete typed.ram_gib;  // the preset's budget, checked by the rows' `want`
    button.onclick();
  },
  // Text typed into the width, the height or the seed: no event until the field is left.
  fill(id, text) { elements.get(id).value = text; texts[id] = text; typed[id] = typedValue(id, text); },
  leave(id) { const field = elements.get(id); field.listeners.change({ target: field }); },
  slide(id, value) {
    const slider = elements.get(id);
    if (slider.disabled) return;
    slider.value = String(value);
    typed[`${id}_gib`] = +(+value).toFixed(1);
    slider.listeners.input({ target: slider });
  },
  mode(name) { typed.mode = name; elements.get("mode").children.find((b) => b.dataset.mode === name).onclick(); },
  size(width) {
    const chip = find(elements.get("sizes"), (n) => n.dataset.w === width);
    typed.width = chip.dataset.w; typed.height = chip.dataset.h;
    chip.onclick();
  },
  check(on) { const box = elements.get("newSeed"); box.checked = on; box.onchange({ target: box }); },
  fix() { delete typed.vram_gib; delete typed.ram_gib; find(elements.get("estimate"), (n) => n.tagName === "button").onclick(); },
  // A tab pressed, or opened by another choice (`entered`): each has its own size.
  tab(name) { entered(name); elements.get("tabs").children.find((b) => b.dataset.task === name).onclick(); },
  // An arrow key on the tabs, from the one open.
  arrow(key) { entered(tabOpen === "text" ? "image" : "text"); elements.get("tabs").listeners.keydown({ key, preventDefault() {} }); },
  // "Use these settings" of the image shown: its request is what the user chose.
  restore() {
    const button = find(elements.get("infoMeta"), (n) => n.tagName === "button" && n.textContent === "Use these settings");
    const r = historyItems.find((h) => h.file === run("selected")).metadata.request;
    const image = r.image_sha256 ? { image: typed.image ?? run("settings.image") ?? undefined, strength: r.strength } : { image: typed.image, strength: typed.strength };
    for (const key of Object.keys(image)) if (image[key] === undefined) delete image[key];
    entered(r.image_sha256 ? "image" : "text");
    typed = { ...image, prompt: r.prompt, width: r.width, height: r.height, seed: r.seed, mode: r.mode, vram_gib: r.vram_gib, ram_gib: r.ram_gib };
    button.onclick();
  },
  // An input image: picked, pasted or dropped, a result taken as one, removed. The size follows it.
  choose(file, how = "pick") {
    entered("image"); typed.image = file.size <= 64 * 2 ** 20 ? file.answer.image : undefined;
    delete typed.width; delete typed.height;
    if (how === "pick") {
      let input = null;
      const document = run("document"), create = document.createElement;
      document.createElement = (tag) => { const node = create(tag); if (tag === "input") { input = node; node.click = () => {}; } return node; };
      elements.get(elements.get("pickImage").hidden ? "replaceImage" : "pickImage").onclick();
      document.createElement = create;
      input.files = [file]; input.onchange();
    } else if (how === "paste") for (const fn of documentListeners.paste) fn({ clipboardData: { files: [file] }, preventDefault() {} });
    else for (const fn of documentListeners.drop) fn({ dataTransfer: { files: [file] }, preventDefault() {} });
  },
  startFrom() {
    entered("image"); typed.image = run("selected"); delete typed.width; delete typed.height;
    find(elements.get("infoMeta"), (n) => n.tagName === "button" && n.textContent === "Start from this image").onclick();
  },
  remove() { typed.image = undefined; elements.get("dropImage").onclick(); },
  get estimateButton() { return find(elements.get("estimate"), (n) => n.tagName === "button"); },
  // A browser sends no click to a disabled button: Ctrl+Enter has only generate()'s own guard.
  click() { way = "button"; const b = elements.get("generate"); if (!b.disabled) b.onclick(); },
  ctrlEnter() { way = "keys"; for (const fn of documentListeners.keydown || []) fn({ key: "Enter", ctrlKey: true, metaKey: false, preventDefault() {} }); },
  // Both ways of generating, now: what each sent is in `posts`.
  tryGenerate() { page.click(); page.ctrlEnter(); },
  type(text) { const prompt = elements.get("prompt"); prompt.value = text; typed.prompt = text; prompt.listeners.input({ target: prompt }); },
  snapshot(label) {
    return { label, disabled: page.generateDisabled, estimate: page.estimate, ...page.budget, posts: posts.length };
  },
};

// A plan with the least VRAM and RAM this request needs (Lightest rounds them up to the
// sliders' steps: 2.1 GiB of VRAM, then 3.5 GiB of RAM at 1024²; 1.9 and 2.5 below a
// megapixel). MINIMUM may change (the server's minimum moved: other programs, another
// runtime). A long prompt (LONG characters or more: its tokens) needs LONG_VRAM GiB of VRAM.
// Below its minimum's VRAM a plan is refused.
let MINIMUM;
const SMALL = { vram: 1.83, ram: 2.4 }, LONG = 200, LONG_VRAM = 2.6;
function fitting(body) {
  let least = body.width * body.height < 1024 * 1024 ? SMALL : MINIMUM;
  if ((body.prompt || "").length >= LONG) least = { ...least, vram: Math.max(least.vram, LONG_VRAM) };
  if (body.vram_gib < least.vram)
    return { ok: false, reason: `this request needs ${least.vram} GiB of VRAM`, needs: { vram_GiB: least.vram }, minimum: least };
  return {
    ok: true, total: 30, range: [28, 32], exact: body.mode === "exact", bound: "compute", compile: 0,
    seconds: { load: 0, compile: 0, encode: 1, transformer_load: 2, denoise: 24, decode: 3, step: 3 },
    memory: { vram_peak_gib: Math.min(body.vram_gib, 3), ram_peak_gib: Math.min(body.ram_gib, 4), ram_cache_gib: 1, decode_host_gib: 0 },
    layout: { resident_blocks: 10, slots: 2, tokens: 4096, cached_dit_blocks: 4, cached_text_layers: 0 },
    profile: { dit: "bf16", text: "bf16", decode: "full", step_cache: [] },
    gives_up: [], minimum: least,
  };
}
const LAPTOP = { vram_gib: 5.5, ram_gib: 7.5, device_total_gib: 6.0, ram_total_gib: 15.7, ram_available_gib: 8.5 };
const MORE_FREE = { ...LAPTOP, ram_gib: 10.5, ram_available_gib: 11.5 };  // later: other programs closed
const info = (over = {}) => ({ sizes: [{ label: "1024²", width: 1024, height: 1024 }, { label: "768²", width: 768, height: 768 }],
                                steps: 8, out: "outputs", models: false,
                                modes: {}, setup: false, device: "GPU", machine: "laptop", defaults: LAPTOP,
                                fp8_available: false, lossless_available: false, convrot_available: false, ...over });

// The page loaded again in the same tab (its own location.reload(), or F5): the page left
// first (pagehide, at the last moment: what was done while the reload was on its way is in),
// then the same storage (local and this tab's session), server and history, a new document and
// script. What the user typed is still what they meant. `meanwhile`: what happens between the
// page left and the new page reading the storage (another tab saving its settings).
// `discarded`: the tab hidden, then discarded by the browser and loaded again when it is shown,
// with no pagehide (Chrome's Memory Saver, a phone).
async function reopen(meanwhile = null, discarded = false) {
  if (discarded) {
    const document = run("document");
    document.visibilityState = "hidden";
    for (const fn of documentListeners.visibilitychange || []) fn({});
  } else for (const fn of windowListeners.pagehide || []) fn({ persisted: false });
  if (meanwhile) await meanwhile();
  const kept = { storage, session, typed, texts, tabOpen, tabSizes, historyItems, posts, serverInfo };
  newPage();
  ({ storage, session, typed, texts, tabOpen, tabSizes, historyItems, posts, serverInfo } = kept);
  run(source);
  await settle();
}

async function load(settings, over, shots = []) {
  newPage();
  historyItems = shots;
  if (settings) storage.set("zic.settings", JSON.stringify(settings));
  serverInfo = info(over); defaults = serverInfo.defaults; planFor = fitting; MINIMUM = { vram: 2.03, ram: 3.2 };
  run(source);
  await settle();
}

const SAVED = { prompt: "a red fox in fresh snow", width: 1024, height: 1024, seed: "42", newSeed: false, mode: "exact" };
const LONG_PROMPT = "a red fox in fresh snow, ".repeat(12);
const CUSTOM = { ...SAVED, preset: "custom", vram: 3, ram: 4 };
const IDLE = { engine: true, ready: true, warming: false, current: null, queue: [], recent: [] };
const event = (state) => events.onmessage({ data: JSON.stringify(state) });
// An image of the history, made with `request` ("Use these settings" puts it back).
const FOX = { prompt: SAVED.prompt, width: 1024, height: 1024, seed: "42", mode: "exact", vram_gib: 3, ram_gib: 4 };
const LIGHTHOUSE = { prompt: "a lighthouse in fog", width: 768, height: 1024, seed: "99", mode: "performance", vram_gib: 3.5, ram_gib: 5 };
const shot = (request, file = "zic-1.png") => ({ file, metadata: {
  request, exact: request.mode === "exact", profile: { dit: "bf16", text: "bf16", decode: "full", step_cache: [] },
  seconds: { total: 30 }, predicted_seconds: 30, pixels_sha256: "0".repeat(64) } });
// The Models panel of a server with everything installed: drawn by the page (renderModels).
const MODELS_IDLE = {
  current: null, queue: [], recent: [], free_bytes: 1e11, profile: true, compile: null,
  engine: { ready: true, building: false, error: null },
  packs: Object.fromEntries(["exact", "performance"].map((name) => [name, {
    title: name, ready: true, plan: [], download_bytes: 0, peak_bytes: 0, disk_bytes: 0, extras: [] }])),
  components: [], triton: { state: "available", pin: null, torch: "2.9", problem: null },
};

// Every input of the page, each a way to change what Generate would send. `start`: the
// settings saved before the page loads; `before`: the server changed meanwhile; `act`: the
// input; `want`: the request sent once every answer has come (sent: false, none: refused).
const INPUT_ROWS = [
  { name: "the prompt", start: CUSTOM, act: () => page.type("a grey wolf at dusk"),
    want: { prompt: "a grey wolf at dusk", vram_gib: 3, ram_gib: 4 } },
  { name: "a long prompt that no longer fits", start: { ...CUSTOM, vram: 2.5 }, act: () => page.type(LONG_PROMPT),
    want: { sent: false } },
  { name: "the width", start: CUSTOM, act: () => { page.fill("width", "768"); page.leave("width"); },
    want: { width: 768, height: 1024 } },
  { name: "a size", start: CUSTOM, act: () => page.size(768), want: { width: 768, height: 768 } },
  { name: "the mode", start: CUSTOM, act: () => page.mode("performance"), want: { mode: "performance" } },
  { name: "the VRAM slider", start: CUSTOM, act: () => page.slide("vram", "4.2"), want: { vram_gib: 4.2, ram_gib: 4 } },
  { name: "the RAM slider", start: CUSTOM, act: () => page.slide("ram", "6.5"), want: { vram_gib: 3, ram_gib: 6.5 } },
  { name: "Fastest", start: CUSTOM, act: () => page.preset("fastest"), want: { vram_gib: 5.5, ram_gib: 7.5, preset: "fastest" } },
  { name: "Balanced", start: CUSTOM, act: () => page.preset("balanced"), want: { vram_gib: 4, ram_gib: 6, preset: "balanced" } },
  { name: "Lightest", start: { ...CUSTOM, vram: 5.5, ram: 14 }, act: () => page.preset("lightest"),
    want: { vram_gib: 2.1, ram_gib: 3.5, preset: "lightest" } },
  { name: "Custom", start: { ...SAVED, preset: "lightest", vram: 2.1, ram: 3.5 }, act: () => page.preset("custom"),
    want: { vram_gib: 2.1, ram_gib: 3.5, preset: "custom" } },
  { name: "Lightest chosen again, its minimum moved", start: { ...SAVED, preset: "lightest", vram: 2.1, ram: 3.5 },
    before: () => { MINIMUM = { vram: 2.03, ram: 2.6 }; }, act: () => page.preset("lightest"),
    want: { vram_gib: 2.1, ram_gib: 3, preset: "lightest" } },
  { name: "Fastest chosen again, the free memory moved", start: { ...SAVED, preset: "fastest" },
    before: () => { defaults = { ...LAPTOP, vram_gib: 5.0, ram_gib: 7.0 }; }, act: () => page.preset("fastest"),
    want: { vram_gib: 5, ram_gib: 7, preset: "fastest" } },
  { name: "Custom chosen again", start: CUSTOM, act: () => page.preset("custom"), want: { vram_gib: 3, ram_gib: 4, preset: "custom" } },
  { name: "Custom while Fastest reads the free memory", start: CUSTOM, act: () => { page.preset("fastest"); page.preset("custom"); },
    want: { vram_gib: 3, ram_gib: 4, preset: "custom" } },
  { name: "the RAM slider while Fastest reads the free memory", start: CUSTOM,
    act: () => { page.preset("fastest"); page.slide("ram", "3.5"); },
    want: { vram_gib: 3, ram_gib: 3.5, preset: "custom" } },
  { name: "a width typed, its field not left", start: CUSTOM, act: () => page.fill("width", "768"),
    want: { width: 768, height: 1024 } },
  { name: "a seed typed, its field not left", start: CUSTOM, act: () => page.fill("seed", "7"),
    want: { seed: "7", vram_gib: 3, ram_gib: 4 } },
  { name: "Fastest chosen twice, its reads crossed", start: CUSTOM,
    act: () => { page.preset("fastest"); defaults = { ...LAPTOP, vram_gib: 3, ram_gib: 5 }; page.preset("fastest"); },
    want: { vram_gib: 3, ram_gib: 5, preset: "fastest" } },
  { name: "an image refused when it ran (the server's answer changed)", start: CUSTOM,
    before: () => event(IDLE),  // the first event (it plans again too), answered before the input
    act: () => {
      MINIMUM = { vram: 3.4, ram: 3.2 };  // the memory free now: the same request no longer fits
      event({ ...IDLE, recent: [{ id: 1, status: "refused", error: "needs 3.4 GiB of VRAM" }] });
    }, want: { sent: false } },
  { name: "a size that Lightest follows", start: { ...SAVED, preset: "lightest", vram: 2.1, ram: 3.5 },
    act: () => page.size(768),
    want: { width: 768, height: 768, vram_gib: 1.9, ram_gib: 2.5, preset: "lightest" } },
  { name: "the refusal's fix", start: { ...CUSTOM, vram: 1.9 }, act: () => page.fix(),
    want: { vram_gib: 2.1, ram_gib: 4, preset: "custom" } },
  { name: "the warm-up over (the same inputs planned again)", start: CUSTOM,
    act: () => event(IDLE), want: { vram_gib: 3, ram_gib: 4 } },
  // External review 7, P2-1: every budget replaced drops a preset's read still on its way.
  { name: "Use these settings", start: CUSTOM, shots: [shot(LIGHTHOUSE)], act: () => page.restore(),
    want: { ...LIGHTHOUSE, preset: "custom" } },
  { name: "Use these settings while Fastest reads the free memory (the same preset)", start: CUSTOM,
    shots: [shot({ ...FOX, vram_gib: 5.5, ram_gib: 7.5 })],  // Fastest's budget when the page loaded
    act: () => { defaults = { ...LAPTOP, ram_gib: 10.5 }; page.preset("fastest"); page.restore(); },
    want: { vram_gib: 5.5, ram_gib: 7.5, preset: "custom" } },
  // External review 7, round 2 (P2-A): a budget put back is Custom, even one that is a preset's
  // now: only a click on Fastest or Balanced makes a load read the free memory for it.
  { name: "Use these settings on Fastest's budget", start: CUSTOM, shots: [shot({ ...FOX, vram_gib: 5.5, ram_gib: 7.5 })],
    act: () => page.restore(), want: { vram_gib: 5.5, ram_gib: 7.5, preset: "custom" } },
  { name: "Use these settings on Balanced's budget", start: CUSTOM, shots: [shot({ ...FOX, vram_gib: 4, ram_gib: 6 })],
    act: () => page.restore(), want: { vram_gib: 4, ram_gib: 6, preset: "custom" } },
  { name: "Use these settings while Fastest reads the free memory (Custom)", start: CUSTOM, shots: [shot(LIGHTHOUSE)],
    act: () => { defaults = { ...LAPTOP, ram_gib: 10.5 }; page.preset("fastest"); page.restore(); },
    want: { ...LIGHTHOUSE, preset: "custom" } },
  { name: "Lightest while Fastest reads the free memory", start: CUSTOM,
    act: () => { page.preset("fastest"); page.preset("lightest"); }, want: { vram_gib: 2.1, ram_gib: 3.5, preset: "lightest" } },
  { name: "Balanced while Fastest reads the free memory", start: CUSTOM,
    act: () => { page.preset("fastest"); page.preset("balanced"); }, want: { vram_gib: 4, ram_gib: 6, preset: "balanced" } },
  { name: "the VRAM slider while Balanced reads the free memory", start: CUSTOM,
    act: () => { page.preset("balanced"); page.slide("vram", "2.5"); }, want: { vram_gib: 2.5, ram_gib: 4, preset: "custom" } },
];

// The input image (external review of 0.3.0, P1-1 and P2-2): whatever is chosen, removed or put
// back while one is loading, and a reload meanwhile, Generate sends nothing but what the plan on screen answered for
// the last choice. `start`: the settings saved; `shots`: the history; `act`: what the user
// does, `tick()` letting every answer held so far in; `fail`: the uploads that fail; `want`:
// the request sent at the end, or none (sent: false); `says`, `button`: what the estimate then
// says and offers. An image chosen opens the image tab; the text tab never waits for it.
const WITH_A = { ...CUSTOM, image: "A", strength: 4 };
const OF_A = { ...FOX, width: 640, height: 512, image_sha256: "sha A", strength: 0.25 };  // a result made from A
const FROM_A = ["sha A", 640, 512];
const CHOOSE = "Choose the image to start from.", CHOOSE_THAT = "choose that image.", ANOTHER = "started from another image";
const IN_TEXT = { ...WITH_A, task: "text", width: 768, sizes: { image: [1024, 1024] } };  // the image tab has A
const IMAGE_ROWS = [
  { name: "another image", start: WITH_A, act: () => page.choose(picture("B")),
    want: { image: "B", width: 512, height: 768, strength: 0.5 } },
  { name: "the first image", start: CUSTOM, act: () => page.choose(picture("B")), want: { image: "B", width: 512, height: 768 } },
  { name: "an image pasted", start: WITH_A, act: () => page.choose(picture("B"), "paste"), want: { image: "B" } },
  { name: "an image dropped", start: WITH_A, act: () => page.choose(picture("B"), "drop"), want: { image: "B" } },
  { name: "a result as the input", start: WITH_A, shots: [shot(LIGHTHOUSE)], act: () => page.startFrom(), want: { image: "zic-1.png" } },
  { name: "two images, their uploads crossed", start: WITH_A,
    act: () => { page.choose(picture("B")); page.choose(picture("C", 256, 256)); }, want: { image: "C", width: 256, height: 256 } },
  { name: "the same image twice", start: WITH_A,
    act: () => { page.choose(picture("B")); page.choose(picture("B")); }, want: { image: "B", width: 512, height: 768 } },
  { name: "removed while another loads", start: WITH_A, act: () => { page.choose(picture("B")); page.remove(); }, want: { sent: false }, says: CHOOSE },
  { name: "an upload that fails", start: WITH_A, fail: ["B"],
    act: () => page.choose(picture("B")), want: { sent: false }, says: CHOOSE },
  { name: "a failed upload, then another", start: WITH_A, fail: ["B"],
    act: async (tick) => { page.choose(picture("B")); await tick(); page.choose(picture("C")); }, want: { image: "C" } },
  { name: "a file too large", start: WITH_A, act: () => page.choose(picture("B", 512, 768, 65 * 2 ** 20)), want: { sent: false }, says: CHOOSE },
  { name: "a file too large while another loads", start: WITH_A,
    act: () => { page.choose(picture("B")); page.choose(picture("C", 512, 768, 65 * 2 ** 20)); }, want: { sent: false }, says: CHOOSE },
  { name: "a width typed while it loads", start: WITH_A,
    act: () => { page.choose(picture("B")); page.fill("width", "768"); page.leave("width"); }, want: { image: "B", width: 768, height: 1024 } },
  { name: "a width typed while it loads, its field not left", start: WITH_A,
    act: () => { page.choose(picture("B")); page.fill("width", "768"); }, want: { image: "B", width: 768, height: 1024 } },
  { name: "the prompt typed while it loads", start: WITH_A,
    act: () => { page.choose(picture("B")); page.type("a grey wolf at dusk"); }, want: { image: "B", prompt: "a grey wolf at dusk" } },
  { name: "a text result's settings while it loads", start: WITH_A, shots: [shot(LIGHTHOUSE)],
    act: () => { page.choose(picture("B")); page.restore(); }, want: { ...LIGHTHOUSE, image: undefined } },
  { name: "the settings of a result from the image on screen, while another loads", start: WITH_A, shots: [shot(OF_A)],
    act: () => { page.choose(picture("B")); page.restore(); }, want: { sent: false }, says: ANOTHER, button: "Use the image chosen" },
  { name: "the settings of a result from the image that loads", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: () => { page.choose(picture("A")); page.restore(); }, want: { image: "A", made_from: FROM_A, width: 640, height: 512, strength: 0.25 } },
  { name: "the settings of a result from the image on screen", start: WITH_A, shots: [shot(OF_A)], act: () => page.restore(),
    want: { image: "A", made_from: FROM_A, width: 640, height: 512 } },
  { name: "the settings of a result from another image", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: () => page.restore(), want: { sent: false }, says: ANOTHER, button: "Use the image chosen" },
  { name: "the settings of a result from an image, with none", start: CUSTOM, shots: [shot(OF_A)],
    act: () => page.restore(), want: { sent: false }, says: CHOOSE_THAT },
  { name: "then that image chosen", start: CUSTOM, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.choose(picture("A")); },
    want: { image: "A", made_from: FROM_A, width: 640, height: 512 } },
  { name: "then that image chosen at once, before the refusal", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: () => { page.restore(); page.choose(picture("A")); }, want: { image: "A", made_from: FROM_A, width: 640, height: 512 } },
  { name: "then a third image chosen", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.choose(picture("C")); }, want: { sent: false }, says: ANOTHER, button: "Use the image chosen" },
  { name: "then a result as the input, and another image while it loads: a new start", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.startFrom(); page.choose(picture("C")); },
    want: { image: "C", made_from: undefined, width: 512, height: 768 } },
  { name: "then the user goes on with the image chosen", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.estimateButton.onclick(); }, want: { image: "B", made_from: undefined, width: 640 } },
  { name: "then the user goes back to the text tab", start: CUSTOM, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.tab("text"); },
    want: { image: undefined, strength: undefined, made_from: undefined, width: 1024, height: 1024 } },
  { name: "then the image removed", start: { ...WITH_A, image: "B" }, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.remove(); }, want: { sent: false }, says: CHOOSE },
  { name: "the settings accepted, then another image: a new start", start: WITH_A, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.choose(picture("B")); },
    want: { image: "B", made_from: undefined, width: 512, height: 768 } },
  { name: "the settings accepted, then two images crossed", start: WITH_A, shots: [shot(OF_A)],
    act: async (tick) => { page.restore(); await tick(); page.choose(picture("B")); page.choose(picture("C")); },
    want: { image: "C", made_from: undefined, width: 512, height: 768 } },
  { name: "an image the server lost", start: { ...WITH_A, image: "X" }, act: () => {}, want: { sent: false }, says: CHOOSE },
  { name: "an image chosen while the start looks for one the server lost", start: { ...WITH_A, image: "X" }, check: true,
    act: () => page.choose(picture("B")), want: { image: "B" } },
  { name: "an image chosen and loaded before the start's answer", start: { ...WITH_A, image: "X" }, check: true,
    act: async () => {
      page.choose(picture("B")); await settle();
      const upload = pending.find((q) => q.kind === "image");
      pending.splice(pending.indexOf(upload), 1); upload.release(); await settle();
    }, want: { image: "B" } },
  { name: "the image the server lost chosen again before the start's answer", start: { ...WITH_A, image: "X" }, check: true,
    act: async () => {
      page.choose(picture("X")); await settle();
      const upload = pending.find((q) => q.kind === "image");
      pending.splice(pending.indexOf(upload), 1); upload.release(); await settle();
    }, want: { image: "X" } },
  // The tabs: each change is a new revision, with the size of the tab opened.
  { name: "the image tab, with no image", start: CUSTOM, act: () => page.tab("image"), want: { sent: false }, says: CHOOSE },
  { name: "the image tab, with no image, and back", start: CUSTOM, act: () => { page.tab("image"); page.tab("text"); },
    want: { image: undefined, strength: undefined, width: 1024 } },
  { name: "the image tab, its image kept", start: IN_TEXT, act: () => page.tab("image"),
    want: { image: "A", strength: 0.5, width: 1024, height: 1024 } },
  { name: "the text tab", start: WITH_A, act: () => page.tab("text"), want: { image: undefined, strength: undefined, width: 1024 } },
  { name: "the tabs by an arrow key", start: IN_TEXT, act: () => page.arrow("ArrowRight"), want: { image: "A", width: 1024 } },
  { name: "the tabs by the other arrow key", start: WITH_A, act: () => page.arrow("ArrowLeft"), want: { image: undefined } },
  { name: "a tab changed while a plan is on its way", start: WITH_A,
    act: async () => { page.type("a grey wolf at dusk"); await settle(); page.tab("text"); },
    want: { image: undefined, prompt: "a grey wolf at dusk" } },
  { name: "a tab changed twice while a plan is on its way", start: WITH_A,
    act: async () => { page.type("a grey wolf at dusk"); await settle(); page.tab("text"); await settle(); page.tab("image"); },
    want: { image: "A", prompt: "a grey wolf at dusk" } },
  { name: "a size in each tab", start: WITH_A,
    act: () => { page.size(768); page.tab("text"); page.fill("width", "512"); page.leave("width"); page.tab("image"); },
    want: { image: "A", width: 768, height: 768 } },
  { name: "a size in each tab, its field not left", start: IN_TEXT,
    act: () => { page.fill("width", "512"); page.tab("image"); page.size(768); page.tab("text"); },
    want: { image: undefined, width: 512, height: 1024 } },
  { name: "a width not valid, the image tab and back", start: IN_TEXT,
    act: () => { page.fill("width", "513"); page.leave("width"); page.tab("image"); page.tab("text"); }, want: { sent: false } },
  { name: "a width not valid in the text tab", start: IN_TEXT, act: () => { page.fill("width", "513"); page.tab("image"); },
    want: { image: "A", width: 1024, height: 1024 } },
  { name: "a width not valid when the image tab is first opened", start: CUSTOM,
    act: () => { page.fill("width", "513"); page.tab("image"); page.choose(picture("B")); }, want: { image: "B", width: 512, height: 768 } },
  { name: "the text tab while an image loads", start: WITH_A, act: () => { page.choose(picture("B")); page.tab("text"); },
    want: { image: undefined, strength: undefined, made_from: undefined, width: 1024, height: 1024 } },
  { name: "the text tab while an image loads, and back", start: WITH_A,
    act: () => { page.choose(picture("B")); page.tab("text"); page.tab("image"); }, want: { image: "B", width: 512, height: 768 } },
  { name: "the text tab while an image loads, and back after", start: WITH_A,
    act: async (tick) => { page.choose(picture("B")); page.tab("text"); await tick(); page.tab("image"); },
    want: { image: "B", width: 512, height: 768 } },
  { name: "the text tab while an image fails to load, and back after", start: WITH_A, fail: ["B"],
    act: async (tick) => { page.choose(picture("B")); page.tab("text"); await tick(); page.tab("image"); },
    want: { sent: false }, says: CHOOSE },
  { name: "a width typed while it loads, then the text tab and back after", start: WITH_A,
    act: async (tick) => { page.choose(picture("B")); page.fill("width", "768"); page.tab("text"); await tick(); page.tab("image"); },
    want: { image: "B", width: 768, height: 1024 } },
  { name: "an image dropped in the text tab", start: IN_TEXT, act: () => page.choose(picture("B"), "drop"),
    want: { image: "B", width: 512, height: 768 } },
  { name: "an image pasted in the text tab, and back", start: IN_TEXT,
    act: () => { page.choose(picture("B"), "paste"); page.tab("text"); }, want: { image: undefined, width: 768, height: 1024 } },
  { name: "an image dropped in the text tab while another loads", start: IN_TEXT,
    act: () => { page.choose(picture("B"), "drop"); page.tab("text"); page.choose(picture("C", 256, 256), "drop"); },
    want: { image: "C", width: 256, height: 256 } },
  { name: "a result as the input, from the text tab", start: IN_TEXT, shots: [shot(LIGHTHOUSE)], act: () => page.startFrom(),
    want: { image: "zic-1.png", width: 1024, height: 1024 } },
  { name: "a text result's settings, and the image tab after", start: WITH_A, shots: [shot(LIGHTHOUSE)],
    act: () => { page.restore(); page.tab("image"); }, want: { image: "A", prompt: LIGHTHOUSE.prompt, width: 1024, height: 1024 } },
  { name: "the settings of a result from an image, from the text tab", start: IN_TEXT, shots: [shot(OF_A)], act: () => page.restore(),
    want: { image: "A", made_from: FROM_A, width: 640, height: 512, strength: 0.25 } },
  { name: "then the text tab while its image loads, and back", start: { ...IN_TEXT, image: "B" }, shots: [shot(OF_A)],
    act: () => { page.restore(); page.choose(picture("A")); page.tab("text"); page.tab("image"); },
    want: { image: "A", made_from: FROM_A, width: 640, height: 512 } },
];

async function imageCase(row, timing) {
  newPage();
  historyItems = row.shots || [];
  storage.set("zic.settings", JSON.stringify(row.start));
  serverInfo = info(); defaults = serverInfo.defaults; planFor = fitting; MINIMUM = { vram: 2.03, ram: 3.2 };
  lostImages.add("X");
  held.check = Boolean(row.check);
  run(source);
  await settle();
  tabOpen = row.start.task || (row.start.image ? "image" : "text");
  held.plan = held.image = true; deaf = timing === "deaf";
  const steps = [];
  const attempt = (label) => { steps.push(page.snapshot(label)); page.tryGenerate(); };
  const tick = async () => {
    await settle();
    for (let round = 0; round < 20 && pending.length; round++) {
      const q = timing === "crossed" ? pending.pop() : pending.shift();
      const fails = q.kind === "image" && (row.fail || []).includes(q.body.answer && q.body.answer.image);
      if (fails) typed.image = undefined;  // the image before does not come back
      q.release(fails ? "cannot read the input image" : undefined);
      await settle(); attempt(`answer ${round + 1}`);
    }
  };
  const acting = row.act(tick); attempt("input"); await acting;
  await settle(); attempt("asked");
  const loading = page.estimate;
  // "cut": the page loaded again with every answer still on its way: an upload is lost.
  const cut = timing === "cut" && pending.some((q) => q.kind === "image" && !q.signal.aborted);
  if (timing === "cut") await reopen();
  else await tick();
  const said = elements.get("toast").textContent;
  if (timing === "reloaded") await reopen();
  const before = posts.length;
  page.click(); page.ctrlEnter();
  const button = page.estimateButton;
  return { row: row.name, timing, cut: cut && tabOpen === "image", steps, loading, uploads, sent: posts.slice(before), during: posts.slice(0, before),
           button: button && button.textContent, estimate: page.estimate, toast: said };
}

// One input, its answers held. "late": released oldest first. "crossed": the prompt typed
// again at once, the first input's plan answered within the pause before the new one is
// asked (an answer for older inputs: it may not move anything), then the rest released
// newest first. "reloaded": as late, then the page loads again (its events back after a loss)
// with more memory free (MORE_FREE): what the user chose stays, a preset clicked reads the
// free memory again. At every step both ways of generating are tried; every request sent is
// checked against the plan on screen (`wrong`); once every answer has come, both are tried
// again and must send `want`.
async function inputCase(row, timing) {
  await load(row.start, undefined, row.shots);
  if (row.before) { row.before(); await settle(); }
  held.plan = true; held.defaults = true;
  const steps = [];
  const attempt = (label) => { steps.push(page.snapshot(label)); page.tryGenerate(); };
  row.act(); attempt("input");
  await settle(); attempt("asked");
  if (timing === "crossed") {
    const shown = page.budget;
    page.type(`${run("settings.prompt")}, again`); attempt("typed");
    for (const p of pending.filter((q) => q.kind === "plan")) { pending.splice(pending.indexOf(p), 1); p.release(); }
    await sleep(5);
    const after = page.snapshot("older answer");
    steps.push(after); page.tryGenerate();
    if (after.vram !== shown.vram || after.ram !== shown.ram) steps.push({ label: "moved by an older answer", wrong: true });
    await settle(); attempt("typed asked");
  }
  // Each answer is followed by the debounce and more: a plan it leads to is asked by then.
  for (let round = 0; round < 20 && pending.length; round++) {
    (timing === "crossed" ? pending.pop() : pending.shift()).release();
    await settle(); attempt(`answer ${round + 1}`);
  }
  if (timing === "reloaded") {
    serverInfo = info({ defaults: MORE_FREE }); defaults = MORE_FREE;
    const before = reloaded;
    events.onerror(); events.onopen();
    if (reloaded === before) steps.push({ label: "not loaded again", wrong: true });
    await reopen(); event(IDLE); await settle(); attempt("loaded again");
  }
  const before = posts.length;
  page.click(); page.ctrlEnter();
  return { row: row.name, timing, steps, sent: posts.slice(before), during: posts.slice(0, before),
           budget: page.budget, prompt: run("settings.prompt") };
}

// External review 7, P1: what the user typed is never drawn over, and Generate sends the
// fields as they are, or nothing when one is not valid. Each edit (EDITS) is followed by
// something that draws the page again (REDRAWS), its answers held or not, before Generate is
// pressed; then both ways are tried at every step, the one each case names first.
const EDITS = [
  { name: "the prompt", edit: () => page.type("a grey wolf at dusk"), want: { every: { prompt: "a grey wolf at dusk" } } },
  { name: "a seed", edit: () => page.fill("seed", "7"), want: { every: { seed: "7" } } },
  { name: "the largest seed", edit: () => page.fill("seed", "9223372036854775807"), want: { every: { seed: "9223372036854775807" } } },
  { name: "a seed, its field left", edit: () => { page.fill("seed", "7"); page.leave("seed"); }, want: { every: { seed: "7" } } },
  { name: "a width", edit: () => page.fill("width", "768"), want: { every: { width: 768, height: 1024 } } },
  { name: "a height", edit: () => page.fill("height", "640"), want: { every: { width: 1024, height: 640 } } },
  { name: "a width, a height and a seed", edit: () => { page.fill("width", "512"); page.fill("height", "768"); page.fill("seed", "123"); },
    want: { every: { width: 512, height: 768, seed: "123" } } },
  { name: "the VRAM slider", edit: () => page.slide("vram", "4.2"), want: { every: { vram_gib: 4.2, ram_gib: 4 } } },
  { name: "the RAM slider", edit: () => page.slide("ram", "6.5"), want: { every: { vram_gib: 3, ram_gib: 6.5 } } },
  { name: "the mode", edit: () => page.mode("performance"), want: { every: { mode: "performance" } } },
  { name: "the new-seed box", edit: () => page.check(true), newSeed: true },
  { name: "the new-seed box, then a seed", edit: () => { page.check(true); page.fill("seed", "7"); }, newSeed: true,
    want: { first: { seed: "7" } } },
  { name: "a seed past 2^63 - 1", edit: () => page.fill("seed", "9223372036854775808"), invalid: "seed" },
  { name: "a seed with a letter", edit: () => page.fill("seed", "7a"), invalid: "seed" },
  { name: "a seed past 2^63 - 1, its field left", edit: () => { page.fill("seed", "9223372036854775808"); page.leave("seed"); }, invalid: "seed" },
  { name: "a width off the grid of 16", edit: () => page.fill("width", "770"), invalid: "width" },
  { name: "a height emptied, its field left", edit: () => { page.fill("height", ""); page.leave("height"); }, invalid: "height" },
  { name: "a width and a seed not valid", edit: () => { page.fill("width", "768"); page.fill("seed", "-1"); }, invalid: "seed" },
];
const REDRAWS = [
  // The reviewer's case: the prompt edited, its plan on the way, then the field typed; the
  // plan's answer draws the page again.
  { name: "a plan's answer", before: () => page.type("a red fox at dawn"), redraw: async () => {} },
  { name: "a Models poll", redraw: async () => { await run("pollModels()"); } },
  { name: "an image done", redraw: async () => { event({ ...IDLE, recent: [{ id: 1, status: "done", result: { file: "zic-1.png" } }] }); } },
];

async function typedCase(edit, redraw, timing, first) {
  await load(CUSTOM, { models: false }, [shot(FOX)]);
  modelsState = JSON.parse(JSON.stringify(MODELS_IDLE));
  await run("pollModels()");  // the panel closed: polled every 5 s, drawn each time
  event(IDLE);
  if (timing === "held") { held.plan = true; held.defaults = true; }
  if (redraw.before) redraw.before();
  edit.edit();
  // The page drawn again, the field not left and Generate not pressed yet; then every answer
  // in, each drawing it again.
  await redraw.redraw();
  await settle();
  for (const q of pending.splice(0)) q.release();
  await settle();
  const overwritten = Object.entries(texts).filter(([id, text]) => elements.get(id).value !== text).map(([id]) => id);
  if (typed.prompt !== undefined && elements.get("prompt").value !== typed.prompt) overwritten.push("prompt");
  for (const id of ["vram", "ram"])
    if (typed[`${id}_gib`] !== undefined && +elements.get(id).value !== typed[`${id}_gib`]) overwritten.push(id);
  if (edit.newSeed && elements.get("newSeed").checked !== true) overwritten.push("newSeed");
  // Generate pressed both ways at every step, the one the case names first; the answers its
  // new inputs ask for held or not, released one at a time.
  const tryBoth = () => {
    if (first === "keys") { page.ctrlEnter(); page.click(); } else { page.click(); page.ctrlEnter(); }
  };
  for (let round = 0; round < 20; round++) {
    tryBoth();
    await settle();
    if (!pending.length) break;
    pending.shift().release();
  }
  await settle();
  const before = posts.length;
  page.click(); page.ctrlEnter();
  run("clearTimeout(modelsTimer)");
  return { edit: edit.name, redraw: redraw.name, timing, first, invalid: edit.invalid || null, newSeed: Boolean(edit.newSeed),
           posts, sent: posts.slice(before), overwritten, texts, toast: elements.get("toast").textContent, typed,
           marked: edit.invalid ? elements.get(edit.invalid).classList.contains("invalid") : null };
}

const scenarios = {
  async typed() {
    const cases = [];
    let n = 0;
    for (const edit of EDITS) for (const redraw of REDRAWS) for (const timing of ["held", "at once"])
      cases.push(await typedCase(edit, redraw, timing, n++ % 2 ? "keys" : "button"));
    return { cases, edits: Object.fromEntries(EDITS.map((e) => [e.name, e.want || {}])) };
  },
  // External review 7, P2-11: Generate waits for what can change the request or its admission
  // (the plans of these inputs, a preset's free memory), not for the comparison with Fastest,
  // which only offers a shortcut. The comparison is held throughout.
  async comparison() {
    await load({ ...SAVED, preset: "balanced" });  // 4 / 6 GiB: Fastest's 5.5 / 7.5 is compared
    held.plan = true; held.defaults = true; held.compare = true;
    page.type("a grey wolf at dusk");
    for (let round = 0; round < 20; round++) {
      await settle();
      const own = pending.find((q) => q.kind !== "compare");
      if (!own) break;
      pending.splice(pending.indexOf(own), 1); own.release();
    }
    await settle();
    const comparisons = pending.filter((q) => q.kind === "compare").length;
    let before = posts.length;
    page.click(); page.ctrlEnter();
    const sent = posts.slice(before);
    for (const q of pending.splice(0)) q.release();
    await settle();
    before = posts.length;
    page.click(); page.ctrlEnter();
    return { comparisons, sent, after: posts.slice(before), budget: page.budget };
  },
  // The page loaded again (the events back after a loss, or the engine started) with the prompt
  // typed and fields typed and not left (MIXES: valid, not valid, in either order), maybe loaded
  // twice, and another tab's settings saved before it, or saved as that tab loads again on the
  // same event, after this tab's own save and before its new page reads them (the fresh review
  // of round 2): it comes back with what this tab had typed and chose,
  // a field not valid as typed and marked; Generate sends nothing until it is put right, then
  // every field as typed.
  async reload() {
    const MIXES = [
      { name: "valid", fill: [["width", "768"], ["seed", "7"]] },
      { name: "a width not valid, then a seed", fill: [["width", "770"], ["seed", "7"]], fix: [["width", "512"]] },
      { name: "a width, then a seed not valid", fill: [["width", "768"], ["seed", "7x"]], fix: [["seed", "11"]] },
      { name: "a height between two not valid", fill: [["width", "100"], ["height", "640"], ["seed", "-1"]],
        fix: [["width", "512"], ["seed", "11"]] },
      { name: "a width not valid, then a seed, loaded twice", fill: [["width", "770"], ["seed", "7"]], fix: [["width", "512"]], twice: true },
      // Typed while the reload is on its way: the old page still takes input until it is left.
      { name: "typed while the page loads again", fill: [["seed", "7"]],
        during: [["prompt", "a grey wolf at dusk, later"], ["width", "770"]], fix: [["width", "512"]] },
    ];
    const cases = [];
    const OTHER = { ...SAVED, prompt: "another tab's prompt", width: 512, seed: "99", preset: "fastest", vram: 5.5, ram: 7.5 };
    for (const mix of MIXES) for (const trigger of ["the events back", "the engine started", "F5", "discarded"])
    for (const other of ["none", "saved before", "saved between"]) {
      await load(CUSTOM);
      event(IDLE);
      await settle();
      page.type("a grey wolf at dusk");
      for (const [id, text] of mix.fill) page.fill(id, text);
      if (other === "saved before") storage.set("zic.settings", JSON.stringify(OTHER));
      let loads = 0;  // reopen() makes a new page: its count starts again
      for (let time = 0; time < (mix.twice ? 2 : 1); time++) {
        const before = reloaded;
        if (trigger === "the events back") { events.onerror(); events.onopen(); }
        else if (trigger === "the engine started") { event({ ...IDLE, engine: false }); event(IDLE); }
        loads += reloaded - before;
        for (const [id, text] of mix.during || []) if (id === "prompt") page.type(text); else page.fill(id, text);
        // Between this page left (its settings saved) and the new page reading them.
        await reopen(other === "saved between" ? () => storage.set("zic.settings", JSON.stringify(OTHER)) : null,
                     trigger === "discarded");
        event(IDLE); await settle();
      }
      const fields = ["prompt", "width", "height", "seed"];
      const shown = Object.fromEntries(fields.map((id) => [id, elements.get(id).value]));
      const marked = fields.filter((id) => elements.get(id).attributes["aria-invalid"] === "true");
      const advancedOpen = !elements.get("advanced").hidden;
      let start = posts.length;
      page.click(); page.ctrlEnter();
      const blocked = posts.slice(start);
      // Put right and left: a new width is a new input, planned before Generate sends it.
      for (const [id, text] of mix.fix || []) { page.fill(id, text); page.leave(id); }
      await settle();
      start = posts.length;
      page.click(); page.ctrlEnter();
      cases.push({ mix: mix.name, trigger, other, loads, shown, marked, advancedOpen, blocked,
                   typed: { ...texts }, budget: page.budget, sent: posts.slice(start) });
    }
    return { cases, mixes: Object.fromEntries(MIXES.map((m) => [m.name, m])) };
  },
  // Answers that fail. A preset's read fails: the budget on screen stays, as Custom. A request
  // refused with the new-seed box on: the seed sent comes back to the field.
  async failures() {
    const seen = {};
    await load(CUSTOM);  // 3 / 4 GiB: Custom
    held.defaults = true;
    page.preset("fastest"); page.preset("fastest");
    await settle();
    pending.shift().release(); await settle();  // the first read: no longer the last, dropped
    pending.shift().release("no answer"); await settle();  // the last read fails
    let start = posts.length; page.click(); page.ctrlEnter();
    seen.crossed = { budget: page.budget, sent: posts.slice(start) };
    await load({ ...SAVED, preset: "balanced" });  // 4 / 6 GiB: Balanced's
    held.defaults = true;
    page.preset("fastest"); await settle();
    pending.shift().release("no answer"); await settle();
    start = posts.length; page.click(); page.ctrlEnter();
    seen.balanced = { budget: page.budget, sent: posts.slice(start) };
    // Custom on Fastest's very budget, Balanced chosen, its read failed: the budget stays, as
    // Custom; loaded again with more memory free, it is not raised to Fastest's.
    await load({ ...SAVED, preset: "custom", vram: 5.5, ram: 7.5 });
    held.defaults = true;
    page.preset("balanced"); await settle();
    pending.shift().release("no answer"); await settle();
    serverInfo = info({ defaults: MORE_FREE }); defaults = MORE_FREE;
    events.onerror(); events.onopen(); await reopen(); event(IDLE); await settle();
    start = posts.length; page.click(); page.ctrlEnter();
    seen.reloaded = { budget: page.budget, sent: posts.slice(start) };
    // The browser refuses every write to its storage (full): an input still plans again. A long
    // prompt that 2.5 GiB of VRAM cannot take is refused by its plan, and nothing is sent; the
    // page still loads again when its events come back.
    await load({ ...CUSTOM, vram: 2.5 });
    event(IDLE); await settle();
    refuseWrites = true;
    // Each action on its own: one that throws does not hide what the next one sends.
    let thrown = null;
    const act = (fn) => { try { fn(); } catch (error) { thrown ??= error.message; } };
    act(() => page.type(LONG_PROMPT)); await settle();
    start = posts.length;
    act(() => page.click()); act(() => page.ctrlEnter()); await settle();
    const sent = posts.slice(start);
    const before = reloaded;
    act(() => { events.onerror(); events.onopen(); });
    refuseWrites = false;
    seen.full = { sent, thrown, estimate: page.estimate, loadsAgain: reloaded - before };
    await load(CUSTOM);
    page.check(true); page.fill("seed", "7");
    refuse = "the queue is full";
    page.ctrlEnter(); await settle();
    seen.refused = { seed: elements.get("seed").value, toast: elements.get("toast").textContent, posts: posts.length };
    refuse = null;
    page.ctrlEnter(); await settle();
    seen.refused.then = posts.map((p) => ({ seed: p.seed, wrong: p.wrong }));
    return seen;
  },
  // Saved settings that are damaged or edited by hand: the page starts, a budget saved stays
  // Custom, none gives the default preset.
  async stored() {
    const seen = {};
    for (const [name, text] of [["a number", "5"], ["not JSON", "{\"preset\":"], ["a list", "[1, 2]"],
                                ["an unknown preset", JSON.stringify({ ...SAVED, preset: "least", vram: 3, ram: 4 })],
                                ["an unknown preset without a budget", JSON.stringify({ ...SAVED, preset: "least" })]]) {
      newPage();
      storage.set("zic.settings", text);
      serverInfo = info(); defaults = serverInfo.defaults; planFor = fitting; MINIMUM = { vram: 2.03, ram: 3.2 };
      try { run(source); await settle(); event(IDLE); await settle(); seen[name] = { budget: page.budget, posts: 0 }; }
      catch (error) { seen[name] = { threw: error.message }; continue; }
      const start = posts.length; page.click(); page.ctrlEnter();
      seen[name].posts = posts.slice(start).filter((p) => !p.wrong.length).length;
    }
    return seen;
  },
  // Before /api/info has answered, a budget slider or a preset: disabled (the budget is not
  // set, the sliders have no ends), so start() replaces nothing the user chose. Each slider and
  // each preset, tried while /api/info is held, on a fresh page and on one with a budget saved;
  // then the sliders and presets take input, and a slider moved is sent as it is.
  async early() {
    const cases = [];
    for (const saved of ["none", "custom"]) for (const action of ["nothing", "vram", "ram", "fastest", "balanced", "lightest", "custom"]) {
      newPage();
      if (saved === "custom") storage.set("zic.settings", JSON.stringify(CUSTOM));
      serverInfo = info(); defaults = { ...LAPTOP, ram_gib: 10.5 }; planFor = fitting; MINIMUM = { vram: 2.03, ram: 3.2 };
      held.info = true;
      run(source);
      await sleep(5);
      const disabled = [elements.get("vram"), elements.get("ram"), ...elements.get("presets").children].every((c) => c.disabled);
      if (action === "vram") page.slide("vram", 3.2);
      else if (action === "ram") page.slide("ram", 4);
      else if (action !== "nothing") page.preset(action);
      await settle();
      const readsBefore = reads;
      for (const q of pending.splice(0)) q.release();
      await settle();
      event(IDLE); await settle();
      page.type("a grey wolf at dusk"); await settle();
      const enabled = [elements.get("vram"), elements.get("ram"), ...elements.get("presets").children].every((c) => !c.disabled);
      const budget = page.budget;
      let start = posts.length;
      page.click(); page.ctrlEnter();
      const sent = posts.slice(start);
      // Started: a slider moved now is the budget sent.
      page.slide("ram", 4); await settle();
      start = posts.length;
      page.click(); page.ctrlEnter();
      cases.push({ saved, action, disabled, enabled, readsBefore, budget, sent, after: posts.slice(start) });
    }
    return { cases };
  },
  // An answer that saves (a preset's read, Lightest's plan, a slider's plan) arriving while the
  // tab is hidden, after the fields were kept and before the browser discards it: this tab's
  // copy still has the texts not valid, so the page loaded again shows them marked, and nothing
  // is sent until they are put right.
  async background() {
    const cases = [];
    const ACTIONS = { fastest: ["defaults", () => page.preset("fastest")], balanced: ["defaults", () => page.preset("balanced")],
                      lightest: ["plan", () => page.preset("lightest")] };
    const FILLS = { "width not valid": [["width", "770"]], "seed not valid": [["seed", "7x"]],
                    "width not valid, height valid": [["width", "770"], ["height", "640"]] };
    for (const [action, [kind, act]] of Object.entries(ACTIONS)) for (const [fill, texts_] of Object.entries(FILLS)) {
      await load(CUSTOM);
      event(IDLE); await settle();
      held[kind] = true;
      act();
      for (const [id, text] of texts_) page.fill(id, text);
      await settle();
      const answers = pending.length;
      // Hidden (the fields kept), then the answer, then discarded and loaded again.
      await reopen(async () => { for (const q of pending.splice(0)) q.release(); await settle(); }, true);
      event(IDLE); await settle();
      const fields = ["width", "height", "seed"];
      const shown = Object.fromEntries(fields.map((id) => [id, elements.get(id).value]));
      const marked = fields.filter((id) => elements.get(id).attributes["aria-invalid"] === "true");
      let start = posts.length;
      page.click(); page.ctrlEnter();
      cases.push({ action, fill, answers, shown, marked, typed: { ...texts }, sent: posts.slice(start) });
    }
    return { cases };
  },
  // Every input × both timings: what each saw (tests/test_ui_page.py checks them).
  async inputs() {
    const cases = [];
    for (const row of INPUT_ROWS) for (const timing of ["late", "crossed", "reloaded"]) cases.push(await inputCase(row, timing));
    return { cases, wants: Object.fromEntries(INPUT_ROWS.map((r) => [r.name, r.want])), more: MORE_FREE };
  },
  // Every row of IMAGE_ROWS, its answers oldest first, newest first, or an upload's answer
  // coming although it was given up; or the page loaded again after them, or before them all.
  async images() {
    const cases = [];
    for (const row of IMAGE_ROWS) for (const timing of ["late", "crossed", "deaf", "reloaded", "cut"]) cases.push(await imageCase(row, timing));
    // A plan that fails for another reason offers nothing about the image.
    await load(WITH_A, undefined, [shot(OF_A)]);
    held.plan = true;
    page.restore(); await settle();
    pending.shift().release("no answer"); await settle();
    const other = { estimate: page.estimate, button: Boolean(page.estimateButton) };
    return { cases, other, wants: Object.fromEntries(IMAGE_ROWS.map((r) => [r.name, { ...r.want, none: Object.keys(r.want).filter((k) => r.want[k] === undefined) }])),
             buttons: Object.fromEntries(IMAGE_ROWS.map((r) => [r.name, r.button || null])),
             says: Object.fromEntries(IMAGE_ROWS.map((r) => [r.name, r.says || ""])) };
  },
  // The tabs themselves: what each shows, the text tab while an image loads for the other, the
  // page loaded again with an image on its way, and the settings of the page before the tabs.
  async tabs() {
    const shown = () => ({ tabs: elements.get("tabs").children.map((b) => [b.textContent, b.getAttribute("aria-selected"), b.tabIndex]),
                           input: !elements.get("inputPart").hidden, drop: !elements.get("pickImage").hidden,
                           preview: !elements.get("inputImage").hidden, estimate: page.estimate, disabled: page.generateDisabled });
    const seen = {};
    await load({ ...CUSTOM, task: "text" });
    seen.text = shown();
    const planned = requests.length;
    page.tab("image"); await settle();
    seen.empty = { ...shown(), plans: requests.length - planned };
    page.choose(picture("A")); await settle();
    seen.image = shown();
    // B on its way, the text tab planned: Generate is free, and B's answer asks for no plan.
    held.image = true;
    page.choose(picture("B")); await settle();
    const waiting = page.generateDisabled;
    page.tab("text"); await settle();
    const before = requests.length, free = !page.generateDisabled;
    page.tryGenerate();
    const during = posts.length;
    pending.splice(0).forEach((q) => q.release()); await settle();
    page.tryGenerate();
    seen.pending = { waiting, free, during, after: posts.length, plans: requests.length - before, wrong: posts.flatMap((p) => p.wrong),
                     image: run("settings.image"), sizes: run("JSON.stringify(settings.sizes)"), width: run("settings.width") };
    // A plan of the image tab still on its way (the check of a result's source may be slow): the
    // text tab, with its own plan, does not wait for it.
    page.tab("image"); await settle();
    held.plan = true;
    page.type("a grey wolf at dusk"); await settle();
    page.tab("text"); await settle();
    pending.pop().release(); await settle();
    seen.plan = { free: !page.generateDisabled, estimate: page.estimate.slice(0, 14) };
    held.plan = false; page.tab("image"); await settle();
    // The page loaded again while C is on its way: the tab open comes back, without an image.
    held.image = true;
    page.choose(picture("C")); await settle();
    await reopen();
    const count = posts.length;
    page.tryGenerate();
    seen.reloaded = { ...shown(), sent: posts.slice(count).map((p) => [p.image, p.width, p.height, p.wrong.length]) };
    // The storage full when an image is chosen: the one before does not come back from it.
    await load(WITH_A);
    page.fill("seed", "8"); page.leave("seed"); await settle();
    refuseWrites = "new";
    page.choose(picture("B")); await settle();
    await reopen();
    refuseWrites = false;
    seen.full = run("settings.image");
    seen.saved = {};
    for (const [name, saved] of Object.entries({ "an image, no tab": WITH_A, "no image, no tab": CUSTOM, "a tab unknown": { ...CUSTOM, task: "inpaint" },
                                                 "sizes damaged": { ...WITH_A, task: "text", sizes: { image: "big" } } })) {
      await load(saved);
      seen.saved[name] = [run("settings.task"), elements.get("inputPart").hidden, page.generateDisabled];
    }
    return seen;
  },
  // A task of Models over, or the engine refreshed: planned again; an unchanged poll is not.
  async models() {
    await load(CUSTOM);
    run("renderModels = () => {}");  // the panel itself is not drawn here
    modelsState = { current: { id: 3, kind: "install" }, queue: [], packs: {}, profile: true, compile: { state: "missing" },
                    engine: { ready: true, building: false, error: null, modes: { performance: false } } };
    const plans = () => requests.length;
    const counts = [];
    for (const change of [() => {}, () => {}, () => { modelsState.current = null; }, () => {},
                          () => { modelsState.engine.modes.performance = true; }, () => { modelsState.compile.state = "compiled"; }]) {
      change();
      await run("pollModels()");
      await settle();
      counts.push(plans());
    }
    return { counts };
  },
  // The events lost, then back: the page loads again (the server may have restarted).
  async restart() {
    await load(CUSTOM);
    events.onopen();
    const first = reloaded;
    events.onerror(); events.onopen();
    return { before: first, after: reloaded };
  },
  // The Models panel's line on the compiled blocks: the server's reason when out of date.
  async compile() {
    await load(CUSTOM);
    const note = (k) => run(`compileNote(${JSON.stringify(k)})`);
    return { cleared: note({ state: "stale", reason: "the inductor's cache was cleared since the compile" }),
             unchecked: note({ state: "stale", reason: "the compile's check of every size did not finish" }),
             none: note({ state: "stale" }), missing: note({ state: "missing", reason: "not compiled yet" }),
             compiled: note({ state: "compiled", seconds: 61 }) };
  },
  // The VRAM refusal's fix: a ceiling (what is free) rounded down, a minimum rounded up.
  async fix() {
    await load({ ...SAVED, preset: "custom", vram: 5.5, ram: 8 });
    run("minimum = { vram: 2.03, ram: 3.2 }");
    const fix = (need, vram) => run(`fixFor({ needs: { vram_GiB: ${need} } }, { vram: ${vram}, ram: 8 })`);
    return { ceiling: fix(4.03, 5.5), exact_ceiling: fix(4.1, 5.5), minimum: fix(4.03, 3.0), below_least: fix(1.95, 5.5),
             above_slider: fix(6.3, 5.5) };
  },
  // Setup mode: the totals are placeholders (6 / 16 GiB). A budget saved by 0.1.0 (10 / 24,
  // no preset) is neither lowered to them nor saved.
  async setup() {
    newPage();
    const old = JSON.stringify({ ...SAVED, vram: 10, ram: 24 });
    storage.set("zic.settings", old);
    serverInfo = info({ setup: true, device: null, machine: null,
                        defaults: { vram_gib: 5.5, ram_gib: 8.0, device_total_gib: 6.0, ram_total_gib: 16.0, ram_available_gib: 8.0 } });
    defaults = serverInfo.defaults;
    planFor = (body) => ({ ok: false, reason: "the models are not installed yet, or this computer is not measured",
                           needs: { models: body.mode }, minimum: {} });
    run(source);
    await settle();
    return { stored: page.stored(), unchanged: page.stored() === old, budget: page.budget };
  },
  // The same saved budget once the engine runs, on a computer with 12 / 32 GiB: kept and saved.
  async measured() {
    await load({ ...SAVED, vram: 10, ram: 24 },
               { defaults: { vram_gib: 11, ram_gib: 20, device_total_gib: 12.0, ram_total_gib: 32.0, ram_available_gib: 20 } });
    return { stored: JSON.parse(page.stored()), budget: page.budget };
  },
};

scenarios[scenarioName]().then((result) => {
  // Exit once the pipe has taken it all: process.exit() cuts a large write to a pipe short.
  process.stdout.write(JSON.stringify(result), () => process.exit(0));
}, (error) => { console.error(error && error.stack || error); process.exit(2); });
