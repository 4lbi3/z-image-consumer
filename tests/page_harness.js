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
  append(...nodes) { this.children.push(...nodes.map((n) => typeof n === "string" ? n : n)); }
  replaceChildren(...nodes) { this._text = ""; this.children = []; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  querySelector(selector) {
    const name = selector.replace(/^\./, "");
    return this.children.find((c) => typeof c !== "string" && c.classList.contains(name)) || null;
  }
  addEventListener(type, fn) { (this.listeners ||= {})[type] = fn; }
  focus() {} select() {} scrollIntoView() {}
}

const elements = new Map();
// The page's elements with an id, hidden as the markup has them; the buttons of the presets
// and of the modes, with their data attributes.
for (const m of markup.matchAll(/<(\w+)\b([^>]*)\bid="([\w-]+)"([^>]*)>/g)) {
  const node = new Element(m[1]);
  node.hidden = /\shidden\b/.test(m[2] + m[4]);
  elements.set(m[3], node);
}
for (const [id, attr] of [["presets", "preset"], ["mode", "mode"]]) {
  const block = markup.slice(markup.indexOf(`id="${id}"`));
  const inner = block.slice(0, block.indexOf("</div>"));
  for (const m of inner.matchAll(new RegExp(`data-${attr}="(\\w+)"`, "g"))) {
    const b = new Element("button"); b.dataset[attr] = m[1]; elements.get(id).append(b);
  }
}
const documentListeners = {};
const document = {
  getElementById(id) { if (!elements.has(id)) throw new Error(`no element #${id}`); return elements.get(id); },
  createElement(tag) { return new Element(tag); },
  addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
};
const storage = new Map();
const localStorage = { getItem: (k) => storage.has(k) ? storage.get(k) : null, setItem: (k, v) => storage.set(k, String(v)) };

// ---- the fake server -------------------------------------------------------------------
const held = { plan: false, defaults: false };
const pending = [];  // [{path, body, answer}] held answers
const posts = [];  // the bodies of /api/generate
const requests = [];  // every /api/plan body
let serverInfo = null, defaults = null;
let planFor = () => { throw new Error("no plan answer"); };

function respond(data) { return { ok: true, statusText: "OK", json: async () => data }; }
function fetch(path, options = {}) {
  const body = options.body ? JSON.parse(options.body) : undefined;
  if (path === "/api/info") return Promise.resolve(respond(serverInfo));
  if (path === "/api/history") return Promise.resolve(respond([]));
  if (path === "/api/generate") { posts.push(body); return Promise.resolve(respond({ id: posts.length })); }
  if (path === "/api/plan" || path === "/api/defaults") {
    const kind = path === "/api/plan" ? "plan" : "defaults";
    if (kind === "plan") requests.push(body);
    const answer = () => respond(kind === "plan" ? planFor(body) : defaults);
    if (!held[kind]) return Promise.resolve(answer());
    return new Promise((resolve) => pending.push({ kind, body, release: () => resolve(answer()) }));
  }
  return Promise.reject(new Error(`unexpected ${path}`));
}
class EventSource { constructor() { this.onmessage = null; } }

const context = vm.createContext({
  document, localStorage, fetch, EventSource, console, performance,
  setTimeout, clearTimeout, setInterval, clearInterval,
  navigator: {}, location: { reload() {} },
});
const run = (code) => vm.runInContext(code, context);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const settle = () => sleep(250);  // the plan's debounce (120 ms) and the answers' microtasks

// ---- what the page shows, and what the user does -----------------------------------------
const page = {
  get generateDisabled() { return elements.get("generate").disabled; },
  get estimate() { return elements.get("estimate").textContent; },
  get budget() { return run("({ preset: settings.preset, vram: settings.vram, ram: settings.ram })"); },
  stored() { return storage.get("zic.settings") ?? null; },
  preset(name) { elements.get("presets").children.find((b) => b.dataset.preset === name).onclick(); },
  click() { elements.get("generate").onclick(); },
  ctrlEnter() { for (const fn of documentListeners.keydown || []) fn({ key: "Enter", ctrlKey: true, metaKey: false, preventDefault() {} }); },
  // Both ways of generating, now: what each sent is in `posts`.
  tryGenerate() { page.click(); page.ctrlEnter(); },
  async release(kind) {
    const now = pending.filter((p) => p.kind === kind);
    for (const p of now) { pending.splice(pending.indexOf(p), 1); p.release(); }
    await settle();
    return now.length;
  },
  snapshot(label) {
    return { label, disabled: page.generateDisabled, estimate: page.estimate, ...page.budget, posts: posts.length };
  },
};

// A plan that fits, with the least VRAM and RAM this size needs (Lightest rounds them up to
// the sliders' steps: 2.1 GiB of VRAM, then 3.5 GiB of RAM).
const MINIMUM = { vram: 2.03, ram: 3.2 };
function fitting(body) {
  return {
    ok: true, total: 30, range: [28, 32], exact: body.mode === "exact", bound: "compute", compile: 0,
    seconds: { load: 0, compile: 0, encode: 1, transformer_load: 2, denoise: 24, decode: 3, step: 3 },
    memory: { vram_peak_gib: Math.min(body.vram_gib, 3), ram_peak_gib: Math.min(body.ram_gib, 4), ram_cache_gib: 1, decode_host_gib: 0 },
    layout: { resident_blocks: 10, slots: 2, tokens: 4096, cached_dit_blocks: 4, cached_text_layers: 0 },
    profile: { dit: "bf16", text: "bf16", decode: "full", step_cache: [] },
    gives_up: [], minimum: MINIMUM,
  };
}
const LAPTOP = { vram_gib: 5.5, ram_gib: 7.5, device_total_gib: 6.0, ram_total_gib: 15.7, ram_available_gib: 8.5 };
const info = (over = {}) => ({ sizes: [{ label: "1024²", width: 1024, height: 1024 }], steps: 8, out: "outputs", models: false,
                                modes: {}, setup: false, device: "GPU", machine: "laptop", defaults: LAPTOP,
                                fp8_available: false, lossless_available: false, convrot_available: false, ...over });

async function load(settings, over) {
  if (settings) storage.set("zic.settings", JSON.stringify(settings));
  serverInfo = info(over); defaults = serverInfo.defaults; planFor = fitting;
  run(source);
  await settle();
}

const SAVED = { prompt: "a red fox in fresh snow", width: 1024, height: 1024, seed: "42", newSeed: false, mode: "exact" };

const scenarios = {
  // Lightest from a larger Custom budget, every plan answered late: Generate (the button and
  // Ctrl+Enter) sends nothing until Lightest has set both limits and the plan shown is theirs.
  async lightest() {
    await load({ ...SAVED, preset: "custom", vram: 5.5, ram: 14 });
    const steps = [page.snapshot("loaded")];
    held.plan = true;
    page.preset("lightest");
    steps.push(page.snapshot("clicked")); page.tryGenerate();
    await settle();
    steps.push(page.snapshot("asked")); page.tryGenerate();
    for (let round = 0; round < 8 && page.generateDisabled; round++) {
      if (!(await page.release("plan"))) break;
      steps.push(page.snapshot(`answer ${round + 1}`));
      if (page.generateDisabled) page.tryGenerate();
    }
    const before = posts.length;
    page.click();
    return { steps, early: posts.slice(0, before), sent: posts.slice(before), requests: requests.length };
  },
  // Fastest with /api/defaults and the plan answered late.
  async fastest() {
    await load({ ...SAVED, preset: "custom", vram: 3, ram: 4 });
    const steps = [page.snapshot("loaded")];
    held.plan = true; held.defaults = true;
    page.preset("fastest");
    steps.push(page.snapshot("clicked")); page.tryGenerate();
    await settle();
    await page.release("defaults");
    steps.push(page.snapshot("defaults")); page.tryGenerate();
    await page.release("plan");
    steps.push(page.snapshot("planned"));
    const before = posts.length;
    page.ctrlEnter();
    return { steps, early: posts.slice(0, before), sent: posts.slice(before) };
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
    storage.set("zic.settings", JSON.stringify({ ...SAVED, vram: 10, ram: 24 }));
    serverInfo = info({ defaults: { vram_gib: 11, ram_gib: 20, device_total_gib: 12.0, ram_total_gib: 32.0, ram_available_gib: 20 } });
    defaults = serverInfo.defaults; planFor = fitting;
    run(source);
    await settle();
    return { stored: JSON.parse(page.stored()), budget: page.budget };
  },
};

scenarios[scenarioName]().then((result) => {
  process.stdout.write(JSON.stringify(result));
  process.exit(0);
}, (error) => { console.error(error && error.stack || error); process.exit(2); });
