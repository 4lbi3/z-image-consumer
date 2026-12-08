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
  querySelector(selector) {
    const name = selector.replace(/^\./, "");
    return this.children.find((c) => typeof c !== "string" && c.classList.contains(name)) || null;
  }
  addEventListener(type, fn) { (this.listeners ||= {})[type] = fn; }
  focus() {} select() {} scrollIntoView() {}
}

// One page: its elements, storage, server and script, made again by load().
let elements, storage, documentListeners, context, events;
let held, pending, posts, requests, serverInfo, defaults, planFor, way, modelsState, reloaded;

function newPage() {
  elements = new Map();
  // The page's elements with an id, hidden as the markup has them; the buttons of the
  // presets and of the modes, with their data attributes.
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
  documentListeners = {};
  storage = new Map();
  held = { plan: false, defaults: false };
  pending = [];  // [{kind, body, release}] held answers, oldest first
  posts = [];  // the bodies of /api/generate, with how they were sent and what was wrong
  requests = [];  // every /api/plan body of the page's own plans
  way = null; modelsState = null; reloaded = 0;
  const document = {
    getElementById(id) { if (!elements.has(id)) throw new Error(`no element #${id}`); return elements.get(id); },
    createElement(tag) { return new Element(tag); },
    addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
  };
  const localStorage = { getItem: (k) => storage.has(k) ? storage.get(k) : null, setItem: (k, v) => storage.set(k, String(v)) };
  class EventSource { constructor() { this.onmessage = null; events = this; } }
  context = vm.createContext({
    document, localStorage, fetch, EventSource, console, performance,
    setTimeout, clearTimeout, setInterval, clearInterval,
    navigator: {}, location: { reload() { reloaded++; } },
  });
}

// ---- the fake server -------------------------------------------------------------------
const INPUTS = ["prompt", "width", "height", "mode", "vram_gib", "ram_gib"];

// What is wrong with sending `body` now: Generate's rule, checked from outside the page. The
// plan on screen must answer exactly these inputs, fit, and nothing may be on its way.
function wrong(body) {
  const shown = run("plan");
  const problems = [];
  if (pending.length) problems.push(`${pending.length} answer(s) still on their way`);
  const timer = run("planTimer");  // Node's own record of the timer: fired or cleared, it is destroyed
  if (timer && !timer._destroyed) problems.push("a plan still to be asked");
  if (!shown) problems.push("no plan");
  else {
    if (!shown.ok) problems.push("the plan refused it");
    for (const k of INPUTS) if (shown.asked[k] !== body[k]) problems.push(`${k}: sent ${body[k]}, planned ${shown.asked[k]}`);
  }
  // The seed is no input of the plan: it must be the one on screen.
  if (body.seed !== elements.get("seed").value) problems.push(`seed: sent ${body.seed}, shown ${elements.get("seed").value}`);
  return problems;
}

function respond(data) { return { ok: true, statusText: "OK", json: async () => data }; }
function fetch(path, options = {}) {
  const body = options.body ? JSON.parse(options.body) : undefined;
  if (path === "/api/info") return Promise.resolve(respond(serverInfo));
  if (path === "/api/history") return Promise.resolve(respond([]));
  if (path === "/api/models") return Promise.resolve(respond(JSON.parse(JSON.stringify(modelsState))));
  if (path === "/api/generate") { posts.push({ ...body, way, wrong: wrong(body) }); return Promise.resolve(respond({ id: posts.length })); }
  if (path === "/api/plan" || path === "/api/defaults") {
    const kind = path === "/api/plan" ? "plan" : "defaults";
    // The page's own plans ask with the budget on screen; the comparison with Fastest
    // (compareFastest) with another: answered at once, it is no plan of these inputs.
    const own = kind === "defaults" || run("[settings.vram, settings.ram]").join() === [body.vram_gib, body.ram_gib].join();
    if (kind === "plan" && own) requests.push(body);
    const free = { ...defaults };  // the free memory when it was asked
    const answer = () => respond(kind === "plan" ? { ...planFor(body), asked: body } : free);
    if (!held[kind] || !own) return Promise.resolve(answer());
    return new Promise((resolve) => pending.push({ kind, body, release: () => resolve(answer()) }));
  }
  return Promise.reject(new Error(`unexpected ${path}`));
}

const run = (code) => vm.runInContext(code, context);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const settle = () => sleep(250);  // the plan's debounce (120 ms) and the answers' microtasks

// ---- what the page shows, and what the user does -----------------------------------------
function find(node, test) {
  if (!node || typeof node === "string") return null;
  if (test(node)) return node;
  for (const child of node.children) { const hit = find(child, test); if (hit) return hit; }
  return null;
}
const page = {
  get generateDisabled() { return elements.get("generate").disabled; },
  get estimate() { return elements.get("estimate").textContent; },
  get budget() { return run("({ preset: settings.preset, vram: settings.vram, ram: settings.ram })"); },
  stored() { return storage.get("zic.settings") ?? null; },
  preset(name) { elements.get("presets").children.find((b) => b.dataset.preset === name).onclick(); },
  // A browser sends no click to a disabled button: Ctrl+Enter has only generate()'s own guard.
  click() { way = "button"; const b = elements.get("generate"); if (!b.disabled) b.onclick(); },
  ctrlEnter() { way = "keys"; for (const fn of documentListeners.keydown || []) fn({ key: "Enter", ctrlKey: true, metaKey: false, preventDefault() {} }); },
  // Both ways of generating, now: what each sent is in `posts`.
  tryGenerate() { page.click(); page.ctrlEnter(); },
  type(text) { elements.get("prompt").listeners.input({ target: { value: text } }); },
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
const info = (over = {}) => ({ sizes: [{ label: "1024²", width: 1024, height: 1024 }, { label: "768²", width: 768, height: 768 }],
                                steps: 8, out: "outputs", models: false,
                                modes: {}, setup: false, device: "GPU", machine: "laptop", defaults: LAPTOP,
                                fp8_available: false, lossless_available: false, convrot_available: false, ...over });

async function load(settings, over) {
  newPage();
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

// Every input of the page, each a way to change what Generate would send. `start`: the
// settings saved before the page loads; `before`: the server changed meanwhile; `act`: the
// input; `want`: the request sent once every answer has come (sent: false, none: refused).
const INPUT_ROWS = [
  { name: "the prompt", start: CUSTOM, act: () => page.type("a grey wolf at dusk"),
    want: { prompt: "a grey wolf at dusk", vram_gib: 3, ram_gib: 4 } },
  { name: "a long prompt that no longer fits", start: { ...CUSTOM, vram: 2.5 }, act: () => page.type(LONG_PROMPT),
    want: { sent: false } },
  { name: "the width", start: CUSTOM, act: () => { const w = elements.get("width"); w.value = "768"; w.listeners.change({ target: w }); },
    want: { width: 768, height: 1024 } },
  { name: "a size", start: CUSTOM, act: () => find(elements.get("sizes"), (n) => n.dataset.w === 768).onclick(),
    want: { width: 768, height: 768 } },
  { name: "the mode", start: CUSTOM, act: () => elements.get("mode").children.find((b) => b.dataset.mode === "performance").onclick(),
    want: { mode: "performance" } },
  { name: "the VRAM slider", start: CUSTOM, act: () => elements.get("vram").listeners.input({ target: { value: "4.2" } }),
    want: { vram_gib: 4.2, ram_gib: 4 } },
  { name: "the RAM slider", start: CUSTOM, act: () => elements.get("ram").listeners.input({ target: { value: "6.5" } }),
    want: { vram_gib: 3, ram_gib: 6.5 } },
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
    act: () => { page.preset("fastest"); elements.get("ram").listeners.input({ target: { value: "3.5" } }); },
    want: { vram_gib: 3, ram_gib: 3.5, preset: "custom" } },
  { name: "a width typed, its field not left", start: CUSTOM, act: () => { elements.get("width").value = "768"; },
    want: { width: 768, height: 1024 } },
  { name: "a seed typed, its field not left", start: CUSTOM, act: () => { elements.get("seed").value = "7"; },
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
    act: () => find(elements.get("sizes"), (n) => n.dataset.w === 768).onclick(),
    want: { width: 768, height: 768, vram_gib: 1.9, ram_gib: 2.5, preset: "lightest" } },
  { name: "the refusal's fix", start: { ...CUSTOM, vram: 1.9 },
    act: () => find(elements.get("estimate"), (n) => n.tagName === "button").onclick(),
    want: { vram_gib: 2.1, ram_gib: 4, preset: "custom" } },
  { name: "the warm-up over (the same inputs planned again)", start: CUSTOM,
    act: () => event(IDLE), want: { vram_gib: 3, ram_gib: 4 } },
];

// One input, its answers held. "late": released oldest first. "crossed": the prompt typed
// again at once, the first input's plan answered within the pause before the new one is
// asked (an answer for older inputs: it may not move anything), then the rest released
// newest first. At every step both ways of generating are tried; every request sent is
// checked against the plan on screen (`wrong`); once every answer has come, both are tried
// again and must send `want`.
async function inputCase(row, timing) {
  await load(row.start);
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
  const before = posts.length;
  page.click(); page.ctrlEnter();
  return { row: row.name, timing, steps, sent: posts.slice(before), during: posts.slice(0, before),
           budget: page.budget, prompt: run("settings.prompt") };
}

const scenarios = {
  // Every input × both timings: what each saw (tests/test_ui_page.py checks them).
  async inputs() {
    const cases = [];
    for (const row of INPUT_ROWS) for (const timing of ["late", "crossed"]) cases.push(await inputCase(row, timing));
    return { cases, wants: Object.fromEntries(INPUT_ROWS.map((r) => [r.name, r.want])) };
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
