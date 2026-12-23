"use strict";
// Links are only ever written with textContent, so they stay plain text:
// nothing here creates an <a href> from a scanned link or uses innerHTML.
const $ = (id) => document.getElementById(id);
const PAGE = 50;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const tierClass = (tier) => tier.split(" ")[0];
const formatScore = (s) => (s === null ? "" : s > 0.9995 ? "> 0.999" : s < 0.0005 ? "< 0.001" : s.toFixed(3));

function showMessage(text) {
  $("message").textContent = text || "";
  $("message").hidden = !text;
}

async function send(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The scanner is not running. Start it again with: python -m scanner.cli serve");
  }
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "The request could not be read.");
    error.columns = data.columns || [];
    throw error;
  }
  return data;
}

let batch = null;
let page = 0;

// Once there is something to read, the sea gets smaller to make room.
function showResults() {
  $("intro").hidden = true;
  document.body.classList.add("compact");
}

// Tabs
const tabs = [$("tab-one"), $("tab-many")];
function selectTab(tab) {
  tabs.forEach((t) => {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  });
  showMessage("");
  $("result").hidden = true;
  $("batch-result").hidden = tab !== $("tab-many") || !batch;
  $("intro").hidden = !$("batch-result").hidden;
  document.body.classList.toggle("compact", $("intro").hidden);
}
tabs.forEach((tab, i) => {
  tab.onclick = () => selectTab(tab);
  tab.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { selectTab(tabs[1 - i]); tabs[1 - i].focus(); }
  };
});

// One link
let currentUrl = null;
let latestScan = 0;
async function scan(url) {
  const ticket = ++latestScan;
  showMessage("");
  try {
    const data = await send("/api/scan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, model: $("model").value, explain: $("explain").checked }),
    });
    if (ticket !== latestScan) return;
    currentUrl = url;
    renderResult(data);
    window.dispatchEvent(new CustomEvent("verdict", { detail: { tier: data.verdict.risk_tier, domain: data.verdict.domain } }));
  } catch (error) {
    if (ticket !== latestScan) return;
    $("result").hidden = true;
    showMessage(error.message);
  }
}

function meter(score, limits) {
  // Zones are drawn on a log-odds scale because the tuned limits sit close to zero.
  const place = (p) => {
    const q = Math.min(Math.max(p, 0.0005), 0.9995);
    return 50 + (50 * Math.log(q / (1 - q))) / Math.log(0.9995 / 0.0005);
  };
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Score ${formatScore(score)}. Medium starts at ${limits.low.toFixed(3)}, high at ${limits.high.toFixed(3)}.`);
  const add = (name, attrs, text) => {
    const n = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text) n.textContent = text;
    svg.append(n);
  };
  const a = place(limits.low), b = place(limits.high), at = place(score);
  add("rect", { x: "0%", y: 0, width: `${a}%`, height: 12, fill: "#5cc49a" });
  add("rect", { x: `${a}%`, y: 0, width: `${b - a}%`, height: 12, fill: "#f3bb4d" });
  add("rect", { x: `${b}%`, y: 0, width: `${100 - b}%`, height: 12, fill: "#ee7f88" });
  add("rect", { x: `${at}%`, transform: "translate(-3 0)", y: -5, width: 6, height: 22, rx: 3, fill: "#0b2559" });
  const style = { y: 34, "font-size": 13, fill: "#4d628a" };
  add("text", { ...style, x: "0%" }, "Low");
  add("text", { ...style, x: `${(a + b) / 2}%`, "text-anchor": "middle" }, "Medium");
  add("text", { ...style, x: "100%", "text-anchor": "end" }, "High");
  return el("div", { className: "meter" }, svg);
}

function renderResult({ verdict, thresholds, explanation }) {
  const box = $("result");
  box.replaceChildren();
  box.className = tierClass(verdict.risk_tier);

  const pieces = el("div", { className: "pieces" });
  if (verdict.parts.length) verdict.parts.forEach((p) => pieces.append(el("span", { className: p.kind, textContent: p.text })));
  else pieces.append(el("span", { textContent: verdict.url.slice(0, 400) }));
  const names = { mlp_v1: "neural network", logreg_v1: "logistic regression" };
  const scored = verdict.score !== null;
  const link = el("div", { className: "link" }, pieces);
  if (verdict.domain) link.append(el("p", { className: "owner" }, "This link goes to ", el("strong", { textContent: verdict.domain }), ". The rest of the link can say anything."));
  const stamp = el("div", { className: "stamp" }, el("h2", { className: "tier", textContent: verdict.risk_tier }));
  if (scored) stamp.append(el("p", { textContent: `Score ${formatScore(verdict.score)}` }));
  const top = el("section", { className: "specimen" }, stamp, link);

  const left = el("section", { className: "verdict" });
  left.setAttribute("aria-label", "Verdict");
  if (!scored) {
    left.append(el("h3", { textContent: "Why there is no score" }), el("p", { textContent: verdict.reason }));
  } else {
    left.append(
      meter(verdict.score, thresholds),
      el("p", { className: "score", textContent: `Scored by the ${names[verdict.model]}. The ${names[verdict.other_model]} gives ${formatScore(verdict.other_score)} (${verdict.other_tier}).` }));
    if (verdict.warnings.length) left.append(el("ul", { className: "warn" }, ...verdict.warnings.map((w) => el("li", { textContent: w.message }))));
    const largest = Math.max(...verdict.top_contributions.map((c) => Math.abs(c.contribution)));
    const rows = verdict.top_contributions.map((c) => {
      const up = c.direction === "raises";
      const fill = el("span", { className: "fill" });
      fill.style.width = `${(50 * Math.abs(c.contribution)) / largest}%`;
      return el("tr", { className: up ? "up" : "down" },
        el("td", { textContent: c.label }), el("td", { textContent: c.value }),
        el("td", { className: "effect" }, el("span", { className: "track" }, fill), el("span", { className: "word", textContent: up ? "Raises risk" : "Lowers risk" })),
        el("td", { className: "num", textContent: (c.contribution > 0 ? "+" : "") + c.contribution.toFixed(2) }));
    });
    left.append(el("h3", { textContent: "Strongest clues in the text" }),
      el("table", { className: "clues" }, el("thead", {}, el("tr", {}, el("th", { textContent: "Clue" }), el("th", { textContent: "In this link" }), el("th", { textContent: "Effect" }), el("th", { className: "num", textContent: "Weight" }))), el("tbody", {}, ...rows)));
  }

  const right = el("aside", { className: "playbook" });
  right.setAttribute("aria-label", "Playbook guidance");
  right.append(el("h2", { textContent: "Playbook guidance" }), el("p", { textContent: explanation.summary_text }));
  if (explanation.recommended_actions.length) right.append(el("h3", { textContent: "What to do" }), el("ul", {}, ...explanation.recommended_actions.map((a) => el("li", { textContent: a }))));
  explanation.citations.forEach((c) => right.append(el("details", {},
    el("summary", { textContent: `${c.title} [${c.card_id}]` }), el("p", { textContent: c.text }), el("p", { className: "small", textContent: `Based on: ${c.source}` }))));
  right.append(el("p", { className: "small", textContent: "Looked up after scoring. It cannot change the verdict." }));

  showResults();
  box.append(top, el("div", { className: "panels" }, left, right));
  box.hidden = false;
}

$("scan-form").onsubmit = (e) => { e.preventDefault(); scan($("url").value); };
document.querySelectorAll("[data-url]").forEach((b) => { b.onclick = () => { $("url").value = b.dataset.url; scan(b.dataset.url); }; });
$("explain").onchange = $("model").onchange = () => { if (!$("result").hidden && currentUrl) scan(currentUrl); };

// CSV
$("file").onchange = () => { $("column-pick").hidden = true; showMessage(""); };
$("batch-form").onsubmit = async (e) => {
  e.preventDefault();
  const file = $("file").files[0];
  $("result").hidden = true;
  $("batch-result").hidden = true;
  if (!file) return showMessage("Choose a CSV file first.");
  if (file.size > 10 * 1024 * 1024) return showMessage("The file is larger than 10 MB. Use the command line: python -m scanner.cli batch input.csv output.csv");
  showMessage("");
  const button = e.target.querySelector(".primary");
  button.disabled = true;
  const query = new URLSearchParams({ model: $("model").value });
  if (!$("column-pick").hidden) query.set("column", $("column").value);
  try {
    batch = await send(`/api/batch?${query}`, { method: "POST", headers: { "Content-Type": "text/csv" }, body: file });
    page = 0;
    renderBatch();
  } catch (error) {
    showMessage(error.message);
    if (error.columns && error.columns.length) {
      $("column").replaceChildren(...error.columns.map((c) => el("option", { value: c, textContent: c || "(no name)" })));
      $("column-pick").hidden = false;
    }
  } finally { button.disabled = false; }
};

function renderBatch() {
  const box = $("batch-result");
  const counts = el("div", { className: "counts" }, ...Object.entries(batch.counts).map(([tier, n]) =>
    el("div", { className: tierClass(tier) }, el("b", { textContent: n.toLocaleString() }), tier)));
  const start = page * PAGE;
  const rows = batch.rows.slice(start, start + PAGE).map((r) => el("tr", {},
    el("td", { className: "num", textContent: r.row }),
    el("td", {}, el("span", { className: "link-text", textContent: r.url.length > 120 ? r.url.slice(0, 120) + "..." : r.url || "(empty)" }), r.reason ? el("div", { className: "small", textContent: r.reason }) : null),
    el("td", {}, el("span", { className: "tiername " + tierClass(r.risk_tier), textContent: r.risk_tier })),
    el("td", { className: "num", textContent: formatScore(r.score) }),
    el("td", {}, r.score === null ? null : el("button", { type: "button", className: "plain", textContent: "Details", onclick: async () => { await scan(r.url); $("result").scrollIntoView({ block: "start" }); } }))));
  const pages = Math.ceil(batch.rows.length / PAGE);
  const move = (d) => () => { page += d; renderBatch(); };
  const table = el("div", {}, el("h2", { textContent: "Links, riskiest first" }),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", { className: "num", textContent: "Row" }), el("th", { textContent: "Link" }), el("th", { textContent: "Risk" }), el("th", { className: "num", textContent: "Score" }), el("th"))), el("tbody", {}, ...rows)),
    pages > 1 ? el("div", { className: "pager" },
      el("button", { type: "button", className: "plain", textContent: "Previous", disabled: page === 0, onclick: move(-1) }),
      `Page ${page + 1} of ${pages}`,
      el("button", { type: "button", className: "plain", textContent: "Next", disabled: page + 1 >= pages, onclick: move(1) })) : null);
  const domains = el("div", {}, el("h2", { textContent: "Riskiest domains" }),
    batch.top_domains.length ? el("table", {}, el("thead", {}, el("tr", {}, el("th", { textContent: "Domain" }), el("th", { className: "num", textContent: "High-risk links" }))),
      el("tbody", {}, ...batch.top_domains.map((d) => el("tr", {}, el("td", { className: "link-text", textContent: d.domain }), el("td", { className: "num", textContent: `${d.high_risk} of ${d.links}` })))))
      : el("p", { textContent: "No high-risk links were found." }));
  box.replaceChildren(counts, el("a", { className: "download", href: `/api/export/${encodeURIComponent(batch.export_id)}`, download: "scan_results.csv", textContent: "Download all results as CSV" }), el("div", { className: "columns" }, table, domains));
  showResults();
  box.hidden = false;
}

send("/api/health").then((h) => { if (h.playbook !== "ok") showMessage("The playbook could not be loaded. Scores still work normally."); }).catch((e) => showMessage(e.message));
