"use strict";
const $ = (id) => document.getElementById(id);
let state = {};
let plan = null;

const rupees = (v) => "₹" + Math.round(v).toLocaleString("en-IN");
const views = (v) => v >= 1e7 ? (v / 1e7).toFixed(2) + " crore"
  : v >= 1e5 ? (v / 1e5).toFixed(2) + " lakh" : Math.round(v).toLocaleString("en-IN");

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function say(text, mine) {
  const node = el("div", text, mine ? "msg me" : "msg");
  $("log").appendChild(node);
  $("log").scrollTop = $("log").scrollHeight;
}

function chips(list) {
  $("chips").replaceChildren(...list.map((text) => {
    const b = el("button", text);
    b.type = "button";
    b.addEventListener("click", () => send(text));
    return b;
  }));
}

function tooltip(node, text) {
  node.addEventListener("mousemove", (e) => {
    const tip = $("tip");
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = e.clientY + 14 + "px";
  });
  node.addEventListener("mouseleave", () => { $("tip").hidden = true; });
}

function range(line, max) {
  const box = el("div", undefined, "range");
  const band = el("i");
  band.style.left = (100 * line.low / max) + "%";
  band.style.width = (100 * (line.high - line.low) / max) + "%";
  const mid = el("u");
  mid.style.left = (100 * line.mid / max) + "%";
  box.append(band, mid);
  tooltip(box, `Low ${views(line.low)}\nMiddle ${views(line.mid)}\nHigh ${views(line.high)}`);
  return box;
}

function render(next, changes, approved) {
  plan = next;
  $("empty").hidden = !!plan;
  $("filled").hidden = !plan;
  if (!plan) return;

  const stat = (value, label) => {
    const box = el("div");
    box.append(el("b", value), el("span", label));
    return box;
  };
  $("stats").replaceChildren(
    stat(rupees(plan.spend), `of ${rupees(plan.budget)} (prices simulated)`),
    stat(views(plan.expected.mid), "views, middle estimate"),
    stat(`${views(plan.expected.low)} – ${views(plan.expected.high)}`, "if every post lands low, or high"),
  );
  $("changes").replaceChildren(...changes.map((c) => el("li", c)));

  const max = Math.max(1, ...plan.lines.map((l) => l.high));
  $("lines").replaceChildren(...plan.lines.map((line) => {
    const row = el("tr");
    const who = el("td");
    who.append(el("strong", line.id), el("small", line.category));
    const cost = el("td", rupees(line.spend));
    cost.append(el("small", `${line.posts} post${line.posts > 1 ? "s" : ""}`));
    const reach = el("td");
    reach.append(range(line, max), el("small", `${views(line.low)} · ${views(line.mid)} · ${views(line.high)}`));
    const why = el("td", line.reason);
    why.append(el("small", line.doubt, line.flagged ? "flag" : undefined));
    row.append(who, cost, reach, why);
    return row;
  }));

  $("given").replaceChildren(...plan.given_up.map((g) =>
    el("li", `${g.id}: about ${views(g.mid)} views for ${rupees(g.price_per_post)} a post. Left out: ${g.why}.`)));

  $("approve").hidden = approved || !plan.lines.length;
  $("download").hidden = !approved;
  $("reality").hidden = !approved;
  $("result").replaceChildren();
  chips(plan.lines.length ? [
    `Why not ${plan.given_up[0] ? plan.given_up[0].id : plan.lines[0].id}?`,
    `Cut the budget to ${rupees(Math.round(plan.budget * 0.6))}`,
    "Play it safer",
    `Drop ${plan.lines[0].id}`,
  ] : []);
}

async function post(path, body) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Something went wrong.");
  return data;
}

async function send(text) {
  say(text, true);
  try {
    const data = await post("/api/message", { state, text });
    state = data.state;
    say(data.reply, false);
    if (data.plan) render(data.plan, data.changes, data.approved);
  } catch (error) {
    say(error.message || "I could not reach the server.", false);
  }
}

function download() {
  const rows = [["creator", "category", "posts", "spend_inr_simulated", "views_low", "views_middle", "views_high", "check"],
    ...plan.lines.map((l) => [l.id, l.category, l.posts, l.spend, l.low, l.mid, l.high, l.flagged ? l.doubt : ""])];
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
  const link = el("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = "approved-plan.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

async function compareWithReality() {
  const data = await post("/api/reality", { state });
  const table = el("table");
  const head = el("tr");
  ["Creator", "Predicted range", "Middle", "What happened"].forEach((h) => head.append(el("th", h)));
  table.append(head, ...data.rows.map((r) => {
    const row = el("tr");
    const actual = r.actual === null ? "no later post in the data"
      : `${views(r.actual)}${r.actual < r.low ? " (below range)" : r.actual > r.high ? " (above range)" : " (inside range)"}`;
    [r.id, `${views(r.low)} – ${views(r.high)}`, views(r.predicted), actual].forEach((v) => row.append(el("td", v)));
    return row;
  }));
  $("result").replaceChildren(el("h3", "What the chosen creators' later posts averaged"), table);
}

function start() {
  state = {};
  plan = null;
  $("log").replaceChildren();
  render(null, [], false);
  say("Tell me about your campaign and your budget, in your own words.", false);
  chips(["We are launching a sunscreen for college students and we have ₹10 lakh"]);
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  $("text").value = "";
  send(text);
});
$("restart").addEventListener("click", start);
$("approve").addEventListener("click", () => {
  send("Approve this plan");
});
$("download").addEventListener("click", download);
$("reality").addEventListener("click", compareWithReality);

fetch("/api/meta").then((r) => r.json()).then((m) => {
  $("meta").textContent = `Planning as of ${m.as_of}, a past date. ${m.creators} creators. Data: ${m.source}. Creator prices are simulated.`;
});
start();
