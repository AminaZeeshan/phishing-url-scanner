"use strict";
// Decoration only: a shark eats "phish" that carry fake links and leaves safe ones alone.
// It reads nothing from the scanner except the risk tier and site name after a verdict is shown.
(() => {
  // Shark outline facing right, as cubic curves: [start, [c1, c2, end], ...]
  const SHAPES = {
    body: [[150, -2], [[128, -26], [84, -42], [26, -42]], [[-30, -42], [-88, -20], [-128, -6]], [[-131, -2], [-131, 3], [-128, 6]], [[-80, 22], [-20, 42], [34, 40]], [[60, 38], [78, 30], [88, 17]], [[108, 17], [128, 13], [142, 7]], [[149, 4], [152, 1], [150, -2]]],
    belly: [[-128, 3], [[-80, 8], [-10, 18], [40, 17]], [[70, 16], [110, 10], [146, 3]], [[142, 9], [110, 17], [88, 17]], [[78, 32], [60, 39], [34, 41]], [[-20, 43], [-80, 23], [-128, 7]]],
    dorsal: [[34, -39], [[18, -62], [0, -86], [-26, -92]], [[-18, -72], [-22, -52], [-34, -34]]],
    dorsal2: [[-78, -22], [[-86, -32], [-94, -38], [-104, -39]], [[-100, -30], [-102, -22], [-106, -14]]],
    tail: [[-120, -8], [[-136, -26], [-152, -52], [-178, -66]], [[-168, -40], [-158, -16], [-150, -2]], [[-156, 14], [-162, 28], [-172, 42]], [[-150, 36], [-134, 20], [-120, 8]]],
    fin: [[46, 26], [[34, 48], [14, 70], [-18, 80]], [[-10, 62], [-2, 44], [6, 32]]],
    jaw: [[84, 13], [[104, 18], [122, 19], [136, 14]], [[132, 26], [110, 36], [78, 34]]],
  };
  const flatten = ([start, ...curves]) => {
    const points = [start];
    let p = start;
    for (const [a, b, c] of curves) {
      for (let i = 1; i <= 10; i++) {
        const t = i / 10, u = 1 - t;
        points.push([0, 1].map((k) => u * u * u * p[k] + 3 * u * u * t * a[k] + 3 * u * t * t * b[k] + t * t * t * c[k]));
      }
      p = c;
    }
    return points;
  };
  const shapes = Object.fromEntries(Object.entries(SHAPES).map(([k, v]) => [k, flatten(v)]));

  const canvas = document.getElementById("sea");
  const lane = document.getElementById("lane");
  const toggle = document.getElementById("motion");
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  const FAKE = ["login-bank.xyz", "free-prize.top", "verify-user.xyz", "account-locked.click", "secure-pay-help.icu", "192.168.10.5/login", "xn--pple-43d.com", "win-iphone.live"];
  const SAFE = ["www.python.org", "www.wikipedia.org", "www.example.com"];
  const CORAL = "#ff7466", TEAL = "#35c2a5";
  const random = (a, b) => a + Math.random() * (b - a);
  const pick = (list) => list[Math.floor(Math.random() * list.length)];

  let width = 0, height = 0, laneTop = 0, laneHeight = 0, scale = 1, clock = 0;
  let fish = [], bubbles = [], crumbs = [];
  const shark = { x: -200, y: 0, dir: 1, mouth: 0, speed: 125, gulp: 0 };

  function measure() {
    const box = canvas.parentElement.getBoundingClientRect(), row = lane.getBoundingClientRect();
    laneTop = row.top - box.top;
    laneHeight = row.height;
    scale = Math.min(laneHeight / 195, 1);
    if (box.width === width && box.height === height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    width = box.width; height = box.height;
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  function addFish(text, safe, x) {
    const from = x === undefined ? (Math.random() < 0.5 ? -120 : width + 120) : x;
    const dir = x === undefined ? (from < 0 ? 1 : -1) : -shark.dir;
    fish.push({ text, safe, x: from, dir, speed: random(16, 34) * (safe ? 1.5 : 1), level: safe ? pick([0.14, 0.88]) : random(0.34, 0.68), phase: random(0, 6) });
  }
  const fishY = (f) => laneTop + laneHeight * f.level + Math.sin(clock * 1.6 + f.phase) * 5 * scale;

  function start() {
    bubbles = Array.from({ length: 34 }, () => ({ x: random(0, width), y: random(0, height), r: random(1, 4.5), v: random(10, 34) }));
    shark.y = laneTop + laneHeight / 2;
    shark.x = width * 0.16;
    [0.44, 0.66, 0.88].forEach((p) => addFish(pick(FAKE), false, width * p));
    addFish(pick(SAFE), true, width * 0.72);
  }

  function bite(f) {
    shark.gulp = 0.35;
    const mouthX = shark.x + shark.dir * 118 * scale;
    for (const letter of f.text) crumbs.push({ letter, x: mouthX + shark.dir * 26 * scale + random(-14, 14), y: fishY(f), vx: random(-50, 50) + shark.dir * 40, vy: random(-70, 10), age: 0 });
    for (let i = 0; i < 7; i++) bubbles.push({ x: mouthX, y: fishY(f), r: random(1.5, 5), v: random(40, 80), once: true });
  }

  function step(dt) {
    clock += dt;
    const reach = 118 * scale;
    const food = fish.filter((f) => !f.safe && (f.x - shark.x) * shark.dir > reach * 0.6 && f.x > 20 && f.x < width - 20)
      .sort((a, b) => Math.abs(a.x - shark.x) - Math.abs(b.x - shark.x))[0];
    const gap = food ? Math.abs(food.x - shark.x) - reach : Infinity;
    const home = laneTop + laneHeight * 0.5 + Math.sin(clock * 0.7) * 10 * scale;
    const goalY = food ? fishY(food) - 14 * scale : home;
    shark.y += (goalY - shark.y) * Math.min(dt * (gap < 240 ? 3.2 : 1.2), 1);
    shark.x += shark.dir * dt * (gap < 190 ? 235 : shark.speed) * Math.max(scale, 0.6);
    shark.gulp = Math.max(0, shark.gulp - dt);
    const open = shark.gulp > 0 ? 0 : gap < 130 ? 1 : 0;
    shark.mouth += (open - shark.mouth) * Math.min(dt * 11, 1);
    if (food && gap < 26 * scale) { bite(food); fish = fish.filter((f) => f !== food); }
    if (shark.x * shark.dir > (shark.dir > 0 ? width : 0) + 230 * scale) shark.dir *= -1;

    fish.forEach((f) => { f.x += f.dir * f.speed * dt; });
    fish = fish.filter((f) => f.x > -170 && f.x < width + 170);
    const wanted = Math.max(2, Math.round(width / 330));
    if (fish.filter((f) => !f.safe).length < wanted && Math.random() < dt * 0.9) addFish(pick(FAKE), false);
    if (!fish.some((f) => f.safe) && Math.random() < dt * 0.6) addFish(pick(SAFE), true);

    bubbles.forEach((b) => { b.y -= b.v * dt; b.x += Math.sin(clock * 2 + b.r * 9) * 8 * dt; if (b.y < -8 && !b.once) { b.y = height + 8; b.x = random(0, width); } });
    bubbles = bubbles.filter((b) => b.y > -9);
    crumbs.forEach((c) => { c.age += dt; c.x += c.vx * dt; c.y += c.vy * dt; c.vy += 60 * dt; c.vx *= 1 - dt; });
    crumbs = crumbs.filter((c) => c.age < 1.1);
  }

  // ---------- drawing ----------
  function trace(points, bend) {
    ctx.beginPath();
    points.forEach(([x, y], i) => { const [a, b] = bend(x, y); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
    ctx.closePath();
  }

  function drawShark() {
    const beat = clock * 5.2;
    const sway = (x) => { const far = (150 - x) / 320; return Math.sin(beat + x * 0.014) * 10 * far * far; };
    const bend = (x, y) => [x, y + sway(x)];
    const tail = (x, y) => [-124 + (x + 124) * (0.72 + 0.28 * Math.cos(beat)), y + sway(x)];
    const fill = (name, color, map = bend) => { trace(shapes[name], map); ctx.fillStyle = color; ctx.fill(); };
    ctx.save();
    ctx.translate(shark.x, shark.y);
    ctx.scale(shark.dir * scale, scale);
    ctx.rotate(Math.sin(clock * 1.1) * 0.03);
    fill("tail", "#75849a", tail);
    fill("dorsal2", "#75849a");
    fill("dorsal", "#7f8ea4");
    // open mouth, then the lower jaw turning around its hinge
    const angle = shark.mouth * 0.5, hinge = [86, 14];
    const jaw = (x, y) => { const dx = x - hinge[0], dy = y - hinge[1]; return [hinge[0] + dx * Math.cos(angle) - dy * Math.sin(angle), hinge[1] + dx * Math.sin(angle) + dy * Math.cos(angle) + sway(90)]; };
    if (angle > 0.03) {
      ctx.beginPath(); ctx.moveTo(84, 12 + sway(84)); ctx.lineTo(141, 6 + sway(141)); ctx.lineTo(...jaw(134, 15)); ctx.closePath();
      ctx.fillStyle = "#8f2b38"; ctx.fill();
    }
    fill("jaw", "#d9e0e9", jaw);
    const back = ctx.createLinearGradient(0, -44, 0, 40);
    back.addColorStop(0, "#66768d"); back.addColorStop(0.55, "#96a4b7"); back.addColorStop(1, "#b9c4d2");
    fill("body", back);
    fill("belly", "#eef2f6");
    if (angle > 0.03) {
      ctx.fillStyle = "#fff";
      for (let i = 0; i < 5; i++) {
        const x = 98 + i * 8.5, top = 15.5 - i * 1.7 + sway(x);
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x + 7, top - 1.4); ctx.lineTo(x + 4, top + 8); ctx.fill();
        ctx.beginPath(); ctx.moveTo(...jaw(x - 2, 17)); ctx.lineTo(...jaw(x + 5, 17)); ctx.lineTo(...jaw(x + 1.5, 10)); ctx.fill();
      }
    }
    fill("fin", "#6c7c93");
    ctx.strokeStyle = "rgba(38, 54, 82, .5)"; ctx.lineWidth = 2; ctx.lineCap = "round";
    for (let i = 0; i < 4; i++) { const x = 60 - i * 8, y = sway(x); ctx.beginPath(); ctx.moveTo(x + 3, -13 + y); ctx.quadraticCurveTo(x - 5, 0 + y, x + 1, 12 + y); ctx.stroke(); }
    const eye = sway(108) - 13;
    ctx.fillStyle = "#0a1a3a"; ctx.beginPath(); ctx.arc(108, eye, 4.6, 0, 7); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(109.6, eye - 1.6, 1.5, 0, 7); ctx.fill();
    ctx.strokeStyle = "#4b5b74"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(100, eye - 8); ctx.lineTo(114, eye - 5); ctx.stroke();
    ctx.restore();
  }

  function drawFish(f) {
    const size = Math.max(scale, 0.72), y = fishY(f), color = f.safe ? TEAL : CORAL;
    ctx.font = `600 ${14 * size}px Consolas, Menlo, monospace`;
    const half = ctx.measureText(f.text).width / 2 + 17 * size, tall = 15 * size;
    ctx.save();
    ctx.translate(f.x, y);
    const flick = Math.sin(clock * 9 + f.phase) * 4 * size, back = -f.dir;
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(back * (half - 5), 0); ctx.lineTo(back * (half + 17 * size), -13 * size + flick); ctx.lineTo(back * (half + 11 * size), flick / 2); ctx.lineTo(back * (half + 17 * size), 13 * size + flick); ctx.fill();
    ctx.beginPath(); ctx.moveTo(-9 * size, -tall + 2); ctx.quadraticCurveTo(back * 6 * size, -tall - 12 * size, back * 15 * size, -tall + 2); ctx.fill();
    const flat = half - tall * 1.25;   // rounded body with slightly pointed ends
    ctx.beginPath(); ctx.moveTo(-flat, -tall); ctx.lineTo(flat, -tall);
    ctx.bezierCurveTo(half - 4, -tall, half, -tall * 0.4, half, 0); ctx.bezierCurveTo(half, tall * 0.4, half - 4, tall, flat, tall);
    ctx.lineTo(-flat, tall); ctx.bezierCurveTo(-half + 4, tall, -half, tall * 0.4, -half, 0); ctx.bezierCurveTo(-half, -tall * 0.4, -half + 4, -tall, -flat, -tall); ctx.fill();
    ctx.fillStyle = "#0a1a3a"; ctx.beginPath(); ctx.arc(f.dir * (half - 8 * size), -3 * size, 2.3 * size, 0, 7); ctx.fill();
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(f.text, back * 3 * size, 1);
    ctx.restore();
  }

  function draw() {
    const water = ctx.createLinearGradient(0, 0, 0, height);
    water.addColorStop(0, "#1c3a6e"); water.addColorStop(0.45, "#102650"); water.addColorStop(1, "#0a1a3a");
    ctx.fillStyle = water; ctx.fillRect(0, 0, width, height);
    for (let i = 0; i < 5; i++) {   // light from the surface
      const x = width * (0.1 + i * 0.21) + Math.sin(clock * 0.25 + i * 2) * 40;
      const ray = ctx.createLinearGradient(0, 0, 0, height * 0.85);
      ray.addColorStop(0, `rgba(178, 200, 232, ${0.13 + 0.04 * Math.sin(clock * 0.5 + i)})`); ray.addColorStop(1, "rgba(178, 200, 232, 0)");
      ctx.fillStyle = ray;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + 60, 0); ctx.lineTo(x - 60, height); ctx.lineTo(x - 230, height); ctx.fill();
    }
    ctx.strokeStyle = "rgba(208, 222, 242, .42)"; ctx.lineWidth = 1.2;
    bubbles.forEach((b) => { ctx.beginPath(); ctx.arc(b.x, b.y, b.r, 0, 7); ctx.stroke(); });
    fish.filter((f) => f.safe).forEach(drawFish);
    fish.filter((f) => !f.safe).forEach(drawFish);
    drawShark();
    ctx.font = "700 14px Consolas, Menlo, monospace"; ctx.textAlign = "center";
    crumbs.forEach((c) => { ctx.globalAlpha = 1 - c.age / 1.1; ctx.fillStyle = CORAL; ctx.fillText(c.letter, c.x, c.y); });
    ctx.globalAlpha = 1;
  }

  // ---------- running ----------
  let last = 0, frame = 0;
  function loop(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    measure(); step(dt); draw();
    frame = requestAnimationFrame(loop);
  }
  function run() {
    cancelAnimationFrame(frame);
    if (toggle.checked && !document.hidden) { last = performance.now(); frame = requestAnimationFrame(loop); }
    else { measure(); draw(); }
  }
  const stored = (() => { try { return localStorage.getItem("motion"); } catch { return null; } })();
  toggle.checked = stored ? stored === "on" : !matchMedia("(prefers-reduced-motion: reduce)").matches;
  toggle.onchange = () => { try { localStorage.setItem("motion", toggle.checked ? "on" : "off"); } catch { /* not kept */ } run(); };
  document.addEventListener("visibilitychange", run);
  window.addEventListener("resize", () => { if (!toggle.checked) run(); });
  // After a verdict the checked site joins the scene: risky ones become food, safe ones swim by.
  window.addEventListener("verdict", ({ detail }) => {
    if (!detail.domain || detail.tier.startsWith("Medium")) return;
    const safe = detail.tier.startsWith("Low");
    const name = detail.domain.length > 26 ? detail.domain.slice(0, 25) + "…" : detail.domain;
    const room = shark.dir > 0 ? width - shark.x : shark.x;
    if (room < 400 * scale) shark.dir = shark.x < width / 2 ? 1 : -1;   // turn towards open water
    const ahead = shark.x + shark.dir * 330 * Math.max(scale, 0.6);
    addFish(name, safe, Math.min(Math.max(ahead, 110), width - 110));
    if (!toggle.checked) run();
  });

  measure(); start(); run();
  const skip = document.getElementById("splash");
  const close = () => skip.classList.add("skip");
  skip.onclick = close;
  window.addEventListener("keydown", close, { once: true });
})();
