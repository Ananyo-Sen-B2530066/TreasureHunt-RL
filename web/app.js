const $ = id => document.getElementById(id);
const modes = {manual:"Manual player", guide:"Pathfinding guide", dqn:"Trained DQN"};
const actions = ["Up", "Down", "Left", "Right"];
// Tile IDs follow env/treasure_env.py; the agent is drawn over its tile.
const tileNames = ["road", "wall", "treasure", "trap_static", "heart", "trap_dynamic", "final_treasure"];
const sprites = {};
async function loadSprites() {
  await Promise.all([...tileNames, "agent"].map(async name => {
    const image = new Image();
    image.src = `/sprites/${name}.png`;
    await image.decode();
    sprites[name] = image;
  }));
  const labels = {agent:"You", treasure:"Treasure", final_treasure:"Final treasure",
    heart:"Life", trap_static:"Trap", trap_dynamic:"Moving trap", road:"Road", wall:"Wall"};
  for (const [name, label] of Object.entries(labels)) {
    const item = document.createElement("span");
    sprites[name].alt = "";
    item.append(sprites[name], label);
    $("legend").append(item);
  }
}
const owner = localStorage.huntPlayer || (localStorage.huntPlayer = crypto.randomUUID());
let round, replay = false, playing = false, timer, busy = false, offset = 0;
let history = [], models = [];

async function request(path, body, asText = false) {
  const options = {headers: {"X-Player-Key":owner}};
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const result = await fetch(`/api/${path}`, options);
  if (!result.ok) {
    const detail = await result.json().catch(() => ({}));
    const error = new Error(typeof detail.detail === "string" ? detail.detail : `Request failed (${result.status})`);
    error.status = result.status;
    throw error;
  }
  return asText ? result.text() : result.json();
}

function pause() {
  playing = false;
  clearTimeout(timer);
  $("play").textContent = "Play";
}

async function run(fn) {
  if (busy) return;
  busy = true;
  try { await fn(); }
  catch (error) {
    pause();
    $("status").textContent = error.message;
  } finally { busy = false; }
}

function drawBoard(frame) {
  const ctx = $("board").getContext("2d");
  const size = 600 / Math.max(frame.board.length, frame.board[0].length);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 600, 600);
  ctx.imageSmoothingEnabled = false;
  const [ar, ac] = frame.position;
  frame.board.forEach((row, r) => row.forEach((tile, c) => {
    const distance = Math.abs(r-ar) + Math.abs(c-ac);
    const fog = distance > 4;
    let visible = !fog || [0,1,4].includes(tile);
    if (visible && [2,3,6].includes(tile)) {
      visible = r === ar || c === ac;
      for (let i = 1; visible && i < distance; i++) {
        visible = frame.board[ar + i*Math.sign(r-ar)][ac + i*Math.sign(c-ac)] !== 1;
      }
    }
    ctx.drawImage(sprites[visible ? tileNames[tile] : "road"], c * size, r * size, size, size);
    if (fog) {
      ctx.fillStyle = "rgba(20,20,20,.63)";
      ctx.fillRect(c * size, r * size, size, size);
    }
  }));
  ctx.drawImage(sprites.agent, ac * size, ar * size, size, size);
}

function render() {
  const f = round.frame;
  $("emptyMap").hidden = true;
  drawBoard(f);
  $("roundTitle").textContent = `${replay ? "Replay" : modes[round.mode]} · ${round.level}`;
  $("stats").replaceChildren();
  const metrics = {Round:round.id.slice(0,8), Step:f.step, Score:f.score, Lives:f.lives,
    "Treasures left":f.remaining, Hint:f.hint, Move:actions[f.action] || "—",
    Reward:f.reward, "Total reward":f.total};
  for (const [name, value] of Object.entries(metrics)) {
    const term = document.createElement("dt"), detail = document.createElement("dd");
    term.textContent = name; detail.textContent = value;
    $("stats").append(term, detail);
  }
  $("status").textContent = f.reason || (replay ? `Replay · step ${f.step} of ${round.step}` : "Recording · every move is saved.");
  $("pad").hidden = replay || round.mode !== "manual" || !!f.reason;
  $("playback").hidden = !replay && round.mode === "manual";
  $("seekLabel").hidden = !replay;
  $("seek").max = round.step;
  $("seek").value = f.step;
  $("download").hidden = false;
  const ended = replay ? f.step >= round.step : !!f.reason;
  $("next").disabled = $("play").disabled = ended;
  if (ended) pause();
}

async function openRound(id, recorded) {
  pause();
  round = await request(`rounds/${id}${recorded ? "?step=0" : ""}`);
  replay = recorded;
  if (!replay) localStorage.huntRound = id;
  render();
}

async function advance(action) {
  if (!round || round.frame.reason || (replay && round.frame.step >= round.step)) return;
  if (replay) {
    round = await request(`rounds/${round.id}?step=${round.frame.step + 1}`);
  } else {
    try {
      round.frame = await request(`rounds/${round.id}/moves`, {step:round.step, action});
    } catch (error) {
      if (error.status !== 409) throw error;
      round = await request(`rounds/${round.id}`);
      pause();
    }
    round.step = round.frame.step;
  }
  render();
  if (round.frame.reason && !replay) await loadRecords();
}

function schedule() {
  timer = setTimeout(async () => {
    if (!playing) return;
    await run(() => advance());
    if (playing) schedule();
  }, Number($("delay").value));
}

$("play").onclick = () => {
  if (playing) return pause();
  if (busy) return;
  playing = true;
  $("play").textContent = "Pause";
  schedule();
};
$("next").onclick = () => run(async () => { pause(); await advance(); });
$("seek").onchange = () => run(async () => {
  pause();
  round = await request(`rounds/${round.id}?step=${$("seek").value}`);
  render();
});
$("start").onclick = () => run(async () => {
  pause();
  round = await request("rounds", {level:$("level").value, mode:$("mode").value});
  replay = false;
  localStorage.huntRound = round.id;
  render();
  offset = 0;
  await loadRecords();
});
function manual(action) {
  if (round?.mode === "manual" && !replay && !round.frame.reason) run(() => advance(action));
}
document.querySelectorAll("[data-action]").forEach(b => b.onclick = () => manual(Number(b.dataset.action)));
document.addEventListener("keydown", event => {
  if (["INPUT","SELECT","TEXTAREA"].includes(event.target.tagName) || event.metaKey || event.ctrlKey) return;
  const action = {ArrowUp:0,w:0,ArrowDown:1,s:1,ArrowLeft:2,a:2,ArrowRight:3,d:3}[event.key];
  if (action !== undefined && round?.mode === "manual" && !replay && !round.frame.reason) {
    event.preventDefault();
    manual(action);
  }
});

async function loadRecords() {
  const rows = await request(`rounds?offset=${offset}`);
  $("records").textContent = rows.length ? "" : "No rounds on this page.";
  for (const row of rows) {
    const line = document.createElement("div"), text = document.createElement("span");
    text.textContent = `${new Date(row.created).toLocaleString()} · ${row.level} · ${modes[row.mode]} · ${row.step} steps${row.reason ? ` · ${row.reason}` : ""}`;
    line.append(text);
    for (const label of row.reason ? ["Replay"] : ["Replay", "Resume"]) {
      const button = document.createElement("button");
      button.textContent = label;
      button.onclick = () => run(async () => {
        await openRound(row.id, label === "Replay");
        $("roundTitle").scrollIntoView({block:"center"});
      });
      line.append(button);
    }
    $("records").append(line);
  }
  $("older").disabled = rows.length < 30;
  $("newer").disabled = offset === 0;
}
$("refresh").onclick = () => run(loadRecords);
$("older").onclick = () => run(async () => { offset += 30; await loadRecords(); });
$("newer").onclick = () => run(async () => { offset = Math.max(0, offset - 30); await loadRecords(); });
$("download").onclick = () => run(async () => {
  const text = await request(`rounds/${round.id}/csv`, undefined, true);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type:"text/csv"}));
  link.download = `round-${round.id}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

function trainingStats() {
  const row = history[Number($("episode").value) - 1];
  $("trainingStats").textContent = row
    ? `Episode ${row.episode} of ${history.length} · Reward ${row.total_reward} · ${row.steps_taken} steps · ${row.treasures_collected} treasures · Final score ${row.final_score}`
    : "Choose an episode in range.";
}
async function loadTraining() {
  const level = $("historyLevel").value;
  const rows = await request(`training/${level}`);
  if (level !== $("historyLevel").value) return;
  history = rows;
  $("trainingCsv").href = `/api/training/${level}?download=true`;
  $("episode").value = 1;
  $("episode").max = rows.length;
  trainingStats();
  const ctx = $("chart").getContext("2d");
  const values = rows.map(r => Number(r.avg_reward_100));
  const min = Math.min(...values), max = Math.max(...values);
  ctx.clearRect(0,0,960,150);
  ctx.fillStyle = "#bef3e0";
  ctx.font = "14px system-ui";
  ctx.fillText(max.toFixed(0),4,18);
  ctx.fillText(min.toFixed(0),4,140);
  ctx.strokeStyle = "#7ff1d0";
  ctx.beginPath();
  values.forEach((v,i) => ctx.lineTo(50 + i * 900 / Math.max(1,values.length-1), 140 - 128*(v-min)/(max-min || 1)));
  ctx.stroke();
}
$("episode").oninput = trainingStats;
$("historyLevel").onchange = () => loadTraining().catch(e => $("trainingStats").textContent = e.message);
function updateModes() {
  const available = models.includes($("level").value);
  $("trained").disabled = !available;
  $("trained").textContent = available ? "Trained DQN" : "Trained DQN (unavailable)";
  if (!available && $("mode").value === "dqn") $("mode").value = "guide";
}
$("level").onchange = updateModes;
loadTraining().catch(e => $("trainingStats").textContent = e.message);
run(async () => {
  await loadSprites();
  models = await request("models");
  updateModes();
  await loadRecords();
  if (localStorage.huntRound) await openRound(localStorage.huntRound, false);
});
