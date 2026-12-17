import * as storage from "./storage.js";

const $ = id => document.getElementById(id);
const modes = {manual:"Manual player", guide:"Pathfinding guide", dqn:"Trained DQN"};
const actions = ["Up", "Down", "Left", "Right"];
const PAGE = 30;
// Tile IDs follow env/treasure_env.py; the agent is drawn over its tile.
const tileNames = ["road", "wall", "treasure", "trap_static", "heart", "trap_dynamic", "final_treasure"];
const sprites = {};
let spritesReady = false;
let spritesLoading = null;
let round, replay = false, playing = false, timer, busy = false, offset = 0;
let history = [], models = [], persistent = true;

async function loadSprites() {
  if (spritesReady) return;
  if (spritesLoading) return spritesLoading;
  spritesLoading = (async () => {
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
    spritesReady = true;
  })().finally(() => { spritesLoading = null; });
  return spritesLoading;
}

async function request(path, body) {
  const options = {headers:{}};
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const result = await fetch(`/api/${path}`, options);
  if (!result.ok) {
    const text = await result.text().catch(() => "");
    let detail = text.trim();
    try {
      const payload = JSON.parse(text);
      if (typeof payload.detail === "string") detail = payload.detail;
      else if (Array.isArray(payload.detail)) {
        detail = payload.detail.map(item => item.msg || JSON.stringify(item)).join("; ");
      }
    } catch {
      // Plain-text server errors are already captured in detail.
    }
    const error = new Error(detail || `Request failed (${result.status})`);
    error.status = result.status;
    throw error;
  }
  return result.json();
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

function defaultStorageNotice() {
  return persistent
    ? ""
    : "Browser storage is unavailable. Rounds work for this visit but will not persist after refresh.";
}

function notifyStorage(text) {
  $("storageNotice").textContent = text;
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
  const recording = persistent ? "Recording · moves saved in this browser." : "Recording · browser storage unavailable; this visit only.";
  $("status").textContent = f.reason || (replay ? `Replay · step ${f.step} of ${round.step}` : recording);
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

function resetConsole() {
  pause();
  round = undefined;
  replay = false;
  localStorage.removeItem("huntRound");
  $("emptyMap").hidden = false;
  $("pad").hidden = true;
  $("playback").hidden = true;
  $("seekLabel").hidden = true;
  $("download").hidden = true;
  $("roundTitle").textContent = "Round information";
  $("stats").replaceChildren();
  $("status").textContent = "Choose a controller and start a round. Your moves are saved in this browser.";
  const ctx = $("board").getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 600, 600);
}

async function openRound(id, recorded) {
  pause();
  let saved = await storage.getRound(id);
  if (!saved) throw new Error("That round is not saved in this browser.");
  if (recorded) {
    const first = await storage.getFrame(id, 0);
    if (!first) throw new Error("The start of this recording is missing.");
    saved = {...saved, frame: first};
  } else if (!saved.frame) {
    saved = {...saved, frame: await storage.getFrame(id, saved.step)};
    if (!saved.frame) throw new Error("This round's current state is missing.");
  }
  round = saved;
  replay = recorded;
  if (!replay) localStorage.huntRound = id;
  render();
}

async function advance(action) {
  if (!round || round.frame.reason || (replay && round.frame.step >= round.step)) return;
  if (replay) {
    const frame = await storage.getFrame(round.id, round.frame.step + 1);
    if (!frame) throw new Error("The next recorded step is not available in this browser.");
    round = {...round, frame};
  } else {
    const result = await request("rounds/step", {
      level: round.level,
      mode: round.mode,
      total: round.total,
      action,
      state: round.state,
    });
    round = {
      ...round,
      step: result.frame.step,
      total: result.total,
      reason: result.reason,
      state: result.state,
      frame: result.frame,
    };
    try {
      await storage.saveStep(round, result.frame);
      notifyStorage(defaultStorageNotice());
    } catch (error) {
      notifyStorage(`This move is on screen, but it could not be saved: ${error.message}`);
    }
  }
  render();
  if (round.frame.reason && !replay) await refreshRecords().catch(() => {});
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
  if (!round || !replay) return;
  pause();
  const frame = await storage.getFrame(round.id, Number($("seek").value));
  if (!frame) throw new Error("That recorded step is not saved in this browser.");
  round = {...round, frame};
  render();
});
$("start").onclick = () => {
  pause();
  run(async () => {
    await loadSprites();
    const created = await request("rounds", {level:$("level").value, mode:$("mode").value});
    round = created;
    replay = false;
    try {
      await storage.saveRound(round, round.frame);
      notifyStorage(defaultStorageNotice());
    } catch (error) {
      notifyStorage(`Round started, but it could not be saved in this browser: ${error.message}`);
    }
    localStorage.huntRound = round.id;
    render();
    offset = 0;
    await refreshRecords();
  });
};
function manual(action) {
  if (round?.mode === "manual" && !replay && !round.frame.reason) run(() => advance(action));
}
document.querySelectorAll("[data-action]").forEach(b => b.onclick = () => manual(Number(b.dataset.action)));
document.addEventListener("keydown", event => {
  if (["INPUT","SELECT","TEXTAREA"].includes(event.target.tagName) || event.target.isContentEditable || event.metaKey || event.ctrlKey || event.altKey) return;
  const action = {arrowup:0,w:0,arrowdown:1,s:1,arrowleft:2,a:2,arrowright:3,d:3}[event.key.toLowerCase()];
  if (action !== undefined && round?.mode === "manual" && !replay && !round.frame.reason) {
    event.preventDefault();
    manual(action);
  }
});

async function refreshRecords() {
  let result = await storage.listRounds(offset, PAGE);
  if (!result.rows.length && offset > 0) {
    offset = Math.max(0, offset - PAGE);
    result = await storage.listRounds(offset, PAGE);
  }
  persistent = result.persistent;
  if (!persistent) notifyStorage(defaultStorageNotice());
  const records = $("records");
  records.replaceChildren();
  if (!result.rows.length) {
    records.textContent = "No rounds saved in this browser.";
  } else {
    for (const row of result.rows) {
      const line = document.createElement("div"), text = document.createElement("span");
      text.textContent = `${new Date(row.created).toLocaleString()} · ${row.level} · ${modes[row.mode]} · ${row.step} steps${row.reason ? ` · ${row.reason}` : ""}`;
      line.append(text);
      const addButton = (label, handler, extraClass = "") => {
        const button = document.createElement("button");
        button.textContent = label;
        if (extraClass) button.className = extraClass;
        button.onclick = handler;
        line.append(button);
      };
      for (const label of row.reason ? ["Replay"] : ["Replay", "Resume"]) {
        addButton(label, () => run(async () => {
          await openRound(row.id, label === "Replay");
          $("roundTitle").scrollIntoView({block:"center"});
        }));
      }
      addButton("Delete", () => run(async () => {
        await storage.deleteRound(row.id);
        if (round?.id === row.id) resetConsole();
        notifyStorage(defaultStorageNotice());
        await refreshRecords();
      }), "danger");
      records.append(line);
    }
  }
  $("older").disabled = offset + result.rows.length >= result.total;
  $("newer").disabled = offset === 0;
}

function downloadFile(content, type, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], {type}));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

$("refresh").onclick = () => run(refreshRecords);
$("older").onclick = () => run(async () => { offset += PAGE; await refreshRecords(); });
$("newer").onclick = () => run(async () => { offset = Math.max(0, offset - PAGE); await refreshRecords(); });
$("backup").onclick = () => run(async () => {
  const backup = await storage.exportBackup();
  if (!backup.rounds.length) {
    notifyStorage("No rounds to back up yet.");
    return;
  }
  const date = new Date().toISOString().slice(0, 10);
  downloadFile(JSON.stringify(backup, null, 2), "application/json", `treasure-hunt-backup-${date}.json`);
  notifyStorage(`Backed up ${backup.rounds.length} round(s) in this browser.${persistent ? "" : ` ${defaultStorageNotice()}`}`);
});
$("restore").onclick = () => $("restoreFile").click();
$("restoreFile").onchange = () => run(async () => {
  const file = $("restoreFile").files?.[0];
  if (!file) return;
  try {
    if (file.size > 50 * 1024 * 1024) throw new Error("Backup file is too large (maximum 50 MB).");
    let payload;
    try { payload = JSON.parse(await file.text()); }
    catch { throw new Error("That file is not valid JSON."); }
    const count = await storage.importBackup(payload);
    offset = 0;
    await refreshRecords();
    notifyStorage(`Restored ${count} round(s) from backup.${persistent ? "" : ` ${defaultStorageNotice()}`}`);
  } finally {
    $("restoreFile").value = "";
  }
});
$("download").onclick = () => run(async () => {
  if (!round) return;
  const frames = await storage.getFrames(round.id);
  if (!frames.length) throw new Error("No saved frames for this round.");
  const fields = ["step", "action", "position", "reward", "total", "score", "lives", "remaining", "hint", "reason"];
  const csvCell = value => {
    const text = value === null || value === undefined ? "" : String(value);
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  const lines = [["round_id", "level", "mode", ...fields]];
  for (const data of frames) {
    lines.push([round.id, round.level, round.mode, ...fields.map(key => {
      if (key === "position" && Array.isArray(data.position)) return `(${data.position.join(", ")})`;
      return data[key];
    })]);
  }
  const csv = lines.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  downloadFile(csv, "text/csv;charset=utf-8", `round-${round.id}.csv`);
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
  const values = rows.map(r => Number(r.avg_reward_100)).filter(Number.isFinite);
  ctx.clearRect(0,0,960,150);
  ctx.fillStyle = "#bef3e0";
  ctx.font = "14px system-ui";
  if (!values.length) {
    ctx.fillText("No training history available.", 12, 24);
    return;
  }
  const min = Math.min(...values), max = Math.max(...values);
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
async function loadModels() {
  try { models = await request("models"); }
  catch { models = []; }
  updateModes();
}

async function boot() {
  try { await loadSprites(); }
  catch { $("status").textContent = "Map images failed to load. Refresh the page and try again."; }
  const tasks = [
    refreshRecords().catch(error => notifyStorage(`Could not read saved rounds: ${error.message}`)),
    loadTraining().catch(error => { $("trainingStats").textContent = error.message; }),
    loadModels(),
  ];
  await Promise.allSettled(tasks);
  if (localStorage.huntRound) {
    try {
      if (!spritesReady) throw new Error("Map images are still unavailable.");
      await openRound(localStorage.huntRound, false);
    } catch {
      localStorage.removeItem("huntRound");
      $("status").textContent = "The previous round could not be reopened. Start a new round.";
    }
  }
}
boot();
