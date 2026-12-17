// Rounds are stored in IndexedDB so the game needs no server-side database.
const DB_NAME = "treasure-hunt";
const DB_VERSION = 1;
const ROUNDS = "rounds";
const FRAMES = "frames";
const memory = { rounds: new Map(), frames: new Map() };
let memoryOnly = !globalThis.indexedDB;
let opening = null;

const clone = value => (typeof structuredClone === "function"
  ? structuredClone(value)
  : JSON.parse(JSON.stringify(value)));

function requestDone(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("Browser storage read failed."));
  });
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error || new Error("Browser storage write failed."));
    transaction.onabort = () => reject(transaction.error || new Error("Browser storage write was aborted; storage may be full."));
  });
}

async function openDB() {
  if (memoryOnly) return null;
  if (!opening) {
    opening = new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(ROUNDS)) {
          const rounds = db.createObjectStore(ROUNDS, { keyPath: "id" });
          rounds.createIndex("created", "created");
        }
        if (!db.objectStoreNames.contains(FRAMES)) {
          const frames = db.createObjectStore(FRAMES, { keyPath: ["roundId", "step"] });
          frames.createIndex("roundId", "roundId");
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error("Could not open browser storage."));
      request.onblocked = () => reject(new Error("Browser storage is blocked in another tab."));
    });
  }
  try {
    return await opening;
  } catch {
    // Private browsing or a storage-blocking policy: keep the UI usable for this visit.
    memoryOnly = true;
    opening = null;
    return null;
  }
}

const frameKey = (roundId, step) => `${roundId}:${step}`;

export function isPersistent() {
  return !memoryOnly;
}

async function putRoundAndFrame(round, frame) {
  const storedRound = clone({ ...round, frame });
  const storedFrame = clone({ roundId: round.id, step: frame.step, frame });
  memory.rounds.set(round.id, storedRound);
  memory.frames.set(frameKey(round.id, frame.step), storedFrame);

  const db = await openDB();
  if (!db) return;
  const tx = db.transaction([ROUNDS, FRAMES], "readwrite");
  tx.objectStore(ROUNDS).put(storedRound);
  tx.objectStore(FRAMES).put(storedFrame);
  await transactionDone(tx);
}

export async function saveRound(round, frame = round.frame) {
  await putRoundAndFrame(round, frame);
}

export async function saveStep(round, frame) {
  await putRoundAndFrame(round, frame);
}

export async function getRound(id) {
  const db = await openDB();
  if (!db) return memory.rounds.get(id) ? clone(memory.rounds.get(id)) : null;
  const row = await requestDone(db.transaction(ROUNDS).objectStore(ROUNDS).get(id));
  return row || (memory.rounds.get(id) ? clone(memory.rounds.get(id)) : null);
}

export async function getFrame(roundId, step) {
  const db = await openDB();
  if (!db) {
    const row = memory.frames.get(frameKey(roundId, step));
    return row ? clone(row.frame) : null;
  }
  const row = await requestDone(db.transaction(FRAMES).objectStore(FRAMES).get([roundId, step]));
  if (row) return row.frame;
  const fallback = memory.frames.get(frameKey(roundId, step));
  return fallback ? clone(fallback.frame) : null;
}

export async function getFrames(roundId) {
  const db = await openDB();
  if (!db) {
    return [...memory.frames.values()]
      .filter(row => row.roundId === roundId)
      .sort((a, b) => a.step - b.step)
      .map(row => clone(row.frame));
  }
  const rows = await requestDone(
    db.transaction(FRAMES).objectStore(FRAMES).index("roundId").getAll(IDBKeyRange.only(roundId))
  );
  return rows.sort((a, b) => a.step - b.step).map(row => row.frame);
}

export async function listRounds(offset = 0, limit = 30) {
  const db = await openDB();
  let all;
  if (!db) {
    all = [...memory.rounds.values()].map(clone);
  } else {
    all = await requestDone(db.transaction(ROUNDS).objectStore(ROUNDS).getAll());
  }
  all.sort((a, b) => String(b.created).localeCompare(String(a.created)));
  const rows = all.slice(offset, offset + limit).map(row => ({
    id: row.id,
    level: row.level,
    mode: row.mode,
    created: row.created,
    step: row.step,
    total: row.total,
    reason: row.reason || "",
  }));
  return { rows, total: all.length, persistent: isPersistent() };
}

export async function deleteRound(id) {
  memory.rounds.delete(id);
  for (const key of [...memory.frames.keys()]) {
    if (key.startsWith(`${id}:`)) memory.frames.delete(key);
  }

  const db = await openDB();
  if (!db) return;
  const tx = db.transaction([ROUNDS, FRAMES], "readwrite");
  tx.objectStore(ROUNDS).delete(id);
  const index = tx.objectStore(FRAMES).index("roundId");
  const cursorRequest = index.openKeyCursor(IDBKeyRange.only(id));
  cursorRequest.onsuccess = () => {
    const cursor = cursorRequest.result;
    if (!cursor) return;
    tx.objectStore(FRAMES).delete(cursor.primaryKey);
    cursor.continue();
  };
  await transactionDone(tx);
}

export async function exportBackup() {
  const db = await openDB();
  let allRounds;
  if (!db) {
    allRounds = [...memory.rounds.values()].map(clone);
  } else {
    allRounds = await requestDone(db.transaction(ROUNDS).objectStore(ROUNDS).getAll());
  }
  const rounds = [];
  for (const round of allRounds) {
    const frames = await getFrames(round.id);
    rounds.push({ ...round, frames });
  }
  rounds.sort((a, b) => String(a.created).localeCompare(String(b.created)));
  return {
    format: "treasure-hunt-backup",
    version: 1,
    exportedAt: new Date().toISOString(),
    rounds,
  };
}

export async function importBackup(payload) {
  if (!payload || payload.format !== "treasure-hunt-backup" || !Array.isArray(payload.rounds)) {
    throw new Error("Not a Treasure Hunt backup file.");
  }
  const valid = [];
  for (const round of payload.rounds) {
    if (!round || typeof round.id !== "string" || !round.state ||
        !["easy", "medium", "hard"].includes(round.level) ||
        !["manual", "guide", "dqn"].includes(round.mode) ||
        !Array.isArray(round.frames)) {
      throw new Error("The backup contains an invalid round.");
    }
    const frames = round.frames
      .filter(frame => frame && Number.isInteger(frame.step) && Array.isArray(frame.board))
      .sort((a, b) => a.step - b.step);
    if (!frames.length || frames[0].step !== 0) {
      throw new Error("The backup contains a round without a starting frame.");
    }
    valid.push({ round, frames });
  }

  for (const { round, frames } of valid) {
    const storedRound = { ...round };
    delete storedRound.frames;
    storedRound.frame = frames.find(frame => frame.step === round.step) || frames[frames.length - 1];
    const db = await openDB();
    if (!db) {
      memory.rounds.set(round.id, clone(storedRound));
      for (const frame of frames) {
        memory.frames.set(frameKey(round.id, frame.step), clone({ roundId: round.id, step: frame.step, frame }));
      }
      continue;
    }
    const tx = db.transaction([ROUNDS, FRAMES], "readwrite");
    tx.objectStore(ROUNDS).put(storedRound);
    for (const frame of frames) {
      tx.objectStore(FRAMES).put({ roundId: round.id, step: frame.step, frame });
    }
    await transactionDone(tx);
  }
  return valid.length;
}
