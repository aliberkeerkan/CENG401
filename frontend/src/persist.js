// The file of the image being edited, kept in this browser's IndexedDB.
//
// sessionStorage holds the session (image id, steps, chat) but cannot hold
// an image of several MB. When the tab reloads and the backend no longer has
// the image (it keeps uploads in memory and forgets them when it restarts),
// the file is uploaded again from here. Only the latest image is kept, and
// it never leaves the browser except through that upload. Every call fails
// quietly: without IndexedDB the app works as before.

const DB_NAME = "imagelab";
const STORE = "files";
const KEY = "original";

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run(mode, fn) {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = fn(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

/** Keep the file of the image just loaded (replaces the previous one). */
export async function keepOriginalFile(file) {
  try {
    await run("readwrite", (s) => s.put({ blob: file, name: file.name, type: file.type }, KEY));
  } catch { /* storage unavailable or full */ }
}

/** The kept file as a File, or null. */
export async function keptOriginalFile() {
  try {
    const v = await run("readonly", (s) => s.get(KEY));
    return v ? new File([v.blob], v.name, { type: v.type }) : null;
  } catch {
    return null;
  }
}
