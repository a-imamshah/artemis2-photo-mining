"""Download Artemis II crew-camera browse images (PNG) + labels and keep 512 px thumbnails.

Runs on Kaggle (Settings -> Internet: On); this is the code that produced data/raw/.
The file list comes from the collection's own inventory (collection_browse_inventory.csv);
each product's flight-day folder is found by trying fd06 first (82% of files), then the others.
Full-size PNGs (~43 GB in total) are never stored: each is resized in memory.
Resumable: re-run after a timeout and finished files are skipped.

Output (/kaggle/working/artemis2): thumbs/fdXX/*.jpg, labels/fdXX/*.xml, manifest.csv
"""
import csv, io, json, re, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

# ---------------- config ----------------
BASE = "https://d1ejlg980osaur.cloudfront.net/archive/artemis/artemis2/artemis2_crew_camera/browse/"
# fd06 (flyby day) holds ~82% of files, so try it first, then by folder size
FD_ORDER = ["fd06", "fd02", "fd05", "fd04", "fd01", "fd03", "fd07", "fd08"]
OUT_DIR = Path("/kaggle/working/artemis2")
THUMB_SIZE = 512
JPEG_QUALITY = 95
WORKERS = 8
LIMIT = None            # set e.g. 20 for a quick test
TIMEOUT, RETRIES = 120, 4

Image.MAX_IMAGE_PIXELS = None
session = requests.Session()
session.headers["User-Agent"] = "artemis2-photo-mining (academic research)"
lock = threading.Lock()

def fetch(url, missing_ok=False):
    """GET with retries. With missing_ok, returns None for 403/404 (file not in that folder)."""
    for attempt in range(RETRIES):
        try:
            r = session.get(url, timeout=TIMEOUT)
            if missing_ok and r.status_code in (403, 404):
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == RETRIES - 1:
                raise
            time.sleep(3 * 2 ** attempt)

def read_inventory():
    """Product names from collection_browse_inventory.csv, tolerant of format details."""
    text = fetch(BASE + "collection_browse_inventory.csv").decode("utf-8", "replace")
    lines = text.splitlines()
    print(f"Inventory file: {len(lines)} lines. First 3:")
    for l in lines[:3]:
        print("   ", l[:200])
    stems = []
    for line in lines:
        m = re.search(r"(art002e\d{6})_(nk[dz]\d{4})", line, re.I)
        if not m:
            continue
        v = re.search(r"::(\d+)", line)
        ver = f"v{int(v.group(1)):02d}" if v else "v01"
        stems.append(f"{m.group(1).lower()}_{m.group(2).lower()}_prc_{ver}")
    return sorted(set(stems))

def process(stem):
    nasa_id, camera = stem.split("_")[:2]
    row = dict(nasa_id=nasa_id, camera=camera, version=stem.split("_")[-1], flight_day="",
               png_url="", xml_url="", thumb="", label="",
               orig_w="", orig_h="", orig_bytes="", status="ok")
    done = list(OUT_DIR.glob(f"thumbs/fd*/{nasa_id}_{camera}.jpg"))
    if done:
        fd = done[0].parent.name
        row.update(flight_day=fd, png_url=f"{BASE}{fd}/{stem}.png", xml_url=f"{BASE}{fd}/{stem}.xml",
                   thumb=f"thumbs/{fd}/{nasa_id}_{camera}.jpg", label=f"labels/{fd}/{stem}.xml",
                   status="skipped")
        return row
    try:
        for fd in FD_ORDER:
            xml = fetch(f"{BASE}{fd}/{stem}.xml", missing_ok=True)
            if xml is not None:
                break
        else:
            row["status"] = "error: not found in any fd folder"
            return row
        thumb = OUT_DIR / "thumbs" / fd / f"{nasa_id}_{camera}.jpg"
        label = OUT_DIR / "labels" / fd / f"{stem}.xml"
        row.update(flight_day=fd, png_url=f"{BASE}{fd}/{stem}.png", xml_url=f"{BASE}{fd}/{stem}.xml",
                   thumb=str(thumb.relative_to(OUT_DIR)), label=str(label.relative_to(OUT_DIR)))
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_bytes(xml)
        data = fetch(row["png_url"])
        with Image.open(io.BytesIO(data)) as im:
            row.update(orig_w=im.width, orig_h=im.height, orig_bytes=len(data))
            im = im.convert("RGB")
            im.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
            thumb.parent.mkdir(parents=True, exist_ok=True)
            tmp = thumb.with_suffix(".tmp")
            im.save(tmp, "JPEG", quality=JPEG_QUALITY)
            tmp.rename(thumb)
    except Exception as e:
        row["status"] = f"error: {type(e).__name__}: {e}"[:300]
    return row

# ---------------- run ----------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
stems = read_inventory()
print(f"Inventory: {len(stems)} browse products (expected 10329)")
print("Example:", stems[:3])
assert stems, "No products parsed - check the inventory lines printed above."
if LIMIT:
    stems = stems[:LIMIT]

log_path = OUT_DIR / "download_log.jsonl"
start = time.time()
with ThreadPoolExecutor(WORKERS) as pool, open(log_path, "a") as log:
    futures = [pool.submit(process, s) for s in stems]
    for i, f in enumerate(as_completed(futures), 1):
        row = f.result()
        with lock:
            log.write(json.dumps(row) + "\n")
        if row["status"].startswith("error"):
            print("ERR", row["nasa_id"], row["status"])
        if i % 100 == 0 or i == len(stems):
            rate = i / (time.time() - start)
            print(f"{i}/{len(stems)}  {rate:.2f} img/s  ~{(len(stems)-i)/rate/60:.0f} min left")

rows = {}
for line in log_path.read_text().splitlines():
    r = json.loads(line)
    key = (r["nasa_id"], r["camera"])
    if key in rows and (r["status"].startswith("error") or r["status"] == "skipped"):
        continue
    rows[key] = r
if rows:
    with open(OUT_DIR / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(rows.values())).keys()))
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["flight_day"], r["nasa_id"])))
n_err = sum(r["status"].startswith("error") for r in rows.values())
print(f"Done: {len(rows)} images, {n_err} errors (re-run this cell to retry).")
