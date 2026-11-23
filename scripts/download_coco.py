"""Downloads and extracts COCO val2017 into data/coco_val2017/val2017."""
import os, sys, time, urllib.request, zipfile

DEST_DIR = "data/coco_val2017/val2017"
ZIP_PATH = "data/val2017.zip"
URL = "http://images.cocodataset.org/zips/val2017.zip"

def main():
    if os.path.isdir(DEST_DIR) and len(os.listdir(DEST_DIR)) >= 5000:
        print(f"[OK] COCO val2017 already ready with {len(os.listdir(DEST_DIR))} images.")
        return

    os.makedirs("data", exist_ok=True)
    os.makedirs("data/coco_val2017", exist_ok=True)

    print(f"Downloading COCO val2017 (~815 MB) from {URL}...")
    t0 = time.time()
    last_print = t0

    def report_hook(count, block_size, total_size):
        nonlocal last_print
        now = time.time()
        if now - last_print >= 5.0 or count * block_size >= total_size:
            downloaded_mb = count * block_size / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            pct = 100.0 * downloaded_mb / total_mb if total_size > 0 else 0
            speed = downloaded_mb / max(now - t0, 0.1)
            print(f"Downloaded {downloaded_mb:.1f}/{total_mb:.1f} MB ({pct:.1f}%) at {speed:.2f} MB/s", flush=True)
            last_print = now

    urllib.request.urlretrieve(URL, ZIP_PATH, reporthook=report_hook)
    print(f"Download complete in {time.time()-t0:.1f}s. Extracting to data/coco_val2017...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall("data/coco_val2017")
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    n = len(os.listdir(DEST_DIR)) if os.path.isdir(DEST_DIR) else 0
    print(f"[OK] Extraction complete! {n} images ready in {DEST_DIR}.", flush=True)

if __name__ == "__main__":
    main()
