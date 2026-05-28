"""Fix remaining HTML-polluted files by deleting and redownloading with gdown."""
import sys, os, subprocess, time

NAME = sys.argv[1]
FID = sys.argv[2]
OUT = f"/mnt/datasets/cuhksz/cp_result/{NAME}"

# List polluted files
polluted = []
for root, dirs, files in os.walk(OUT):
    for f in files:
        fp = os.path.join(root, f)
        sz = os.path.getsize(fp)
        if sz < 10240 and sz > 50:  # 50B-10KB suspicious
            with open(fp, 'rb') as fh:
                if fh.read(15).startswith(b'<!DOCTYPE'):
                    polluted.append(fp)

print(f"[{NAME}] 污染文件: {len(polluted)}")
if not polluted:
    print("无需修复")
    sys.exit(0)

# Use gdown to list files and map by name
sys.path.insert(0, "/home/qinghe/miniconda3/lib/python3.10/site-packages")
import gdown

files = gdown.download_folder(
    f"https://drive.google.com/drive/folders/{FID}",
    output="/tmp/gdrive_tmp", quiet=True, skip_download=True
)

# Build path -> id map
id_map = {}
for item in files:
    rel = item.path
    if rel.startswith(f"{NAME}/"):
        rel = rel[len(f"{NAME}/"):]
    id_map[rel] = item.id

ok = 0
fail = 0
for fp in polluted:
    rel = os.path.relpath(fp, OUT)
    if rel not in id_map:
        print(f"  SKIP(no id): {rel}")
        continue
    
    # Delete old polluted file
    os.remove(fp)
    
    # Try gdown with retries
    for attempt in range(3):
        try:
            gdown.download(id=id_map[rel], output=fp, quiet=True)
            if os.path.exists(fp) and os.path.getsize(fp) > 1024:
                with open(fp, 'rb') as fh:
                    if not fh.read(15).startswith(b'<!DOCTYPE'):
                        ok += 1
                        print(f"  OK: {os.path.basename(rel)}")
                        break
            time.sleep(2)
        except Exception as e:
            if attempt == 2:
                fail += 1
                print(f"  FAIL: {os.path.basename(rel)} - {e}")
            time.sleep(5)

print(f"[{NAME}] 完成: ok={ok} fail={fail}")
