"""Download region files using requests with browser User-Agent."""
import sys, os, re
sys.path.insert(0, "/home/qinghe/miniconda3/lib/python3.10/site-packages")
import gdown, requests, time

NAME = sys.argv[1]
FID = sys.argv[2]
OUT = f"/mnt/datasets/cuhksz/cp_result/{NAME}"
os.makedirs(OUT, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
})

print(f"[{NAME}] 列目录...")
files = gdown.download_folder(
    f"https://drive.google.com/drive/folders/{FID}",
    output="/tmp/gdrive_tmp", quiet=True, skip_download=True
)
total = len(files)
print(f"[{NAME}] {total} 个条目")

ok = fail = skip = 0

for i, item in enumerate(files):
    fid = item.id
    rel = item.path
    if rel.startswith(f"{NAME}/"):
        rel = rel[len(f"{NAME}/"):]
    local = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(local), exist_ok=True)

    # Check if valid file exists
    if os.path.exists(local) and os.path.getsize(local) > 100:
        with open(local, 'rb') as fh:
            head = fh.read(15)
        if not head.startswith(b'<!DOCTYPE'):
            skip += 1
            if skip % 500 == 0:
                print(f"  skip={skip}...")
            continue

    # Download with browser UA
    try:
        url = f"https://drive.google.com/uc?id={fid}&export=download"
        r = session.get(url, allow_redirects=True, timeout=60)
        
        if b'<!DOCTYPE' not in r.content[:50] and len(r.content) > 100:
            with open(local, 'wb') as fh:
                fh.write(r.content)
            ok += 1
        else:
            # Try confirm token
            m = re.search(rb'confirm=([0-9A-Za-z_-]+)', r.content)
            if m:
                token = m.group(1).decode()
                url2 = f"https://drive.google.com/uc?id={fid}&export=download&confirm={token}"
                r2 = session.get(url2, allow_redirects=True, timeout=120)
                if b'<!DOCTYPE' not in r2.content[:50] and len(r2.content) > 100:
                    with open(local, 'wb') as fh:
                        fh.write(r2.content)
                    ok += 1
                else:
                    fail += 1
                    print(f"  FAIL: {os.path.basename(rel)} (HTML after confirm)")
            else:
                fail += 1
                print(f"  FAIL: {os.path.basename(rel)} (no confirm token)")
        time.sleep(0.3)
    except Exception as e:
        fail += 1
        print(f"  FAIL: {os.path.basename(rel)} - {e}")

    if (ok + fail) % 100 == 0:
        print(f"  [{NAME}] {i+1}/{total} ok={ok} fail={fail} skip={skip}")

print(f"[{NAME}] 完成: ok={ok} fail={fail} skip={skip} total={total}")
