"""curl-only: list via embeddedfolderview HTML, download via curl --socks5.
Uses concurrent folder listing for speed."""
import sys, os, re, time, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

NAME, FID = sys.argv[1], sys.argv[2]
OUT = f"/mnt/datasets/cuhksz/cp_result/{NAME}"
os.makedirs(OUT, exist_ok=True)

SOCKS = ["--socks5", "127.0.0.1:21080"]
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/98.0.4758.102 Safari/537.36"


def curl_fetch_folder(fid, retries=3):
    """Fetch embeddedfolderview HTML for a folder ID."""
    url = f"https://drive.google.com/embeddedfolderview?id={fid}"
    cmd = ["curl"] + SOCKS + ["-s", "--connect-timeout", "15",
           "--max-time", "30", "-A", UA, url]
    for attempt in range(retries):
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=35)
        except subprocess.TimeoutExpired:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return ""
        if r.returncode == 0 and r.stdout:
            return r.stdout.decode("utf-8", errors="replace")
        if attempt < retries - 1:
            time.sleep(2)
    return ""


def parse_folder_html(html):
    """Return list of (id, name, is_folder) from embeddedfolderview HTML."""
    entries = []
    for m in re.finditer(
        r'<a href="https://drive\.google\.com/file/d/([-\w]{25,})/view[^"]*"[^>]*>'
        r'.*?<div class="flip-entry-title">([^<]+)</div>',
        html, re.S
    ):
        entries.append((m.group(1), m.group(2).strip(), False))
    for m in re.finditer(
        r'<a href="https://drive\.google\.com/drive/folders/([-\w]{25,})"[^>]*>'
        r'.*?<div class="flip-entry-title">([^<]+)</div>',
        html, re.S
    ):
        entries.append((m.group(1), m.group(2).strip(), True))
    return entries


def list_all_files(root_fid):
    """BFS listing of all files using concurrent requests."""
    all_files = []
    queue = [(root_fid, "")]
    listed = 0

    while queue:
        batch = queue[:]
        queue = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(curl_fetch_folder, fid): (fid, prefix)
                for fid, prefix in batch
            }
            for fut in as_completed(futures):
                fid, prefix = futures[fut]
                html = fut.result()
                listed += 1
                if not html:
                    print(f"  [warn] empty response for {fid}", flush=True)
                    continue
                entries = parse_folder_html(html)
                for eid, ename, is_folder in entries:
                    rel = f"{prefix}/{ename}" if prefix else ename
                    if is_folder:
                        queue.append((eid, rel))
                    else:
                        all_files.append((eid, rel))
        print(f"  [list] {listed} folders scanned, {len(all_files)} files found, "
              f"{len(queue)} folders pending", flush=True)

    return all_files


# ---- Phase 1: List ----
print(f"[{NAME}] 列目录...", flush=True)
all_files = list_all_files(FID)
print(f"[{NAME}] 共 {len(all_files)} 个文件", flush=True)

if not all_files:
    print(f"[{NAME}] 目录为空，退出", flush=True)
    sys.exit(1)

# ---- Phase 2: Find missing ----
to_dl = []
for fid, rel in all_files:
    local = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if os.path.exists(local) and os.path.getsize(local) > 4096:
        with open(local, 'rb') as fh:
            if not fh.read(15).startswith(b'<!DOCTYPE'):
                continue
    to_dl.append((fid, rel, local))

print(f"[{NAME}] 需下载 {len(to_dl)}/{len(all_files)}", flush=True)
if not to_dl:
    print(f"[{NAME}] 已完整")
    sys.exit(0)

# ---- Phase 3: Download with curl ----
ok = fail = 0
for i, (fid, rel, local) in enumerate(to_dl):
    url = f"https://drive.google.com/uc?id={fid}&export=download"
    tmp = local + ".part"
    try:
        r = subprocess.run(
            ["curl"] + SOCKS + ["-sL", "-A", UA,
             "--connect-timeout", "30", "--max-time", "600",
             "-o", tmp, "-w", "%{size_download}", url],
            capture_output=True, text=True, timeout=610
        )
        size = int(r.stdout.strip() or 0)
    except Exception as e:
        print(f"  [err] {rel}: {e}", flush=True)
        size = 0

    if size > 4096:
        with open(tmp, 'rb') as fh:
            head = fh.read(15)
        if not head.startswith(b'<!DOCTYPE'):
            os.rename(tmp, local)
            ok += 1
        else:
            with open(tmp, 'rb') as fh:
                m = re.search(rb'confirm=([0-9A-Za-z_-]+)', fh.read())
            os.remove(tmp)
            if m:
                try:
                    r2 = subprocess.run(
                        ["curl"] + SOCKS + ["-sL", "-A", UA,
                         "--connect-timeout", "30", "--max-time", "600",
                         "-o", tmp, "-w", "%{size_download}",
                         f"{url}&confirm={m.group(1).decode()}"],
                        capture_output=True, text=True, timeout=610
                    )
                    s2 = int(r2.stdout.strip() or 0)
                    if s2 > 4096:
                        os.rename(tmp, local)
                        ok += 1
                    else:
                        if os.path.exists(tmp): os.remove(tmp)
                        fail += 1
                except Exception:
                    if os.path.exists(tmp): os.remove(tmp)
                    fail += 1
            else:
                fail += 1
    else:
        if os.path.exists(tmp): os.remove(tmp)
        fail += 1

    if (i + 1) % 50 == 0 or (i + 1) == len(to_dl):
        print(f"  [{NAME}] {i+1}/{len(to_dl)} ok={ok} fail={fail}", flush=True)
    time.sleep(0.05)

print(f"[{NAME}] 完成 ok={ok} fail={fail}", flush=True)
