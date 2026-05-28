"""Download CUHK_UPPER with gdown list + wget download."""
import sys, os, re, subprocess
sys.path.insert(0, "/home/qinghe/miniconda3/lib/python3.10/site-packages")
import gdown

FID = "1pxAl9yO0hAZXozS3WdHNZy0KfuabuAgu"
OUT = "/mnt/datasets/cuhksz/cp_result/CUHK_UPPER"
os.makedirs(OUT, exist_ok=True)

url = f"https://drive.google.com/drive/folders/{FID}"
print(f"列 CUHK_UPPER 目录...")
files = gdown.download_folder(url, output="/tmp/cuhk_upper_tmp", quiet=True, skip_download=True)

print(f"找到 {len(files)} 个条目")

success = fail = skip = 0
for item in files:
    fid = item.id
    # path 是 Google Drive 中的相对路径，去掉前缀 CUHK_UPPER/
    rel = item.path
    if rel.startswith("CUHK_UPPER/"):
        rel = rel[len("CUHK_UPPER/"):]

    local = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(local), exist_ok=True)

    if os.path.exists(local) and os.path.getsize(local) > 0:
        skip += 1
        if skip % 200 == 0:
            print(f"  skip={skip}...")
        continue

    durl = f"https://drive.google.com/uc?id={fid}&confirm=t"
    rc = subprocess.run(
        ["wget", "-q", "--show-progress", "--timeout=120", "--tries=2",
         "-O", local, durl],
        timeout=300
    ).returncode
    if rc == 0 and os.path.exists(local) and os.path.getsize(local) > 0:
        success += 1
    else:
        fail += 1
        print(f"  FAIL: {os.path.basename(rel)}")
        if os.path.exists(local):
            os.remove(local)

    if (success + fail) % 50 == 0:
        print(f"  [{success+fail}/{len(files)}] ok={success} fail={fail} skip={skip}")

print(f"\nCUHK_UPPER 完成: ok={success} fail={fail} skip={skip}")
