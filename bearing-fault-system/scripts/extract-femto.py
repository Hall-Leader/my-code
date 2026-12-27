"""解压 PRONOSTIA(FEMTO) 三层嵌套 zip —— 后台运行。

层级：
  data/raw/femto-bearing.zip                                  (1103 MB, NASA 原件, 已解)
    └ 10. FEMTO Bearing/FEMTOBearingDataSet.zip               (1156 MB)
        ├ Training_set.zip   (140 MB)
        ├ Validation_Set.zip (317 MB)
        └ Test_set.zip       (706 MB)
三层解完才是 Bearing1_1/acc_00001.csv 这样的真实文件。
"""
import os
import time
import zipfile

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
L1_DIR = os.path.join(BASE, "10. FEMTO Bearing")
L2_ZIP = os.path.join(L1_DIR, "FEMTOBearingDataSet.zip")
OUT = os.path.join(BASE, "pronostia")


def extract(zip_path, dest, label):
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(dest)
    print(f"[{label}] {os.path.basename(zip_path)}: {len(names)} entries -> {dest}  ({time.time() - t0:.1f}s)", flush=True)


os.makedirs(OUT, exist_ok=True)

print("[L2] extracting FEMTOBearingDataSet.zip ...", flush=True)
extract(L2_ZIP, L1_DIR, "L2")

for name in ("Training_set.zip", "Validation_Set.zip", "Test_set.zip"):
    p = os.path.join(L1_DIR, name)
    if os.path.exists(p):
        print(f"[L3] extracting {name} ...", flush=True)
        extract(p, OUT, "L3")
    else:
        print(f"[L3] MISSING {p}", flush=True)

print("=== final structure (depth<=1) ===", flush=True)
n_files = 0
n_bytes = 0
for dirpath, dirnames, filenames in os.walk(OUT):
    rel = os.path.relpath(dirpath, OUT)
    if rel.count(os.sep) <= 1:
        print(f"  {rel}: {len(dirnames)} dirs, {len(filenames)} files", flush=True)
    for f in filenames:
        n_files += 1
        try:
            n_bytes += os.path.getsize(os.path.join(dirpath, f))
        except OSError:
            pass
print(f"total: {n_files} files, {n_bytes / 1048576:.1f} MB", flush=True)

# 抽样第一个轴承目录看文件命名与首行
sample_dir = None
for dirpath, dirnames, filenames in os.walk(OUT):
    if filenames and dirpath.endswith(("Bearing1_1", "Bearing1_2")):
        sample_dir = dirpath
        break
if sample_dir:
    files = sorted(os.listdir(sample_dir))
    print(f"=== sample {sample_dir}: {len(files)} files ===", flush=True)
    print("  first:", files[:4], flush=True)
    print("  last :", files[-2:], flush=True)
    with open(os.path.join(sample_dir, files[0])) as fh:
        head = [fh.readline().strip() for _ in range(3)]
    print("  head:", head, flush=True)
print("DONE", flush=True)
