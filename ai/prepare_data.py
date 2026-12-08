import os, shutil, glob, yaml, zipfile, requests

API_KEY = input("🔑 Paste your Roboflow API Key and press Enter: ").strip()
OUT_DIR = "ai/merged_dataset"
CLASSES = ["flood", "fire", "road_collapse", "falling_debris"]

def download_roboflow_zip(workspace, project, version, target_dir):
    api_url = f"https://api.roboflow.com/{workspace}/{project}/{version}/yolov8?api_key={API_KEY}"
    resp = requests.get(api_url, timeout=30).json()
    if "export" not in resp:
        raise RuntimeError(f"Roboflow API error: {resp}")
    zip_url = resp["export"]["link"]
    zip_path = f"{target_dir}.zip"
    print(f"⬇️ Downloading {project}...")
    with requests.get(zip_url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(target_dir)
    os.remove(zip_path)
    print(f"✅ Extracted {target_dir}")

download_roboflow_zip("school-9zcc8", "dataset-ttlhh", 1, "ai/dataset-1")
download_roboflow_zip("demo-bbgm3", "flood-detection-fdsm0-niwpm", 1, "ai/Flood-Detection-1")

DS1_MAP = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 7: 2, 8: 3, 9: 3, 10: 1, 11: 1, 12: 1}
DS2_MAP = {0: 0}

for split in ["train", "valid", "test"]:
    os.makedirs(f"{OUT_DIR}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/{split}/labels", exist_ok=True)

def process_dataset(src_dir, class_map, prefix):
    count = 0
    for split in ["train", "valid", "test"]:
        lbl_dir = f"{src_dir}/{split}/labels"
        img_dir = f"{src_dir}/{split}/images"
        if not os.path.exists(lbl_dir):
            continue
        for lbl_path in glob.glob(f"{lbl_dir}/*.txt"):
            new_lines = []
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and int(parts[0]) in class_map:
                        parts[0] = str(class_map[int(parts[0])])
                        new_lines.append(" ".join(parts))
            if not new_lines:
                continue
            base_name = os.path.splitext(os.path.basename(lbl_path))[0]
            img_matches = glob.glob(f"{img_dir}/{base_name}.*")
            if not img_matches:
                continue
            img_path = img_matches[0]
            ext = os.path.splitext(img_path)[1]
            new_base = f"{prefix}_{base_name}"
            shutil.copy(img_path, f"{OUT_DIR}/{split}/images/{new_base}{ext}")
            with open(f"{OUT_DIR}/{split}/labels/{new_base}.txt", "w") as out_f:
                out_f.write("\n".join(new_lines) + "\n")
            count += 1
    print(f"[✓] Processed {count} valid images from {src_dir}")

process_dataset("ai/dataset-1", DS1_MAP, "ds1")
process_dataset("ai/Flood-Detection-1", DS2_MAP, "ds2")

yaml_data = {
    "path": os.path.abspath(OUT_DIR),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(CLASSES),
    "names": CLASSES,
}
with open(f"{OUT_DIR}/data.yaml", "w") as f:
    yaml.dump(yaml_data, f, sort_keys=False)

print("🎉 Merged dataset ready at:", os.path.abspath(f"{OUT_DIR}/data.yaml"))
