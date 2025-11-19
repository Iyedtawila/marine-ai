import json
import os
from tqdm import tqdm

def load_coco_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def convert_bbox_coco_to_yolo(bbox, img_width, img_height):
    x, y, w, h = bbox
    x_center = (x + w / 2) / img_width
    y_center = (y + h / 2) / img_height
    w /= img_width
    h /= img_height
    return x_center, y_center, w, h

def convert_split(split_name):
    ann_path = f"dataset/annotations/instances_{split_name}.json"
    coco = load_coco_json(ann_path)

    # Extract category mapping
    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

    print("\n📌 Categories found in dataset:")
    for cid, cname in categories.items():
        print(f"  {cid}: {cname}")

    # Create YOLO label folder
    os.makedirs(f"dataset/labels/{split_name}", exist_ok=True)

    # Map image ID → file info
    img_map = {img["id"]: img for img in coco["images"]}

    # Prepare label files
    labels = {}

    for ann in tqdm(coco["annotations"], desc=f"Converting {split_name} annotations"):
        img_id = ann["image_id"]
        bbox = ann["bbox"]
        cat_id = ann["category_id"]

        img_info = img_map[img_id]
        width, height = img_info["width"], img_info["height"]
        file_name = img_info["file_name"]

        yolo_bbox = convert_bbox_coco_to_yolo(bbox, width, height)

        label_path = f"dataset/labels/{split_name}/{file_name.replace('.png', '.txt').replace('.jpg','.txt')}"

        if label_path not in labels:
            labels[label_path] = []

        labels[label_path].append(f"{cat_id} " + " ".join(f"{x:.6f}" for x in yolo_bbox))

    # Save YOLO label files
    for path, lines in labels.items():
        with open(path, "w") as f:
            f.write("\n".join(lines))

    print(f"\n✔ Done converting {split_name} split!")

if __name__ == "__main__":
    convert_split("train")
    convert_split("val")
    print("\n🎉 Conversion complete!")
