#this program splits the created dataset into train, val, and test sets and makes data.yaml file for the model

import os
import random
import shutil

#setup
source_images_dir = "data/mine/combined_dataset/images/train"
source_labels_dir = "data/mine/combined_dataset/labels/train"
output_dir = "data/mine/split_dataset"

TRAIN_RATIO = 0.75
VAL_RATIO = 0.15

CLASS_NAMES = ["car", "truck"]
random.seed(57)

#get images
image_files = sorted(
    f for f in os.listdir(source_images_dir)
    if f.lower().endswith(".jpg")
)

#and labels
pairs = []
missing_labels = 0
for img_name in image_files:
    stem = os.path.splitext(img_name)[0]
    lbl_name = f"{stem}.txt"
    img_path = os.path.join(source_images_dir, img_name)
    lbl_path = os.path.join(source_labels_dir, lbl_name)

    if os.path.exists(lbl_path):
        pairs.append((img_path, lbl_path, img_name, lbl_name))
    else:
        missing_labels += 1

assert len(pairs) > 0, f"No valid image/label pairs found in {source_images_dir}"

#shuffle
random.shuffle(pairs)

#split
total = len(pairs)
train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

splits = {
    "train": pairs[:train_end],
    "val": pairs[train_end:val_end],
    "test": pairs[val_end:],
}

for split_name, split_items in splits.items():
    img_dst_dir = os.path.join(output_dir, "images", split_name)
    lbl_dst_dir = os.path.join(output_dir, "labels", split_name)
    os.makedirs(img_dst_dir, exist_ok=True)
    os.makedirs(lbl_dst_dir, exist_ok=True)

    for img_src, lbl_src, img_name, lbl_name in split_items:
        shutil.move(img_src, os.path.join(img_dst_dir, img_name))
        shutil.move(lbl_src, os.path.join(lbl_dst_dir, lbl_name))

#make data.yaml for the model
yaml_content = f"""path: {os.path.abspath(output_dir)}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""

yaml_path = os.path.join(output_dir, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

#print summary
print(f"Total paired samples: {total} (skipped {missing_labels} images without labels)")
print(f"Train (~75%): {len(splits['train'])}")
print(f"Val   (~15%): {len(splits['val'])}")
print(f"Test  (~10%): {len(splits['test'])}")
