#this program combines all the videos into one dataset and labels them using a pretrained model

import os
import cv2
from ultralytics import YOLO

#setup
video_paths = [
    "data/mine/vid/2.mp4",
    "data/mine/vid/3.mp4",
    "data/mine/vid/4.mp4",
    "data/mine/vid/6.mp4",
]

output_dir = "data/mine/combined_dataset"
model = YOLO("yolo26x.pt")

VEHICLE_CLASSES = {2: 0, 7: 1}
CLASS_NAMES = {0: "car", 1: "truck"}

#output dirs
img_output_dir = os.path.join(output_dir, "images", "train")
lbl_output_dir = os.path.join(output_dir, "labels", "train")
os.makedirs(img_output_dir, exist_ok=True)
os.makedirs(lbl_output_dir, exist_ok=True)

global_frame_counter = 0

#load vids
total_videos = len(video_paths)
for v_idx, video_path in enumerate(video_paths):
    if not os.path.exists(video_path):
        print(f"Warning: Video path not found, skipping: {video_path}")
        continue
        
    print(f"\nProcessing video [{v_idx+1}/{total_videos}]: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = int(round(fps)) if fps > 0 else 30

    frame_idx = 0
  
    while cap.isOpened():
         success, frame = cap.read()
         if not success:
             break

         # Sample 1 frame per second
         if frame_idx % frame_interval == 0:
             results = model(frame, verbose=False)[0]
             annotation_lines = []
             
             for box in results.boxes:
                 cls_id = int(box.cls[0])
                 if cls_id in VEHICLE_CLASSES:
                     mapped_cls_id = VEHICLE_CLASSES[cls_id]
                     norm_box = box.xywhn[0].tolist()
                     x_c, y_c, w, h = norm_box
                     annotation_lines.append(f"{mapped_cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

             # Save frame and text file only if vehicles are present
             if annotation_lines:
                 filename = f"v{v_idx}_frame_{global_frame_counter:06d}"
                 
                 img_path = os.path.join(img_output_dir, f"{filename}.jpg")
                 cv2.imwrite(img_path, frame)
                 
                 lbl_path = os.path.join(lbl_output_dir, f"{filename}.txt")
                 with open(lbl_path, "w") as f:
                     f.writelines(annotation_lines)
                 
                 global_frame_counter += 1

         frame_idx += 1
            
    cap.release()

#write data.yaml
yaml_content = f"""path: {os.path.abspath(output_dir)}
train: images/train
val: images/train  # Point to a validation split directory if you created one

nc: {len(CLASS_NAMES)}
names: {list(CLASS_NAMES.values())}
"""

yaml_path = os.path.join(output_dir, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"\nDataset combination complete!")
print(f"Total auto-labeled frames extracted across all videos: {global_frame_counter}")
print(f"Dataset ready at: '{output_dir}/' with config '{yaml_path}'")