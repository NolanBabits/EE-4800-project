#this program is used to update labels in the dataset

import os
import cv2
import glob

#setup
images_dir = "data/mine/combined_dataset/images/train"
labels_dir = "data/mine/combined_dataset/labels/train"

CLASS_NAMES = {0: "car", 1: "truck"}

CLASS_COLORS = {
    0: (0, 255, 0),    # Car: Green
    1: (255, 0, 0),    # Truck: Blue
}

current_class_id = 0
boxes = []
drawing = False
start_pt = (0, 0)
curr_pt = (0, 0)
modified = False

#load boxes from .txt file
def load_boxes(label_path, img_w, img_h):
    """Load YOLO normalized boxes and convert to pixel coordinates."""
    loaded = []
    if not os.path.exists(label_path):
        return loaded

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            x_c, y_c, w_box, h_box = map(float, parts[1:5])

            xmin = int((x_c - w_box / 2.0) * img_w)
            ymin = int((y_c - h_box / 2.0) * img_h)
            xmax = int((x_c + w_box / 2.0) * img_w)
            ymax = int((y_c + h_box / 2.0) * img_h)

            loaded.append({
                "cls": cls_id,
                "xmin": max(0, min(img_w - 1, xmin)),
                "ymin": max(0, min(img_h - 1, ymin)),
                "xmax": max(0, min(img_w - 1, xmax)),
                "ymax": max(0, min(img_h - 1, ymax)),
            })
    return loaded

#write boxes to .txt file
def save_boxes(label_path, box_list, img_w, img_h):
    """Convert pixel boxes back to YOLO format and write to .txt file."""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    lines = []
    for b in box_list:
        xmin = max(0, min(img_w, b["xmin"]))
        ymin = max(0, min(img_h, b["ymin"]))
        xmax = max(0, min(img_w, b["xmax"]))
        ymax = max(0, min(img_h, b["ymax"]))

        w_px = xmax - xmin
        h_px = ymax - ymin
        if w_px <= 2 or h_px <= 2:
            continue

        x_c = ((xmin + xmax) / 2.0) / img_w
        y_c = ((ymin + ymax) / 2.0) / img_h
        w_norm = w_px / img_w
        h_norm = h_px / img_h

        lines.append(f"{b['cls']} {x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    with open(label_path, "w") as f:
        f.writelines(lines)

#find if a point is inside a box
def point_in_box(x, y, box):
    return box["xmin"] <= x <= box["xmax"] and box["ymin"] <= y <= box["ymax"]

#read mouse clicks to draw boxes
def mouse_callback(event, x, y, flags, param):
    global drawing, start_pt, curr_pt, boxes, modified, current_class_id

    #left click to start drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y)
        curr_pt = (x, y)

    #dragging to draw box
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        curr_pt = (x, y)

    #release left click to finish box
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        curr_pt = (x, y)
        xmin, xmax = sorted([start_pt[0], curr_pt[0]])
        ymin, ymax = sorted([start_pt[1], curr_pt[1]])

        if (xmax - xmin) > 5 and (ymax - ymin) > 5:
            boxes.append({
                "cls": current_class_id,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            })
            modified = True

    #right click to delete box
    elif event == cv2.EVENT_RBUTTONDOWN:
        matching = [b for b in boxes if point_in_box(x, y, b)]
        if matching:
            smallest = min(matching, key=lambda b: (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"]))
            boxes.remove(smallest)
            modified = True

#render the frame with boxes and HUD
def render_frame(base_img, box_list, active_cls, is_modified, filename, idx, total):
    canvas = base_img.copy()
    #draw existing boxes
    for b in box_list:
        cls_id = b["cls"]
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        label = CLASS_NAMES.get(cls_id, f"class_{cls_id}")

        cv2.rectangle(canvas, (b["xmin"], b["ymin"]), (b["xmax"], b["ymax"]), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top_y = max(0, b["ymin"] - th - 6)
        cv2.rectangle(canvas, (b["xmin"], top_y), (b["xmin"] + tw + 4, b["ymin"]), color, -1)
        cv2.putText(canvas, label, (b["xmin"] + 2, b["ymin"] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    #preview box while dragging
    if drawing:
        color = CLASS_COLORS.get(active_cls, (255, 255, 255))
        cv2.rectangle(canvas, start_pt, curr_pt, color, 2)

    #status bar at top
    status = "UNSAVED*" if is_modified else "SAVED"
    active_name = CLASS_NAMES.get(active_cls, str(active_cls))
    hud = f"[{idx + 1}/{total}] {filename} | Class: {active_cls}:{active_name} | {status}"
    cv2.putText(canvas, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    controls = "Left-Drag: Add | Right-Click: Delete | 1-4: Class | S: Save | N/P: Next/Prev | Q: Quit"
    cv2.putText(canvas, controls, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def main():
    #setup
    global current_class_id, boxes, modified

    #load images
    image_files = []
    image_files.extend(glob.glob(os.path.join(images_dir, "*.jpg")))
    image_files.sort()

    #make window and look at mouse
    window_name = "Dataset Editor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    #loop through images
    idx = 0
    while 0 <= idx < len(image_files):

        #load image and labels
        img_path = image_files[idx]
        img = cv2.imread(img_path)
        if img is None:
            idx += 1
            continue

        h, w, _ = img.shape
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, f"{base_name}.txt")

        boxes = load_boxes(label_path, w, h)
        modified = False

        while True:
            # Render frame and display it
            frame_vis = render_frame(img, boxes, current_class_id, modified, base_name, idx, len(image_files))
            cv2.imshow(window_name, frame_vis)
            key = cv2.waitKey(20) & 0xFF

            #1 for car, 2 for truck
            if key == ord("1"):
                current_class_id = 0
            elif key == ord("2"):
                current_class_id = 1

            #undo last box
            elif key == ord("z") and boxes:
                boxes.pop()
                modified = True

            #reset current frame from disk
            elif key == ord("r"):
                boxes = load_boxes(label_path, w, h)
                modified = False

            #save current frame
            elif key == ord("s"):
                save_boxes(label_path, boxes, w, h)
                modified = False
                print(f"Saved: {label_path}")

            #next image
            elif key in (ord("n"), ord("d"), 83):
                if modified:
                    save_boxes(label_path, boxes, w, h)
                    modified = False
                idx += 1
                break

            #previous image
            elif key in (ord("p"), ord("a"), 81):
                if modified:
                    save_boxes(label_path, boxes, w, h)
                    modified = False
                idx = max(0, idx - 1)
                break

            #quit
            elif key == ord("q"):
                if modified:
                    save_boxes(label_path, boxes, w, h)
                    modified = False
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("Finished reviewing all images.")


if __name__ == "__main__":
    main()