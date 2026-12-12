#this program counts vechicles in a video/stream 

import time
import cv2
from ultralytics import solutions

#setup
cap = cv2.VideoCapture("data/mine/vid/5.MP4")
assert cap.isOpened(), "Error reading video file. Check path."

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

region_points = [(20, 600), (1260, 600), (1260, 360), (20, 360)]

counter = solutions.ObjectCounter(
    show=True,  #show video (with preformace hit)
    region=region_points,
    model="runs/detect/train-9/weights/best.pt", #location of the trained model
    classes=[0, 1],
    line_width=2,
    device=0,
)

START_COUNT_FRAME = 5
total_latency = 0.0
measured_frame_count = 0
current_frame = 0
last_results = None

#while there is another frame
while cap.isOpened():

    success, im0 = cap.read()
    if not success:
        print("Video processing completed or stream ended.")
        break

    #timer start
    current_frame += 1
    should_count = current_frame >= START_COUNT_FRAME

    if should_count:
        start_time = time.perf_counter()

    #process frame
    results = counter(im0)
    
    #timer end
    if should_count:
        elapsed = time.perf_counter() - start_time
        total_latency += elapsed
        measured_frame_count += 1

    processed_frame = results.plot_im if hasattr(results, "plot_im") else im0

    #q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#get counts
classwise_count = getattr(last_results, "classwise_count", getattr(counter, "classwise_count", {}))

#cleanup
cap.release()
cv2.destroyAllWindows()

#print results
avg_latency_ms = (total_latency / measured_frame_count) * 1000
effective_fps = measured_frame_count / total_latency
print(f"Frames measured (from frame {START_COUNT_FRAME}): {measured_frame_count}")
print(f"Average latency per frame: {avg_latency_ms:.2f} ms ({effective_fps:.2f} FPS)")
for cls_name, counts in classwise_count.items():
        if isinstance(counts, dict):
            cls_in = counts.get("IN", 0)
            cls_out = counts.get("OUT", 0)
            print(f"  - {cls_name}: Right Lane={cls_in}, Left Lane={cls_out}")
