## Dependencies
- Python: 3.8 or higher 
- Ultralytics, OpenCV, tensorrt and keyboard listener `pip install ultralytics opencv-python pynput tensorrt`
- torch with NVIDIA GPU with CUDA support is required 
- installing torch varies based on your system - look at https://pytorch.org/get-started/locally/
- yolo26x.pt to large to upload to github download from https://platform.ultralytics.com/ultralytics/yolo26/yolo26x and leave in main folder
- the quit functionality is windows only
## Running the code
#### 1.  Auto-Annotate Raw Videos 
- `python dataAnnotate.py` annotates frames from the selected videos and saves them.
#### 2.  Review & Fix Labels (Optional)
- `python updateLabels.py`allows you to update the labels in the case the model messed up.
-   Left-Click + Drag: Draws a new bounding box
-   Right-Click inside box: Delete the bounding box
-   `1` /`2`: Switch active class (`0: car`, `1: truck`)
-   `Z`: Undo last drawn box 
-   `R`: Reset current image
-   `S`: Save annotations (autosaves on next, previous, quit)
-   `N` / `D` / `Right Arrow`: Save & Next image
-   `P` / `A` / `Left Arrow`: Save & Previous image
-   `Q`: Quit
#### 3.  Split the Dataset
`python splitDataset.py` splits the dataset based on the chosen presents.
#### 4. Fine-Tune the Model
`python fineTune.py` trains the detector with chosen parameters.
#### 5. Export Fine-tuned Model (important)
`yolo export model=runs/detect/train-9/weights/best.pt format=engine imgsz=640` you must export a model for your system to have the correct cuda version.
#### 6. Count Vehicles
`python count.py` with these args:
| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--source` | `str` | `"data/mine/vid/4.MP4"` | Video file path or stream URL. |
| `--model` | `str` | `"runs/detect/train-9/weights/best.engine"` | Path to the YOLO model weights. |
| `--db` | `str` | `"traffic_history.db"` | Path to the SQLite database file. |
| `--stride` | `int` | `1` | Process every *N*th frame (e.g., `2` skips every other frame). |
| `--console-events` | `flag` | `False` | Print every crossing event to the console. |
| `--no-show` | `flag` | `False` | Disable the OpenCV display window. |
| `--analytics-only` | `flag` | `False` | Print the historical report without running video processing. |
| `--export-csv` | `str` | `""` | Optional file path to export all historical events as a CSV. |

to count vehicles `Q` to quit. Prints counts and timing when done.
`python count.py --source data/mine/vidcompressed/4.mp4` works from the cloned repository with exported fine-tuned model.
## Notes
- due to LFS limitations only compressed videos have been included
- pretrained models used are YOLO26n and YOLO26x
- countOld.py and count.py were updated from last submission implementing persistent logging and analytics and some speedups. 
