## Dependencies
- Python: 3.8 or higher 
- Ultralytics, OpenCV and keyboard listener `pip install ultralytics opencv-python pynput`
- torch with NVIDIA GPU with CUDA support is recommended (but optional) 
- installing torch varies based on your system - look at https://pytorch.org/get-started/locally/
- yolo26n.pt to large to upload to github dowmload from https://platform.ultralytics.com/ultralytics/yolo26/yolo26x and leave in main folder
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
#### 5. Count Vehicles
`python count.py` use your updated model to count vehicles `Q` to quit. Prints counts and timing when done.  
## Notes
- due to LFS only compressed videos have been included