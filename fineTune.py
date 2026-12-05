#this program fine tunes the model

from pathlib import Path
from ultralytics import YOLO

DATA_YAML = "data/mine/split_dataset/data.yaml"

def main():

    #load the model to fine tune
    model = YOLO("yolo26n.pt")
    #uses model.train() but is actually fine tuneing
    model.train(
        data=DATA_YAML,
        epochs=45,
        imgsz=960,
        batch=32,
        device=0,
    )

    #save the best weights
    best_weights = getattr(getattr(model, "trainer", None), "best", None)
    if not best_weights:
        best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"

    #evaluate the model on the test split
    best_model = YOLO(str(best_weights))
    test_metrics = best_model.val(data=DATA_YAML, split="test", device=0)

    #report metrics on the test split
    precision, recall, map50, map50_95 = test_metrics.mean_results()
    print(f"\nTest Split Results ({best_weights}):")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  mAP@0.50  : {map50:.4f}")
    print(f"  mAP@50-95 : {map50_95:.4f}")

if __name__ == "__main__":
    main()