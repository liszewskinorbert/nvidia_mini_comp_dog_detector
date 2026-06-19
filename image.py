import os
import sys
import cv2
import torch
import numpy as np

# ============================================================
# Konfiguracja
# ============================================================

YOLOV5_DIR = "/opt/dog/yolov5"
WEIGHTS = "/opt/dog/models/yolov5s_416.engine"

INPUT_IMAGE = "/opt/dog/opencv_rtsp_test.jpg"
OUTPUT_IMAGE = "/opt/dog/yolov5_image_result.jpg"

IMG_SIZE = 416
CONF_THRES = 0.20
IOU_THRES = 0.45

# COCO class ID:
# 16 = dog
DOG_CLASS_ID = 16

# ============================================================
# Import YOLOv5
# ============================================================

sys.path.insert(0, YOLOV5_DIR)

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.augmentations import letterbox


def main():
    print("======================================")
    print("YOLOv5 image test - Jetson Nano")
    print("======================================")

    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    print("OpenCV:", cv2.__version__)

    if not os.path.exists(YOLOV5_DIR):
        raise RuntimeError("Brak katalogu YOLOv5: {}".format(YOLOV5_DIR))

    if not os.path.exists(WEIGHTS):
        raise RuntimeError("Brak pliku wag: {}".format(WEIGHTS))

    if not os.path.exists(INPUT_IMAGE):
        raise RuntimeError("Brak obrazu wejściowego: {}".format(INPUT_IMAGE))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Ładowanie modelu:", WEIGHTS)
    model = attempt_load(WEIGHTS, map_location=device)
    model.eval()

    names = model.module.names if hasattr(model, "module") else model.names

    print("Liczba klas:", len(names))
    print("Klasa dog:", DOG_CLASS_ID, names[DOG_CLASS_ID])

    print("Odczyt obrazu:", INPUT_IMAGE)
    frame0 = cv2.imread(INPUT_IMAGE)

    if frame0 is None:
        raise RuntimeError("Nie udało się odczytać obrazu: {}".format(INPUT_IMAGE))

    print("Rozmiar obrazu:", frame0.shape)

    # ========================================================
    # Przygotowanie obrazu dla YOLOv5
    # ========================================================

    img = letterbox(frame0, new_shape=IMG_SIZE)[0]

    # BGR -> RGB, HWC -> CHW
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).to(device)
    img = img.float()
    img = img / 255.0

    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    print("Tensor input:", img.shape)

    # ========================================================
    # Inferencja
    # ========================================================

    print("Inferencja...")
    with torch.no_grad():
        pred = model(img)[0]

    pred = non_max_suppression(
        pred,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        classes=[DOG_CLASS_ID],
        agnostic=False
    )

    dog_count = 0
    best_conf = 0.0

    # ========================================================
    # Rysowanie wyników
    # ========================================================

    for det in pred:
        if det is not None and len(det):
            det[:, :4] = scale_coords(
                img.shape[2:],
                det[:, :4],
                frame0.shape
            ).round()

            for *xyxy, conf, cls in det:
                cls = int(cls)
                conf = float(conf)

                if cls != DOG_CLASS_ID:
                    continue

                dog_count += 1
                best_conf = max(best_conf, conf)

                x1, y1, x2, y2 = [int(v.item()) for v in xyxy]

                label = "DOG {:.1f}%".format(conf * 100)

                cv2.rectangle(
                    frame0,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame0,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    print("======================================")
    print("Wykryte psy:", dog_count)

    if dog_count > 0:
        print("Najwyższa pewność: {:.1f}%".format(best_conf * 100))
    else:
        print("Na tej klatce nie wykryto psa.")

    cv2.imwrite(OUTPUT_IMAGE, frame0)
    print("Zapisano wynik:", OUTPUT_IMAGE)
    print("======================================")


if __name__ == "__main__":
    main()
