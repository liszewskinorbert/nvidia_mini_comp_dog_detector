#!/usr/bin/env python3

import os
import sys
import csv
import time
import traceback
from datetime import datetime

import cv2
import torch
import numpy as np


# Globalne uchwyty do modeli Django — inicjalizowane leniwie przez setup_django_orm().
DogEvent = None
DogSession = None
timezone = None
transaction = None
DJANGO_ORM_READY = False
DJANGO_ORM_ERROR_PRINTED = False


def getenv(name, default=None):
    return os.environ.get(name, default)


YOLOV5_DIR = getenv("DOG_YOLOV5_DIR", "/opt/dog/yolov5")
WEIGHTS = getenv("DOG_WEIGHTS", "/opt/dog/models/yolov5s_416.engine")
RTSP_URL = getenv("DOG_RTSP_URL")
OUT_DIR = getenv("DOG_OUT_DIR", "/opt/dog/snapshots/dogs")
LOG_CSV = getenv("DOG_LOG_CSV", "/opt/dog/logs/detections.csv")

DOG_WEB_DIR = getenv("DOG_WEB_DIR", "/opt/dog/web")
DOG_DJANGO_SETTINGS = getenv("DOG_DJANGO_SETTINGS", "dog_project.settings")
DOG_SESSION_GAP_SEC = int(getenv("DOG_SESSION_GAP_SEC", "120"))
DOG_WRITE_CSV = getenv("DOG_WRITE_CSV", "1") not in ("0", "false", "False", "no", "NO")

IMG_SIZE = int(getenv("DOG_IMG_SIZE", "416"))
CONF_THRES = float(getenv("DOG_CONF_THRES", "0.20"))
IOU_THRES = float(getenv("DOG_IOU_THRES", "0.45"))
FRAME_SKIP = int(getenv("DOG_FRAME_SKIP", "2"))
SAVE_COOLDOWN_SEC = float(getenv("DOG_SAVE_COOLDOWN_SEC", "10"))
MAX_RECONNECT_SEC = float(getenv("DOG_MAX_RECONNECT_SEC", "5"))

# COCO: dog = 16
DOG_CLASS_ID = 16

# Nazwy klas COCO — używane gdy model jest w formacie TensorRT (.engine)
COCO_NAMES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
    34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard',
    37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass',
    41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
    56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
    69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
    74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
    78: 'hair drier', 79: 'toothbrush',
}


# ---------------------------------------------------------------------------
# TensorRT model wrapper
# ---------------------------------------------------------------------------

class TRTModel:
    """
    Ładuje model YOLOv5 w formacie TensorRT (.engine) i udostępnia ten sam
    interfejs co attempt_load — model(img) zwraca tensor [1, N, 85]
    kompatybilny z non_max_suppression.

    Wymagania na Jetsonie (JetPack 4.x):
        tensorrt  — dostępny systemowo
        pycuda    — pip install pycuda  (lub z systemu)
    """

    def __init__(self, engine_path):
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
        except ImportError as e:
            raise RuntimeError(
                "Brak biblioteki TensorRT lub pycuda: {}. "
                "Zainstaluj: pip install pycuda".format(e)
            )

        self._trt = trt
        self._cuda = cuda
        self.names = COCO_NAMES

        # Współdziel kontekst CUDA z PyTorchem zamiast tworzyć nowy przez autoinit.
        cuda.init()
        self._ctx = cuda.Device(0).retain_primary_context()
        self._ctx.push()

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

        print("TRT: wczytywanie engine z {}".format(engine_path), flush=True)
        with open(engine_path, 'rb') as f:
            engine_data = f.read()

        runtime = trt.Runtime(TRT_LOGGER)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            self._ctx.pop()
            raise RuntimeError("TRT: nie udało się zdeserializować engine.")

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self._input_bufs = []
        self._output_bufs = []
        self._bindings = []

        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            size = int(np.prod([abs(s) for s in shape]))

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self._bindings.append(int(device_mem))

            if self.engine.binding_is_input(i):
                self._input_bufs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
                print("TRT input  #{}: shape={} dtype={}".format(i, shape, dtype), flush=True)
            else:
                self._output_bufs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
                print("TRT output #{}: shape={} dtype={}".format(i, shape, dtype), flush=True)

        self._ctx.pop()
        print("TRT: engine załadowany.", flush=True)

    def __call__(self, img_tensor):
        """
        img_tensor: torch.Tensor o kształcie [1, 3, H, W], float32, zakres [0, 1]
        Zwraca:    (output_tensor,) — krotka, żeby model(img)[0] działało tak jak
                   przy attempt_load (YOLOv5 zwraca krotkę).
        Używa ostatniego wyjścia TRT (shape (1,10647,85)) — gotowy tensor dla NMS.
        """
        self._ctx.push()
        try:
            img_np = img_tensor.cpu().numpy().astype(np.float32)
            np.copyto(self._input_bufs[0]['host'], img_np.ravel())

            self._cuda.memcpy_htod_async(
                self._input_bufs[0]['device'],
                self._input_bufs[0]['host'],
                self.stream,
            )

            self.context.execute_async_v2(
                bindings=self._bindings,
                stream_handle=self.stream.handle,
            )

            for buf in self._output_bufs:
                self._cuda.memcpy_dtoh_async(buf['host'], buf['device'], self.stream)

            self.stream.synchronize()
        finally:
            self._ctx.pop()

        # Ostatnie wyjście: (1, 10647, 85) — zdekodowane predykcje gotowe dla NMS
        last = self._output_bufs[-1]
        out = last['host'].copy().reshape(last['shape'])
        out_tensor = torch.from_numpy(out.astype(np.float32))
        return (out_tensor,)

    def eval(self):
        return self


# ---------------------------------------------------------------------------
# Django ORM
# ---------------------------------------------------------------------------

def setup_django_orm():
    global DogEvent, DogSession, timezone, transaction
    global DJANGO_ORM_READY, DJANGO_ORM_ERROR_PRINTED

    if DJANGO_ORM_READY:
        return True

    try:
        if DOG_WEB_DIR not in sys.path:
            sys.path.insert(0, DOG_WEB_DIR)

        os.environ.setdefault("DJANGO_SETTINGS_MODULE", DOG_DJANGO_SETTINGS)

        import django
        django.setup()

        from django.db import transaction as django_transaction
        from django.utils import timezone as django_timezone
        from detector.models import DogEvent as DjangoDogEvent
        from detector.models import DogSession as DjangoDogSession

        transaction = django_transaction
        timezone = django_timezone
        DogEvent = DjangoDogEvent
        DogSession = DjangoDogSession
        DJANGO_ORM_READY = True

        print("Django ORM: gotowy do zapisu zdarzeń.", flush=True)
        return True

    except Exception:
        if not DJANGO_ORM_ERROR_PRINTED:
            print("UWAGA: Django ORM niedostępne — zapis do SQLite pominięty.", flush=True)
            traceback.print_exc()
            DJANGO_ORM_ERROR_PRINTED = True
        return False


def snapshot_relative_path(snapshot_full_path):
    return "dogs/" + os.path.basename(snapshot_full_path)


def find_or_create_session(ts):
    last_event = DogEvent.objects.select_related("session").order_by("-detected_at").first()

    if last_event is None or last_event.session is None:
        return DogSession.objects.create(start_time=ts, end_time=ts, duration_sec=0.0)

    gap_sec = (ts - last_event.detected_at).total_seconds()

    if gap_sec > DOG_SESSION_GAP_SEC:
        return DogSession.objects.create(start_time=ts, end_time=ts, duration_sec=0.0)

    return last_event.session


def write_django_event(ts, confidence, snapshot_full_path, frame_number):
    if not setup_django_orm():
        return False

    try:
        if timezone.is_naive(ts):
            ts = timezone.make_aware(ts)

        snapshot_rel = snapshot_relative_path(snapshot_full_path)

        with transaction.atomic():
            session = find_or_create_session(ts)

            event = DogEvent.objects.create(
                session=session,
                detected_at=ts,
                confidence=float(confidence),
                frame_number=int(frame_number) if frame_number is not None else None,
                snapshot=snapshot_rel,
            )

            session.end_time = ts
            session.duration_sec = max(0.0, (session.end_time - session.start_time).total_seconds())
            session.save(update_fields=["end_time", "duration_sec"])

        print("Zapisano do SQLite: DogEvent id={} snapshot={}".format(event.id, snapshot_rel), flush=True)
        return True

    except Exception:
        print("Błąd zapisu do Django ORM:", flush=True)
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_csv(row):
    exists = os.path.exists(LOG_CSV)

    with open(LOG_CSV, "a", newline="") as f:
        writer = csv.writer(f)

        if not exists or os.path.getsize(LOG_CSV) == 0:
            writer.writerow(["timestamp", "confidence", "snapshot", "frame_number"])

        writer.writerow(row)


def prepare_tensor(frame, device):
    img = letterbox(frame, new_shape=IMG_SIZE, auto=False)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0

    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    return img


def annotate(frame, detections, img_shape, names):
    dog_found = False
    best_conf = 0.0

    if detections is not None and len(detections):
        detections[:, :4] = scale_coords(img_shape, detections[:, :4], frame.shape).round()

        for *xyxy, conf, cls in detections:
            cls = int(cls)
            conf = float(conf)

            if cls != DOG_CLASS_ID:
                continue

            dog_found = True
            best_conf = max(best_conf, conf)

            x1, y1, x2, y2 = [int(v.item()) for v in xyxy]
            label = "{} {:.1f}%".format(names[cls], conf * 100)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

    return dog_found, best_conf, frame


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("START realtime_dog_detector.py", flush=True)

    if not RTSP_URL:
        raise RuntimeError("Brak DOG_RTSP_URL. Wczytaj /opt/dog/app/config.env.")

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)

    print("Torch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    print("Torch CUDA:", torch.version.cuda, flush=True)
    print("OpenCV:", cv2.__version__, flush=True)
    print("YOLOV5_DIR:", YOLOV5_DIR, flush=True)
    print("WEIGHTS:", WEIGHTS, flush=True)
    print("RTSP_URL:", RTSP_URL, flush=True)
    print("OUT_DIR:", OUT_DIR, flush=True)
    print("LOG_CSV:", LOG_CSV, flush=True)
    print("DOG_WEB_DIR:", DOG_WEB_DIR, flush=True)
    print("DOG_DJANGO_SETTINGS:", DOG_DJANGO_SETTINGS, flush=True)
    print("DOG_SESSION_GAP_SEC:", DOG_SESSION_GAP_SEC, flush=True)
    print("DOG_WRITE_CSV:", DOG_WRITE_CSV, flush=True)

    setup_django_orm()

    if not os.path.isdir(YOLOV5_DIR):
        raise RuntimeError("Nie istnieje katalog YOLOV5_DIR: {}".format(YOLOV5_DIR))

    if not os.path.isfile(WEIGHTS):
        raise RuntimeError("Nie istnieje plik wag WEIGHTS: {}".format(WEIGHTS))

    sys.path.insert(0, YOLOV5_DIR)

    global non_max_suppression, scale_coords, letterbox

    from utils.general import non_max_suppression, scale_coords
    from utils.augmentations import letterbox

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    print("Ładowanie modelu...", flush=True)

    use_trt = WEIGHTS.endswith(".engine")

    if use_trt:
        # TensorRT engine — używa TRT runtime zamiast torch.load
        model = TRTModel(WEIGHTS)
        names = COCO_NAMES
    else:
        # PyTorch checkpoint (.pt) — standardowe ładowanie YOLOv5
        from models.experimental import attempt_load
        model = attempt_load(WEIGHTS, map_location=device)
        model.eval()
        names = model.module.names if hasattr(model, "module") else model.names

    print("Model załadowany. Backend: {}".format("TensorRT" if use_trt else "PyTorch"), flush=True)

    frame_number = 0
    last_save = 0

    while True:
        print("Otwieranie kamery RTSP...", flush=True)
        cap = cv2.VideoCapture(RTSP_URL)
        print("cap.isOpened():", cap.isOpened(), flush=True)

        if not cap.isOpened():
            print("Nie można otworzyć RTSP. Ponowna próba za {} s...".format(MAX_RECONNECT_SEC), flush=True)
            cap.release()
            time.sleep(MAX_RECONNECT_SEC)
            continue

        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("Utrata RTSP. Reconnect...", flush=True)
                cap.release()
                time.sleep(MAX_RECONNECT_SEC)
                break

            frame_number += 1

            if FRAME_SKIP > 1 and frame_number % FRAME_SKIP != 0:
                continue

            try:
                img = prepare_tensor(frame, device)

                with torch.no_grad():
                    pred = model(img)[0]

                pred = non_max_suppression(
                    pred,
                    conf_thres=CONF_THRES,
                    iou_thres=IOU_THRES,
                    classes=[DOG_CLASS_ID],
                    agnostic=False,
                )

                det = pred[0] if pred and len(pred) else None

                dog_found, best_conf, annotated = annotate(
                    frame,
                    det,
                    img.shape[2:],
                    names,
                )

                if dog_found:
                    now = time.time()
                    ts_for_name = datetime.now().strftime("%Y%m%d_%H%M%S")

                    print("{} DOG {:.1f}% frame={}".format(ts_for_name, best_conf * 100, frame_number), flush=True)

                    if now - last_save >= SAVE_COOLDOWN_SEC:
                        path = os.path.join(
                            OUT_DIR,
                            "dog_{}_conf_{:.0f}.jpg".format(ts_for_name, best_conf * 100),
                        )

                        ok = cv2.imwrite(path, annotated)

                        if ok:
                            event_ts = datetime.now()

                            if DOG_WRITE_CSV:
                                write_csv([
                                    event_ts.isoformat(),
                                    "{:.4f}".format(best_conf),
                                    path,
                                    frame_number,
                                ])

                            write_django_event(event_ts, best_conf, path, frame_number)

                            print("Zapisano:", path, flush=True)
                            last_save = now
                        else:
                            print("Błąd: cv2.imwrite nie zapisał pliku:", path, flush=True)

                elif frame_number % 30 == 0:
                    print("Brak psa, frame={}".format(frame_number), flush=True)

            except Exception:
                print("Blad inferencji:", flush=True)
                traceback.print_exc()
                time.sleep(1)


if __name__ == "__main__":
    main()
