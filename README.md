# Dog Detector — Jetson Nano / Python 3.6.9

System detekcji psa w czasie rzeczywistym z kamerą IP (RTSP), oparty na YOLOv5 i panelu webowym Django. Działa na NVIDIA Jetson Nano z JetPack 4.x i Python 3.6.9.

---

## Spis treści

- [Architektura systemu](#architektura-systemu)
- [Wymagania](#wymagania)
- [Struktura katalogów](#struktura-katalogów)
- [Etap 1 — Środowisko](#etap-1--środowisko)
- [Etap 2 — Detekcja realtime](#etap-2--detekcja-realtime)
- [Etap 3 — Panel Django](#etap-3--panel-django)
- [Uruchomienie produkcyjne](#uruchomienie-produkcyjne)
- [Usługi systemd](#usługi-systemd)
- [Nginx (reverse proxy)](#nginx-reverse-proxy)
- [Weryfikacja systemu](#weryfikacja-systemu)
- [Strojenie parametrów](#strojenie-parametrów)

---

## Architektura systemu

Trzy niezależne procesy działające jako usługi systemd, współdzielące dane przez system plików i bazę SQLite:

```
Kamera IP (RTSP)
       │
       ▼
dog-detector.service          — YOLOv5/TensorRT czyta klatki, zapisuje JPG + CSV + ORM
       │
       ├──► /opt/dog/snapshots/dogs/*.jpg
       ├──► /opt/dog/logs/detections.csv  (backup)
       └──► db.sqlite3 (Wariant B — bezpośredni zapis przez Django ORM)
                    │
                    ▼
              db.sqlite3
                    │
                    ▼
dog-web.service               — panel Django (Gunicorn, port 8000)
```

---

## Wymagania

| Element | Wersja |
|---|---|
| Platforma | NVIDIA Jetson Nano / Seeed reComputer Nano |
| JetPack | 4.x (L4T R32.x) |
| Python | 3.6.9 |
| CUDA | 10.2 |
| PyTorch | 1.8.0 (cp36, aarch64, poza venv) |
| OpenCV | 3.2.0 (systemowy) |
| Django | 3.2.25 |
| Pillow | 8.4.0 |
| gunicorn | 20.1.0 |
| whitenoise | 5.3.0 |
| pycuda | 2022.1 |
| YOLOv5 | v6.0 |
| Model | yolov5s_416.engine (TensorRT) |

> **Ważne:** Nie aktualizujemy środowiska do nowszych wersji (YOLOv8, Django 4, Python 3.8+). Projekt jest świadomie dopasowany do ograniczeń JetPack 4.x.

---

## Struktura katalogów

```
/opt/dog/
├── dog_env/                          # venv (--system-site-packages)
├── yolov5/                           # YOLOv5 v6.0
├── app/
│   ├── realtime_dog_detector.py      # detektor (Etap 2, Wariant B z ORM)
│   └── config.env                    # zmienne środowiskowe
├── snapshots/
│   ├── dogs/                         # snapshoty z detekcją (*.jpg)
│   └── debug/                        # klatki testowe RTSP
├── logs/
│   ├── detections.csv                # log CSV
│   └── detector.log
├── models/
│   └── yolov5s_416.engine
├── web/                              # projekt Django (Etap 3)
│   ├── manage.py
│   ├── db.sqlite3
│   ├── dog_project/
│   │   ├── settings.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   ├── detector/
│   │   ├── models.py                 # DogEvent, DogSession
│   │   ├── views.py
│   │   ├── urls.py
│   │   ├── admin.py
│   │   ├── management/commands/
│   │   │   └── import_csv.py         # Wariant A: import z CSV
│   │   └── templates/detector/
│   │       ├── login.html
│   │       ├── dashboard.html
│   │       ├── event_list.html
│   │       └── event_detail.html
│   ├── templates/
│   │   └── base.html
│   ├── static/
│   ├── staticfiles/
│   └── media/                        # symlink → /opt/dog/snapshots
└── req_web_min.txt
```

---

## Etap 1 — Środowisko

### Tworzenie venv

```bash
python3 -m venv --system-site-packages /opt/dog/dog_env
source /opt/dog/dog_env/bin/activate
python -m pip install --upgrade "pip<21.0" "setuptools<60" "wheel<0.38"
pip install -r /opt/dog/req_web_min.txt

# pycuda wymagane do wnioskowania przez TensorRT engine
pip install pycuda --no-build-isolation
```

### Zawartość req_web_min.txt

```
Django==3.2.25
Pillow==8.4.0
gunicorn==20.1.0
whitenoise==5.3.0
PyYAML==5.4.1
requests==2.27.1
tqdm==4.64.1
```

### Budowanie torchvision 0.9.0

```bash
source /opt/dog/dog_env/bin/activate
sudo apt install -y git build-essential python3-dev libjpeg-dev zlib1g-dev libpng-dev
cd /opt/dog
git clone --branch v0.9.0 https://github.com/pytorch/vision.git
cd vision
export BUILD_VERSION=0.9.0
export MAX_JOBS=1
python setup.py install
```

### YOLOv5 v6.0

```bash
cd /opt/dog
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
git checkout v6.0
# NIE uruchamiać: pip install -r requirements.txt
wget https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5s.pt -O yolov5s.pt
# Konwersja do TensorRT engine (rozmiar 416, FP16):
python export.py --weights yolov5s.pt --include engine --device 0 --imgsz 416 --half
cp yolov5s_416.engine /opt/dog/models/yolov5s_416.engine
```

Po sklonowaniu podmień `utils/plots.py` na minimalną wersję zawierającą tylko `colors()`, `Annotator` i pustą funkcję `feature_visualization()` — YOLOv5 v6.0 importuje matplotlib, którego nie mamy w tym środowisku.

### Pakiety, których NIE wolno instalować w dog_env

```
torch             # zainstalowany systemowo / poza venv
numpy             # systemowy; pip install numpy psuje torch na Jetsonie
pandas, matplotlib, seaborn
opencv-python, opencv-python-headless
ultralytics
```

> **Uwaga pycuda:** `pip install pycuda` bez flagi `--no-build-isolation` próbuje
> skompilować numpy od zera i kończy się błędem `xlocale.h: No such file or directory`
> na Ubuntu 18.04 aarch64. Zawsze używaj `--no-build-isolation`.

### Weryfikacja środowiska

```bash
source /opt/dog/dog_env/bin/activate
python - <<'PY'
import torch, cv2, django, PIL, yaml, requests, tqdm, torchvision
print("torch:", torch.__version__, torch.cuda.is_available(), torch.version.cuda)
print("cv2:", cv2.__version__)
print("django:", django.get_version())
print("Pillow:", PIL.__version__)
print("torchvision:", torchvision.__version__)
PY
```

Oczekiwane wyniki: `torch 1.8.0`, `cv2 3.2.0`, `django 3.2.25`, `CUDA 10.2`.

---

## Etap 2 — Detekcja realtime

### Parametry kamery

| Parametr | Wartość |
|---|---|
| Protokół | RTSP (H.264) |
| Rozdzielczość | 1920×1080, 10 FPS |
| URL | `rtsp://admin:<HASLO>@192.168.0.222:554/unicast/c1/s1/live` |
| Klasa COCO | dog = 16 |
| Rozmiar inferencji | 416 |
| Próg pewności | CONF_THRES = 0.20 |

> Hasło do kamery nie jest zapisywane w repozytorium. Plik `config.env` jest w `.gitignore`. Szablon bez hasła: `app/config.env.example` → skopiuj jako `app/config.env` i uzupełnij dane.

### Konfiguracja config.env

```bash
mkdir -p /opt/dog/app /opt/dog/snapshots/dogs /opt/dog/snapshots/debug /opt/dog/logs

cat > /opt/dog/app/config.env <<'EOF'
DOG_RTSP_URL=rtsp://admin:<HASLO>@192.168.0.222:554/unicast/c1/s1/live
DOG_WEIGHTS=/opt/dog/models/yolov5s_416.engine
DOG_YOLOV5_DIR=/opt/dog/yolov5
DOG_OUT_DIR=/opt/dog/snapshots/dogs
DOG_LOG_CSV=/opt/dog/logs/detections.csv
DOG_IMG_SIZE=416
DOG_CONF_THRES=0.20
DOG_IOU_THRES=0.45
DOG_FRAME_SKIP=2
DOG_SAVE_COOLDOWN_SEC=10
DOG_MAX_RECONNECT_SEC=5
EOF
chmod 600 /opt/dog/app/config.env
```

### Test RTSP

```bash
source /opt/dog/dog_env/bin/activate
set -a; . /opt/dog/app/config.env; set +a
python - <<'PY'
import os, cv2
cap = cv2.VideoCapture(os.environ['DOG_RTSP_URL'])
print('isOpened:', cap.isOpened())
ret, frame = cap.read()
print('ret:', ret, '| shape:', None if frame is None else frame.shape)
if ret:
    cv2.imwrite('/opt/dog/snapshots/debug/rtsp_check.jpg', frame)
cap.release()
PY
```

### Backend inferencji — TensorRT vs PyTorch

Detektor automatycznie rozpoznaje format modelu po rozszerzeniu pliku:

| Rozszerzenie | Backend | Klasa |
|---|---|---|
| `.engine` | TensorRT (`TRTModel`) | wymaga `pycuda` |
| `.pt` | PyTorch (`attempt_load`) | standardowy YOLOv5 |

**Ważne:** silnik TRT musi być zbudowany na tym samym urządzeniu, na którym jest uruchamiany. Ostrzeżenie `Using an engine plan file across different models of devices` pojawi się, jeśli GPU różnią się rewizją — jest to tylko ostrzeżenie, nie błąd.

**Ważne:** `letterbox` musi być wywołane z `auto=False`, aby obraz był zawsze padowany do dokładnie 416×416. Bez tego kamera 16:9 zwraca 416×256, co nie pasuje do wejścia silnika TRT.

### Uruchomienie ręczne detektora

```bash
source /opt/dog/dog_env/bin/activate
set -a; . /opt/dog/app/config.env; set +a
cd /opt/dog/yolov5
python /opt/dog/app/realtime_dog_detector.py
```

Detektor (Wariant B) zapisuje równocześnie:
- snapshot JPG do `/opt/dog/snapshots/dogs/dog_YYYYMMDD_HHMMSS_conf_NN.jpg`
- wiersz do `/opt/dog/logs/detections.csv` (kolumny: `timestamp, confidence, snapshot, frame_number`)
- rekord bezpośrednio do bazy Django ORM (`DogEvent`, `DogSession`)

### Format CSV

```
timestamp,confidence,snapshot,frame_number
2026-06-19T17:41:10.690606,0.5117,/opt/dog/snapshots/dogs/dog_20260619_174110_conf_51.jpg,192
```

---

## Etap 3 — Panel Django

### Inicjalizacja projektu

```bash
source /opt/dog/dog_env/bin/activate
mkdir -p /opt/dog/web
cd /opt/dog/web
django-admin startproject dog_project .
python manage.py startapp detector
python -m django --version   # musi być 3.2.25
```

### Symlink media → snapshots

```bash
cd /opt/dog/web
rm -rf media
ln -s /opt/dog/snapshots media
# Weryfikacja:
ls -la /opt/dog/web/media          # media -> /opt/dog/snapshots
ls /opt/dog/web/media/dogs | head -5
```

### Migracje i superuser

```bash
source /opt/dog/dog_env/bin/activate
cd /opt/dog/web
python manage.py makemigrations detector
python manage.py migrate
python manage.py createsuperuser
```

### Generowanie SECRET_KEY

```bash
source /opt/dog/dog_env/bin/activate
python -c "import secrets; print(secrets.token_urlsafe(50))"
# Wynik wklej jako SECRET_KEY w dog_project/settings.py
```

### Modele bazy danych

**`DogSession`** — pojedyncza wizyta psa (od pierwszej do ostatniej detekcji w ramach okna czasowego):

| Pole | Typ | Opis |
|---|---|---|
| `start_time` | DateTimeField | czas pierwszej detekcji |
| `end_time` | DateTimeField | czas ostatniej detekcji (nullable) |
| `duration_sec` | FloatField | czas trwania wizyty w sekundach |

**`DogEvent`** — pojedyncza detekcja psa, mapuje 1:1 na wiersz CSV:

| Pole | Typ | Opis |
|---|---|---|
| `session` | ForeignKey | powiązana sesja wizyty |
| `detected_at` | DateTimeField | znacznik czasu detekcji |
| `confidence` | FloatField | pewność modelu (0.0–1.0) |
| `frame_number` | IntegerField | numer klatki wideo |
| `snapshot` | ImageField | ścieżka względem MEDIA_ROOT (`dogs/dog_*.jpg`) |

### Wariant A — import z CSV (bez zmian w detektorze)

Skrypt importuje co 30 sekund nowe wiersze z CSV do SQLite:

```bash
cd /opt/dog/web
mkdir -p detector/management/commands
touch detector/management/__init__.py
touch detector/management/commands/__init__.py
# Skopiuj import_csv.py do detector/management/commands/

# Test jednorazowy:
python manage.py import_csv --once

# Weryfikacja:
python manage.py shell -c "
from detector.models import DogEvent
print('Zdarzenia w bazie:', DogEvent.objects.count())
print('Najnowsze:', DogEvent.objects.first())
"
```

### Wariant B — bezpośredni zapis do ORM (wybrany w tym projekcie)

Detektor (`realtime_dog_detector_variant_b.py`) konfiguruje Django ORM przy starcie i zapisuje każde zdarzenie natychmiast do bazy. Nie wymaga `dog-import.service`. Ustawiane przez zmienne środowiskowe:

```
DOG_WEB_DIR=/opt/dog/web
DOG_DJANGO_SETTINGS=dog_project.settings
DOG_SESSION_GAP_SEC=120
DOG_WRITE_CSV=1        # równoległy zapis CSV (backup)
```

### Widoki panelu

| URL | Widok | Opis |
|---|---|---|
| `/` | `DashboardView` | statystyki, wykres 7 dni, ostatnie 8 zdjęć |
| `/zdarzenia/` | `EventListView` | galeria wszystkich detekcji z filtrem pewności |
| `/zdarzenia/<pk>/` | `EventDetailView` | pełny podgląd zdjęcia + szczegóły zdarzenia |
| `/login/` | `CustomLoginView` | formularz logowania |
| `/logout/` | `LogoutView` | wylogowanie (POST) |
| `/admin/` | Django Admin | zarządzanie DogEvent, DogSession |

Wszystkie widoki (poza logowaniem) wymagają zalogowania (`LoginRequiredMixin`).

---

## Uruchomienie produkcyjne

### Zbieranie plików statycznych

```bash
source /opt/dog/dog_env/bin/activate
cd /opt/dog/web
python manage.py collectstatic --noinput
python manage.py check
```

### Test przez Gunicorn

```bash
cd /opt/dog/web
source /opt/dog/dog_env/bin/activate
gunicorn --workers 2 --bind 0.0.0.0:8000 dog_project.wsgi:application
# Panel: http://<IP_JETSONA>:8000/
# Ctrl+C aby zatrzymać
```

---

## Usługi systemd

### dog-detector.service

```bash
sudo tee /etc/systemd/system/dog-detector.service >/dev/null <<'EOF'
[Unit]
Description=Dog RTSP YOLOv5 Detector
After=network-online.target
Wants=network-online.target

[Service]
User=norbi
WorkingDirectory=/opt/dog/yolov5
EnvironmentFile=/opt/dog/app/config.env
Environment="PATH=/opt/dog/dog_env/bin:/usr/local/cuda-10.2/bin:/usr/bin:/bin"
Environment="LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64"
ExecStart=/opt/dog/dog_env/bin/python /opt/dog/app/realtime_dog_detector.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
```

### dog-web.service

```bash
sudo tee /etc/systemd/system/dog-web.service >/dev/null <<'EOF'
[Unit]
Description=Dog Detector Django Web Panel
After=network.target

[Service]
User=norbi
Group=www-data
WorkingDirectory=/opt/dog/web
Environment="PATH=/opt/dog/dog_env/bin"
ExecStart=/opt/dog/dog_env/bin/gunicorn --workers 2 --bind 127.0.0.1:8000 \
    dog_project.wsgi:application
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
```

### dog-import.service (tylko Wariant A)

```bash
sudo tee /etc/systemd/system/dog-import.service >/dev/null <<'EOF'
[Unit]
Description=Dog Detector - CSV to SQLite import loop
After=network.target dog-web.service

[Service]
User=norbi
WorkingDirectory=/opt/dog/web
Environment="PATH=/opt/dog/dog_env/bin"
ExecStart=/opt/dog/dog_env/bin/python manage.py import_csv --interval 30
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
```

### Włączenie usług

```bash
sudo systemctl daemon-reload
sudo systemctl enable dog-detector.service dog-web.service
sudo systemctl start dog-detector.service dog-web.service

# Opcjonalnie (Wariant A):
sudo systemctl enable dog-import.service
sudo systemctl start dog-import.service
```

---

## Nginx (reverse proxy)

```bash
sudo tee /etc/nginx/sites-available/dog-detector >/dev/null <<'EOF'
server {
    listen 80;
    server_name <IP_JETSONA>;

    location /static/ {
        alias /opt/dog/web/staticfiles/;
    }

    location /media/ {
        alias /opt/dog/snapshots/;
    }

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
EOF

sudo ln -sf /etc/nginx/sites-available/dog-detector /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
# Panel dostępny pod: http://<IP_JETSONA>/ (port 80)
```

Po skonfigurowaniu nginx ustaw `DEBUG = False` w `settings.py` — pliki statyczne i media obsługuje nginx, nie Django/Gunicorn.

---

## Weryfikacja systemu

### Status wszystkich usług

```bash
sudo systemctl status dog-detector.service dog-web.service dog-import.service
# Wszystkie powinny pokazywać: active (running)
```

### Logi na żywo

```bash
sudo journalctl -u dog-detector.service -f
sudo journalctl -u dog-web.service -f
sudo journalctl -u dog-import.service -f
```

### Test end-to-end

```bash
# 1. Najnowszy snapshot na dysku
ls -lt /opt/dog/snapshots/dogs | head -3

# 2. Najnowszy wiersz CSV
tail -3 /opt/dog/logs/detections.csv

# 3. Stan bazy Django
source /opt/dog/dog_env/bin/activate
cd /opt/dog/web
python manage.py shell -c "
from detector.models import DogEvent
e = DogEvent.objects.order_by('-detected_at').first()
print('Najnowsze w bazie:', e.detected_at if e else 'BRAK')
"

# 4. Panel w przeglądarce
# http://<IP_JETSONA>/ lub http://<IP_JETSONA>:8000/
```

### Diagnostyka miejsca na dysku

```bash
df -h
sudo du -h --max-depth=2 /opt/dog | sort -h
```

> Baza SQLite i snapshoty rosną w czasie. Jeśli projekt jest na karcie SD `/data`, upewnij się że `/opt/dog` to symlink do `/data/dog`:
> ```bash
> sudo systemctl stop dog-detector dog-import dog-web
> mv /opt/dog /data/dog
> sudo ln -s /data/dog /opt/dog
> sudo systemctl start dog-detector dog-import dog-web
> ```

---

## Strojenie parametrów

| Parametr | Opis | Domyślnie |
|---|---|---|
| `DOG_IMG_SIZE` | Rozmiar inferencji — większy = dokładniej, wolniej | 416 |
| `DOG_CONF_THRES` | Minimalna pewność detekcji | 0.20 (testowo), docelowo 0.25–0.35 |
| `DOG_IOU_THRES` | Próg NMS | 0.45 |
| `DOG_FRAME_SKIP` | Inferencja co N klatek | 2 |
| `DOG_SAVE_COOLDOWN_SEC` | Minimalny czas między snapshotami | 10 |
| `DOG_SESSION_GAP_SEC` | Przerwa > N sekund = nowa sesja wizyty | 120 |

---

## Bezpieczeństwo

- Hasło kamery RTSP przechowywane wyłącznie w `/opt/dog/app/config.env` (chmod 600) — nigdy w kodzie ani repozytorium
- `SECRET_KEY` Django — wygenerowany losowo, przechowywany w `settings.py` poza repozytorium
- Panel WWW wymaga logowania (Django auth) dla wszystkich widoków
- `DEBUG = False` w środowisku produkcyjnym
