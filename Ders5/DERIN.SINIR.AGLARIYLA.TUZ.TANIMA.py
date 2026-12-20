import cv2 as cv
import time

model_bin = "res10_300x300_ssd_iter_140000_fp16.caffemodel"
config_text = "deploy.prototxt"


def kaynak_sec():
    print("Görüntü kaynağını seçin:")
    print("  1 - Kamera")
    print("  2 - Video dosyası")

    secim = input("Seçiminiz (1 veya 2): ").strip()

    if secim == "1":
        no = input("Kamera numarası (boş = 0): ").strip()
        return (int(no) if no.isdigit() else 0), True

    try:
        import tkinter as tk
        from tkinter import filedialog

        pencere = tk.Tk()
        pencere.withdraw()
        pencere.attributes("-topmost", True)

        yol = filedialog.askopenfilename(
            title="Video dosyasını seçin",
            filetypes=[
                ("Video dosyaları", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("Tüm dosyalar", "*.*")
            ]
        )

        pencere.destroy()

        if yol:
            return yol, False

    except Exception:
        pass

    yol = input("Video yolu: ").strip().strip('"').strip("'")
    return yol, False


kaynak, kamera_mi = kaynak_sec()

if kaynak == "":
    raise SystemExit("Kaynak seçilmedi.")

# Caffe modelini yükle
net = cv.dnn.readNetFromCaffe(config_text, model_bin)

net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

cap = cv.VideoCapture(kaynak)

if not cap.isOpened():
    raise SystemExit("Kaynak açılamadı: %s" % str(kaynak))

while True:
    ret, image = cap.read()

    if ret is False:
        break

    if kamera_mi:
        image = cv.flip(image, 1)

    h, w = image.shape[:2]

    # Görüntüyü yapay sinir ağına uygun hâle getir
    blob = cv.dnn.blobFromImage(
        cv.resize(image, (300, 300)),
        1.0,
        (300, 300),
        (104, 177, 123)
    )

    # Görüntüyü ağa gönder
    net.setInput(blob)

    # Tahmin işlemini gerçekleştir
    cvOut = net.forward()

    # FPS hesaplama
    start = time.time()

    label = "FPS: %.2f" % (1 / max(time.time() - start, 0.000001))

    cv.putText(image, label, (0, 15),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))

    for detection in cvOut[0, 0, :, :]:
        score = float(detection[2])

        if score > 0.5:
            left = int(detection[3] * w)
            top = int(detection[4] * h)
            right = int(detection[5] * w)
            bottom = int(detection[6] * h)

            cv.rectangle(
                image,
                (left, top),
                (right, bottom),
                (255, 0, 0),
                thickness=2
            )

            cv.putText(
                image,
                "score:%.2f" % score,
                (left, top),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

    cv.imshow("face-detection-demo", image)

    c = cv.waitKey(2)

    if c == 27:
        break

cap.release()
cv.destroyAllWindows()