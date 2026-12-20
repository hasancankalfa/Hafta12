import cv2 as cv
import numpy as np

bin_model = "model/google/bvlc_googlenet.caffemodel"
prototxt = "model/google/bvlc_googlenet.prototxt"
sinif_dosyasi = "model/google/classification_classes_ILSVRC2012.txt"

net = cv.dnn.readNetFromCaffe(prototxt, bin_model)
katman_adlari = net.getLayerNames()

for ad in katman_adlari:
    katman_id = net.getLayerId(ad)
    katman = net.getLayer(katman_id)
    print("katman id: %d, tür: %s, ad: %s" % (katman_id, katman.type, katman.name))

with open(sinif_dosyasi, "rt") as f:
    classes = f.read().split("\n")

image1 = cv.imread("images.jpeg")
if image1 is None:
    raise SystemExit("images.jpeg bulunamadi")

blob = cv.dnn.blobFromImage(image1, 1.0, (224, 224), (104, 117, 123), False, crop=False)
result = np.copy(image1)
net.setInput(blob)
out = net.forward()
out = out.flatten()
classId = np.argmax(out)
confidence = out[classId]

t, _ = net.getPerfProfile()
label = "cost time: %.2f ms" % (t * 1000.0 / cv.getTickFrequency())
cv.putText(result, label, (0, 20), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

label = "%s: %.4f" % (classes[classId], confidence)
cv.putText(result, label, (0, 60), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

show_img = np.hstack((image1, result))
cv.namedWindow("demo", cv.WINDOW_NORMAL)
cv.imshow("demo", show_img)
cv.waitKey(0)
cv.destroyAllWindows()