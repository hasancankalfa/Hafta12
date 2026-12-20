
import cv2 as cv
import numpy as np

src = cv.imread("qrkod.png")  

if src is None:
    raise SystemExit("qrkod.png bulunamadı")

gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)  

qrcoder = cv.QRCodeDetector()  

codeinfo, points, straight_qrcode = qrcoder.detectAndDecode(gray)

if points is None:
    raise SystemExit("QR kod bulunamadı")

print(points)

result = np.copy(src) 

cv.drawContours(result, [np.int32(points)], 0, (0, 0, 255), 2)

print("QR kod bilgisi:\n%s" % codeinfo)

cv.imshow("result", result)
cv.waitKey(0)

cv.imwrite("result.jpeg", result)
cv.destroyAllWindows()