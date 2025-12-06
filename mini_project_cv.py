import cv2
import numpy as np

def main():
    cap = cv2.VideoCapture(0)  # افتح الويب كام

    if not cap.isOpened():
        print("Cannot open camera")
        return

    sigma = 1.0
    ksize = 5
    mode = 'o'  # نبدأ بالأوريجنال

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame")
            break

        # frame ملون
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Gaussian blur للفلاتر بس
        blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)

        # اختار الإخراج حسب الزر
        if mode == 'o':
            # original frame ملون من غير blur
            out = frame

        elif mode == 'x':
            sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            out = cv2.convertScaleAbs(sobelx)

        elif mode == 'y':
            sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            out = cv2.convertScaleAbs(sobely)

        elif mode == 'm':
            sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            mag = np.sqrt(sobelx**2 + sobely**2)
            mag = (mag / (mag.max() + 1e-6) * 255).astype(np.uint8)
            out = mag

        elif mode == 's':
            sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            mag = np.sqrt(sobelx**2 + sobely**2)
            mag = (mag / (mag.max() + 1e-6) * 255).astype(np.uint8)
            _, thresh = cv2.threshold(mag, 50, 255, cv2.THRESH_BINARY)
            out = thresh

        elif mode == '1':
            log_blur = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
            lap = cv2.Laplacian(log_blur, cv2.CV_64F)
            out = cv2.convertScaleAbs(lap)
        else:
            out = blurred

        cv2.imshow('Output', out)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('o'):
            mode = 'o'   # original ملون
        elif key == ord('x'):
            mode = 'x'   # Sobel x
        elif key == ord('y'):
            mode = 'y'   # Sobel y
        elif key == ord('m'):
            mode = 'm'   # magnitude
        elif key == ord('s'):
            mode = 's'   # Sobel + threshold (bonus)
        elif key == ord('1'):
            mode = '1'   # LoG
        elif key == ord('+'):
            sigma += 0.5
            print("sigma:", sigma)
        elif key == ord('-'):
            sigma = max(0.5, sigma - 0.5)
            print("sigma:", sigma)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
