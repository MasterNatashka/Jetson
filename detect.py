import cv2
import torch
from ultralytics import YOLO


def main():
    print(torch.cuda.is_available())
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
        (255, 0, 255), (192, 192, 192), (128, 128, 128), (128, 0, 0), (128, 128, 0),
        (0, 128, 0), (128, 0, 128), (0, 128, 128), (0, 0, 128), (72, 61, 139),
        (47, 79, 79), (47, 79, 47), (0, 206, 209), (148, 0, 211), (255, 20, 147)
    ]
    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ok, frame = cap.read()
        print(model.device) # например, cuda:0
        if not ok:
            print("no frame")
            break
        if (cv2.waitKey(40) & 0xFF) == ord('q'):
            print("user abort")
            break
        results = model.predict(frame, stream=True, conf=0.5, verbose=True)
        for res in results:
            for box in res.boxes:
                x1, y1, x2, y2 = [int(c) for c in box.xyxy[0]]
                class_id = int(box.cls[0])
                color = colors[class_id % len(colors)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, 
                    f"{model.names[class_id]} {box.conf[0]:.2f}", 
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 2
                )
        cv2.imshow("vid", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
