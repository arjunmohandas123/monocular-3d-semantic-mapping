from ultralytics import YOLO
import cv2
import time

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

while True:
    start_time = time.perf_counter()
    ret, frame = cap.read()
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if ret:
        results = model.predict(frame, device=0, conf=0.25)

        image_height, image_width, channels = frame.shape

        for result in results:
            for box in result.boxes:

                coordinates = box.xyxy[0].tolist()

                x_min, y_min, x_max, y_max = coordinates
                u = (x_min + x_max) / 2
                v = (y_min + y_max) / 2
                width = x_max - x_min
                height = y_max - y_min
                area = width * height
                coverage = (area / (image_height * image_width)) * 100
                conv_x = int(u)
                conv_y = int(v)

                cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)

                class_id = int(box.cls.item())
                confidence = box.conf.item()
                conf_percent = round(confidence * 100, 2)
                class_name = model.names[class_id]
                org = (int(x_min), int(y_min) - 10)
                label = f"{class_name} {conf_percent:.2f}%"

                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.circle(frame, (int(u),int(v)), 3, (255,0,0),3)

                print("Object:", class_name)
                print("Class ID:", class_id)
                print("Coordinates:", coordinates)
                print("Confidence:", confidence)
                print("Centre:", (u, v))
                print("Width:", width)
                print("Height:", height)
                print("Area:", area)
                print("Confidence Percent:", conf_percent)
                print("Image Width:", image_width)
                print("Image Height:", image_height)
                print("Coverage:", coverage)
                print("Converted:", (conv_x, conv_y))
                print("----------------------")

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        fps = 1 / elapsed_time
        print(f"FPS: {fps:.2f}")
        cv2.putText(frame, f"FPS:{fps:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Live Webcam", frame)
       

cap.release()
cv2.destroyAllWindows()