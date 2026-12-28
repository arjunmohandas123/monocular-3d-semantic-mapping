from ultralytics import YOLO
import torch
import cv2
import numpy as np
import time
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch.nn.functional as F

torch.set_num_threads(4)
yolo_model = YOLO("yolo11n.pt")
model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

device = "cuda" if torch.cuda.is_available() else "cpu"
device1= "cpu"

processor = AutoImageProcessor.from_pretrained(model_id)
depth_model = AutoModelForDepthEstimation.from_pretrained(model_id)
depth_model.to(device)

fov_x=70

depth_model.eval()

cap = cv2.VideoCapture(0)

while True:
    start_time = time.perf_counter()

    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if ret:
        image_height, image_width, channels = frame.shape
        fx = (image_width / (2 * np.tan(np.deg2rad(fov_x) / 2)))
        fy=fx
        cx=image_width/2
        cy=image_height/2
        K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
        ])

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        inputs = processor(images=pil_image, return_tensors="pt")
        inputs = inputs.to(device)

        with torch.no_grad():
            outputs = depth_model(**inputs)

        predicted_depth = outputs.predicted_depth


        predicted_depth = predicted_depth.unsqueeze(1)
        resized_depth = F.interpolate(predicted_depth,size=(image_height, image_width),mode="bicubic",align_corners=False)
        depth_map= resized_depth.squeeze()
        array=depth_map.to(device1)
        depth_numpy=array.numpy()
        min_depth=np.min(depth_numpy)
        max_depth=np.max(depth_numpy)
        if max_depth > min_depth:
                normalized_depth= ((depth_numpy-min_depth)/(max_depth-min_depth))
        else:
            normalized_depth= np.zeros_like(depth_numpy)

        normalized_depth=normalized_depth*255
        depth_uint8=np.uint8(normalized_depth)

        colored_depth=cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)

        yolo_results = yolo_model.predict(frame, device=0, conf=0.25,verbose=False)
        
        
        for result in yolo_results:
            for box in result.boxes:
        
                coordinates = box.xyxy[0].tolist()

                x_min, y_min, x_max, y_max = coordinates
                u = (x_min + x_max) / 2
                v = (y_min + y_max) / 2
                width = x_max - x_min
                height = y_max - y_min
                area = width * height
                coverage = (area / (image_height * image_width)) * 100
                conv_x = max(0,min(image_width - 1,int(u)))
                conv_y = max(0,min(image_height -1,int(v)))


                

                radius = 2

                x_start = max(0, conv_x - radius)
                x_end = min(image_width, conv_x + radius + 1)

                y_start = max(0, conv_y - radius)
                y_end = min(image_height, conv_y + radius + 1)

                region = depth_numpy[y_start:y_end, x_start:x_end]
                median_depth=np.median(region)

                cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)

                class_id = int(box.cls.item())
                confidence = box.conf.item()
                conf_percent = round(confidence * 100, 2)
                class_name =yolo_model.names[class_id]
                org = (int(x_min), int(y_min) - 10)
                object_depth = median_depth
                Z=object_depth
                X=(((conv_x-cx)*Z)/fx)
                Y=(((conv_y-cy)*Z)/fy)

                label = f"{class_name} {conf_percent:.1f}% XYZ: ({X:.2f}, {Y:.2f}, {Z:.2f}) m"


                cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.circle(frame, (conv_x,conv_y), 3, (255,0,0),3)
                


        if device == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        elapsed_time = end_time - start_time
        fps = 1 / elapsed_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)

        cv2.imshow("Live Webcam", frame)
        cv2.imshow("Live Depth Map", colored_depth)

cap.release()
cv2.destroyAllWindows()