import torch
import cv2
import numpy as np
import time
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch.nn.functional as F

torch.set_num_threads(4)

model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

device = "cuda" if torch.cuda.is_available() else "cpu"
device1= "cpu"

processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForDepthEstimation.from_pretrained(model_id)
model.to(device)

model.eval()

cap = cv2.VideoCapture(0)

fov_x=70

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



        print("Intrinsic Matrix:", K)
        print("Shape:", K.shape)
        print("Data type:", K.dtype)
    

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        inputs = processor(images=pil_image, return_tensors="pt")
        inputs = inputs.to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        predicted_depth = outputs.predicted_depth

        print("Before:", predicted_depth.shape)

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
        print("Shape:", colored_depth.shape)
        print("Data type:", colored_depth.dtype)

        if device == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        elapsed_time = end_time - start_time
        fps = 1 / elapsed_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)
        print("Minimum Depth:",min_depth)
        print("Maximum Depth:",max_depth)
        print("Shape:",depth_numpy.shape)
        print("Data type:",depth_numpy.dtype)
        center_x = image_width // 2
        center_y = image_height // 2
        center_depth = depth_numpy[center_y, center_x]
        u=420
        v=340
        Z=depth_numpy[v,u]
        X=((u-cx)*Z/fx)
        Y=((v-cy)*Z/fy)
        print(f"X: {X:.3f} m, Y: {Y:.3f} m, Z: {Z:.3f} m")
        


        print("Center Depth:", center_depth, "m")

        cv2.circle(frame, (u, v), 5, (0, 0, 255), 2)
        cv2.imshow("Live Webcam", frame)
        cv2.imshow("Live Depth Map", colored_depth)

cap.release()
cv2.destroyAllWindows()