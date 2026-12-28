import cv2
import torch
import numpy as np
import time
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch.nn.functional as F

torch.set_num_threads(4)

# ORB initialization
model = cv2.ORB_create(nfeatures=1000)

# Metric depth model initialization
model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

device = "cuda" if torch.cuda.is_available() else "cpu"
device1 = "cpu"

processor = AutoImageProcessor.from_pretrained(model_id)
model_depth = AutoModelForDepthEstimation.from_pretrained(model_id)
model_depth.to(device)
model_depth.eval()

# Camera initialization
fov_x = 70
cap = cv2.VideoCapture(0)

# Feature matcher initialization
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, True)

# Previous frame variables
prev_keypoints = None
prev_descriptors = None
prev_frame = None
prev_depth = None

while True:

    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if ret:

        # Camera intrinsics
        image_height, image_width, channels = frame.shape

        fx = image_width / (2 * np.tan(np.deg2rad(fov_x) / 2))
        fy = fx
        cx = image_width / 2
        cy = image_height / 2

        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        # Metric depth estimation
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        inputs = processor(images=pil_image, return_tensors="pt")
        inputs = inputs.to(device)

        with torch.no_grad():
            outputs = model_depth(**inputs)

        predicted_depth = outputs.predicted_depth
        predicted_depth = predicted_depth.unsqueeze(1)

        resized_depth = F.interpolate(
            predicted_depth,
            size=(image_height, image_width),
            mode="bicubic",
            align_corners=False
        )

        depth_map = resized_depth.squeeze()
        array = depth_map.to(device1)
        depth_numpy = array.numpy()

        print("Metric Depth Shape:", depth_numpy.shape)

        # ORB feature extraction
        gray_scale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        keypoints, descriptors = model.detectAndCompute(
            gray_scale, None
        )

        # Feature matching
        if prev_descriptors is not None and descriptors is not None:

            matches = matcher.match(prev_descriptors, descriptors)

            sorted_matches = sorted(
                matches, key=lambda x: x.distance
            )

            good_matches = sorted_matches[:50]

            # Extract matched pixel coordinates
            prev_points = []
            curr_points = []

            for match in good_matches:

                prev_points.append(
                    prev_keypoints[match.queryIdx].pt
                )

                curr_points.append(
                    keypoints[match.trainIdx].pt
                )

            prev_points = np.array(
                prev_points, dtype=np.float32
            ).reshape(-1, 2)

            curr_points = np.array(
                curr_points, dtype=np.float32
            ).reshape(-1, 2)

            print("Previous Points Shape:", prev_points.shape)
            print("Current Points Shape:", curr_points.shape)
            print("Total Matches:", len(matches))
            print("Selected Matches:", len(good_matches))

            # Feature matching visualization
            matched_image = cv2.drawMatches(
                prev_frame, prev_keypoints,
                frame, keypoints,
                good_matches, None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

            cv2.imshow("Feature Matching", matched_image)

        print("Number of Keypoints:", len(keypoints))

        if descriptors is not None:
            print("Descriptor Shape:", descriptors.shape)
            print("Descriptor Data type:", descriptors.dtype)

        # ORB keypoint visualization
        output_image = cv2.drawKeypoints(
            frame, keypoints, None,
            (0, 255, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Update previous frame variables
        prev_keypoints = keypoints
        prev_descriptors = descriptors
        prev_frame = frame.copy()
        prev_depth = depth_numpy.copy()

        cv2.imshow("ORB Feature Detection", output_image)

cap.release()
cv2.destroyAllWindows()