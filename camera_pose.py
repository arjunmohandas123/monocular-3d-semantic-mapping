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

# Initialize accumulated camera pose
camera_pose = np.eye(4)

# Pose acceptance thresholds
min_inliers = 15
min_inlier_ratio = 0.5

while True:

    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if ret:

        # Reset pose validity for each frame
        pose_valid = False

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

        # print("Metric Depth Shape:", depth_numpy.shape)

        # ORB feature extraction
        gray_scale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        keypoints, descriptors = model.detectAndCompute(
            gray_scale, None
        )

        # Feature matching
        if prev_descriptors is not None and descriptors is not None and prev_depth is not None:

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

            # Generate 3D-2D correspondences
            object_points = []
            image_points = []

            for previous, current in zip(prev_points, curr_points):

                u, v = previous

                if not (0 <= u < prev_depth.shape[1] and
                        0 <= v < prev_depth.shape[0]):
                    continue

                Z = prev_depth[int(v), int(u)]

                if not np.isfinite(Z) or Z <= 0:
                    continue

                X = ((u - cx) * Z) / fx
                Y = ((v - cy) * Z) / fy

                object_points.append([X, Y, Z])
                image_points.append(current)

            object_points = np.array(
                object_points, dtype=np.float32
            ).reshape(-1, 3)

            image_points = np.array(
                image_points, dtype=np.float32
            ).reshape(-1, 2)

            # PnP RANSAC
            if len(object_points) >= 6:

                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    object_points,
                    image_points,
                    K,
                    None,
                    iterationsCount=100,
                    reprojectionError=3.0,
                    confidence=0.99
                )

                print("Success:", success)

                if success is True and inliers is not None:

                    # print("Rvec:", rvec)
                    # print("tvec:", tvec)

                    print("Inliers:", len(inliers))

                    inlier_ratio = len(inliers) / len(object_points)

                    print(f"Inlier Ratio: {inlier_ratio * 100:.2f}%")

                    # Inlier-based pose acceptance
                    if len(inliers) >= min_inliers and inlier_ratio >= min_inlier_ratio:

                        # Rodrigues transformation
                        rotation_matrix, _ = cv2.Rodrigues(rvec)

                        rad = np.linalg.norm(rvec)
                        deg = np.rad2deg(rad)

                        # print("Rotation Matrix:", rotation_matrix)
                        # print("Rotation Matrix Shape:", rotation_matrix.shape)

                        print(f"Relative Rotation Angle: {deg:.6f} degrees")

                        # Homogeneous transformation
                        T = np.eye(4)

                        T[:3, :3] = rotation_matrix
                        T[:3, 3] = tvec.flatten()

                        # Inverse transformation
                        T_inverse = np.linalg.inv(T)

                        # Camera pose accumulation
                        camera_pose = camera_pose @ T_inverse

                        # Extract world position
                        camera_position = camera_pose[:3, 3]

                        # Calculate displacement from origin
                        displacement = np.linalg.norm(camera_position)

                        # Mark pose as valid
                        pose_valid = True

                        # print("Camera Pose:", camera_pose)
                        # print("Camera Position:", camera_position)

                        print(
                            f"Camera Position: "
                            f"X={camera_position[0]:.4f} m, "
                            f"Y={camera_position[1]:.4f} m, "
                            f"Z={camera_position[2]:.4f} m"
                        )

                        print(f"Displacement: {displacement:.4f} m")

                        # print("Inverse Matrix:", T_inverse)
                        # print("Inverse Matrix Shape:", T_inverse.shape)

                        # Verify inverse transformation
                        # identity_check = T @ T_inverse
                        # print("Identity Check:", identity_check)

                    else:

                        print("Pose Rejected - Insufficient Inliers")

                else:

                    print("PnP Estimation Failed")

            else:

                print("Insufficient 3D-2D Correspondences")

            # print("Object Points Shape:", object_points.shape)
            # print("Image Points Shape:", image_points.shape)
            # print("Previous Points Shape:", prev_points.shape)
            # print("Current Points Shape:", curr_points.shape)
            # print("Total Matches:", len(matches))
            # print("Selected Matches:", len(good_matches))

            # Feature matching visualization
            matched_image = cv2.drawMatches(
                prev_frame, prev_keypoints,
                frame, keypoints,
                good_matches, None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

            cv2.imshow("Feature Matching", matched_image)

        # print("Number of Keypoints:", len(keypoints))

        # if descriptors is not None:
        #     print("Descriptor Shape:", descriptors.shape)
        #     print("Descriptor Data type:", descriptors.dtype)

        # ORB keypoint visualization
        output_image = cv2.drawKeypoints(
            frame, keypoints, None,
            (0, 255, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Conditionally update previous frame variables
        if descriptors is not None and (prev_descriptors is None or pose_valid):

            if prev_descriptors is None:
                print("World Origin Initialized")

            prev_keypoints = keypoints
            prev_descriptors = descriptors
            prev_frame = frame.copy()
            prev_depth = depth_numpy.copy()

            print("Reference Frame Updated")

        else:

            print("Tracking Failed - Previous Reference Retained")

        print("-" * 60)

        cv2.imshow("ORB Feature Detection", output_image)

cap.release()
cv2.destroyAllWindows()