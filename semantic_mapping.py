import json
import matplotlib.pyplot as plt
from ultralytics import YOLO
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

# YOLO initialization
yolo_model = YOLO("yolo11n.pt")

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

semantic_map=[]
next_unique_id=0
association_threshold=1.0

camera_trajectory = [[0.0, 0.0, 0.0]]
# Performance benchmarking (milliseconds)
depth_times = []
yolo_times = []
orb_times = []
pose_times = []
mapping_times = []
frame_times = []
cycle_times = []
frame_count = 0
warmup_frames = 20

def sync_gpu():
    if device == "cuda":
        torch.cuda.synchronize()

while True:
    cycle_start = time.perf_counter()

    ret, frame = cap.read()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if ret:
        frame_count += 1
        sync_gpu()
        frame_start = time.perf_counter()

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

        sync_gpu()
        depth_start = time.perf_counter()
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

        sync_gpu()
        depth_ms = (time.perf_counter() - depth_start) * 1000

        orb_start = time.perf_counter()
        # ORB feature extraction
        gray_scale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        keypoints, descriptors = model.detectAndCompute(
            gray_scale, None
        )

        orb_ms = (time.perf_counter() - orb_start) * 1000
        pose_ms = None
        # Feature matching
        if (
            prev_descriptors is not None
            and descriptors is not None
            and prev_depth is not None
        ):

            pose_start = time.perf_counter()
            matches = matcher.match(
                prev_descriptors, descriptors
            )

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

            for previous, current in zip(
                prev_points, curr_points
            ):

                u, v = previous

                if not (
                    0 <= u < prev_depth.shape[1]
                    and 0 <= v < prev_depth.shape[0]
                ):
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

                    print("Inliers:", len(inliers))

                    inlier_ratio = len(inliers) / len(object_points)

                    print(
                        f"Inlier Ratio: {inlier_ratio * 100:.2f}%"
                    )

                    # Inlier-based pose acceptance
                    if (
                        len(inliers) >= min_inliers
                        and inlier_ratio >= min_inlier_ratio
                    ):

                        # Rodrigues transformation
                        rotation_matrix, _ = cv2.Rodrigues(rvec)

                        rad = np.linalg.norm(rvec)
                        deg = np.rad2deg(rad)

                        print(
                            f"Relative Rotation Angle: "
                            f"{deg:.6f} degrees"
                        )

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

                        camera_trajectory.append(camera_position.tolist())

                        # Calculate displacement from origin
                        displacement = np.linalg.norm(
                            camera_position
                        )

                        # Mark pose as valid
                        pose_valid = True

                        print(
                            f"Camera Position: "
                            f"X={camera_position[0]:.4f} m, "
                            f"Y={camera_position[1]:.4f} m, "
                            f"Z={camera_position[2]:.4f} m"
                        )

                        print(
                            f"Displacement: {displacement:.4f} m"
                        )

                    else:

                        print(
                            "Pose Rejected - Insufficient Inliers"
                        )

                else:

                    print("PnP Estimation Failed")

            else:

                print("Insufficient 3D-2D Correspondences")

            pose_ms = (time.perf_counter() - pose_start) * 1000
            # Feature matching visualization
            matched_image = cv2.drawMatches(
                prev_frame,
                prev_keypoints,
                frame,
                keypoints,
                good_matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

            cv2.imshow("Feature Matching", matched_image)

        sync_gpu()
        yolo_start = time.perf_counter()
        # YOLO inference
        yolo_results = yolo_model.predict(
            frame,
            device=0,
            conf=0.25,
            verbose=False,iou=0.3
        )

        sync_gpu()
        yolo_ms = (time.perf_counter() - yolo_start) * 1000
        mapping_start = time.perf_counter()
        # Create separate image for object visualization
        display_frame = frame.copy()

        used_object_ids = set()

        # Extract detected object information
        for result in yolo_results:

            for box in result.boxes:

                coordinates = box.xyxy[0].tolist()

                x_min, y_min, x_max, y_max = coordinates

                # Bounding box center
                u = (x_min + x_max) / 2
                v = (y_min + y_max) / 2

                # Bounding box dimensions
                width = x_max - x_min
                height = y_max - y_min

                area = width * height

                coverage = (
                    area / (image_height * image_width)
                ) * 100

                # Convert center coordinates to valid pixel indices
                conv_x = max(
                    0, min(image_width - 1, int(u))
                )

                conv_y = max(
                    0, min(image_height - 1, int(v))
                )

                # Extract local depth region
                radius = 2

                x_start = max(0, conv_x - radius)
                x_end = min(image_width, conv_x + radius + 1)

                y_start = max(0, conv_y - radius)
                y_end = min(image_height, conv_y + radius + 1)

                region = depth_numpy[
                    y_start:y_end,
                    x_start:x_end
                ]

                valid_depths = region[np.isfinite(region) & (region > 0)]

                if valid_depths.size == 0:
                    continue

                median_depth = np.median(valid_depths)

                # Extract class and confidence
                class_id = int(box.cls.item())
                confidence = box.conf.item()

                conf_percent = round(confidence * 100, 2)

                class_name = yolo_model.names[class_id]

                # Object depth
                object_depth = median_depth

                # 3D backprojection
                Z = object_depth
                X = ((conv_x - cx) * Z) / fx
                Y = ((conv_y - cy) * Z) / fy

                object_camera = np.array([X, Y, Z, 1])

                if pose_valid:
                    object_world = camera_pose @ object_camera
                    object_world_position = object_world[:3]

                    print(f"Object: {class_name}")
                    print(f"Camera Coordinates: {object_camera[:3]}")
                    print(f"World Coordinates: {object_world_position}")

                    if class_name != "person":
                        matched_object = None
                        min_distance = float("inf")

                        for mapped_object in semantic_map:
                            if mapped_object["class"] == class_name and mapped_object["id"] not in used_object_ids:
                                print("Position",mapped_object["position"])
                                distance=np.linalg.norm(object_world_position-mapped_object["position"])
                                if distance <= association_threshold and distance < min_distance:
                                    min_distance=distance
                                    matched_object=mapped_object
                                    print("Distance",distance)



                        if matched_object is None:
                            new_object = {
                            "id": next_unique_id,
                            "class": class_name,
                            "position": object_world_position.copy(),
                            "confidence": confidence,
                            "observations": 1
                        }

                            semantic_map.append(new_object)
                            used_object_ids.add(new_object["id"])
                            next_unique_id += 1
                        else:
                            old_position = matched_object["position"]
                            observation_count=matched_object["observations"]

                            updated_position= (((observation_count * old_position)+object_world_position)/(observation_count+1))
                            matched_object["position"]=updated_position
                            matched_object["observations"]+=1

                            updated_confidence = ((observation_count * matched_object["confidence"] + confidence)/ (observation_count + 1))

                            matched_object["confidence"] = updated_confidence
                            used_object_ids.add(matched_object["id"])




                

                # Draw bounding box
                cv2.rectangle(
                    display_frame,
                    (int(x_min), int(y_min)),
                    (int(x_max), int(y_max)),
                    (0, 255, 0),
                    2
                )

                # Label position
                org_class = (int(x_min), int(y_min) - 50)
                org_camera = (int(x_min), int(y_min) - 30)
                org_world = (int(x_min), int(y_min) - 10)

                # Object label with camera-relative coordinates
                class_label = f"{class_name} {conf_percent:.1f}%"

                camera_label = f"Camera: ({X:.2f}, {Y:.2f}, {Z:.2f}) m"
                if pose_valid:
                    X_w, Y_w, Z_w = object_world_position
                    world_label = f"World: ({X_w:.2f}, {Y_w:.2f}, {Z_w:.2f}) m"
                else:
                    world_label = "World: Tracking unavailable"

                cv2.putText(display_frame,class_label,org_class,cv2.FONT_HERSHEY_SIMPLEX,0.45,(0, 255, 0),1)
                cv2.putText(display_frame,camera_label,org_camera,cv2.FONT_HERSHEY_SIMPLEX,0.45,(255, 255, 0),1)
                cv2.putText(display_frame,world_label,org_world,cv2.FONT_HERSHEY_SIMPLEX,0.45,(0, 255,255),1)

                # Draw bounding box center
                cv2.circle(
                    display_frame,
                    (conv_x, conv_y),
                    3,
                    (255, 0, 0),
                    3
                )


        sync_gpu()
        mapping_ms = (time.perf_counter() - mapping_start) * 1000

        print("\n========== SEMANTIC MAP ==========")
        print("Total mapped objects:", len(semantic_map))

        for mapped_object in semantic_map:
            print(mapped_object)

        print("==================================")
        # ORB keypoint visualization
        output_image = cv2.drawKeypoints(
            frame,
            keypoints,
            None,
            (0, 255, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Conditionally update previous frame variables
        if descriptors is not None and (
            prev_descriptors is None or pose_valid
        ):

            if prev_descriptors is None:

                print("World Origin Initialized")

            prev_keypoints = keypoints
            prev_descriptors = descriptors
            prev_frame = frame.copy()
            prev_depth = depth_numpy.copy()

            print("Reference Frame Updated")

        else:

            print(
                "Tracking Failed - Previous Reference Retained"
            )

        print("-" * 60)

        # Display visualization windows
        cv2.imshow("ORB Feature Detection", output_image)

        cv2.imshow("Object Detection", display_frame)

        sync_gpu()
        frame_ms = (time.perf_counter() - frame_start) * 1000
        cycle_ms = (time.perf_counter() - cycle_start) * 1000
        if frame_count > warmup_frames:
            depth_times.append(depth_ms)
            yolo_times.append(yolo_ms)
            orb_times.append(orb_ms)
            if pose_ms is not None:
                pose_times.append(pose_ms)
            mapping_times.append(mapping_ms)
            frame_times.append(frame_ms)
            cycle_times.append(cycle_ms)

cap.release()
cv2.destroyAllWindows()

# Summarize measured latencies after camera processing ends.
def summarize(values):
    if not values:
        return None
    return {
        "samples": len(values),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "std_ms": float(np.std(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }

benchmark = {
    "warmup_frames": warmup_frames,
    "processed_frames": frame_count,
    "measured_frames": len(frame_times),
    "stages": {
        "depth": summarize(depth_times),
        "yolo": summarize(yolo_times),
        "orb": summarize(orb_times),
        "pose_attempt": summarize(pose_times),
        "object_processing_and_annotation": summarize(mapping_times),
        "pipeline": summarize(frame_times),
        "capture_and_pipeline": summarize(cycle_times),
    },
    "pipeline_fps": 1000 / float(np.mean(frame_times)) if frame_times else None,
    "successful_cycle_fps": 1000 / float(np.mean(cycle_times)) if cycle_times else None,
}
print("\n========== PERFORMANCE BENCHMARK ==========")
print(json.dumps(benchmark, indent=4))
with open("benchmark_results.json", "w", encoding="utf-8") as file:
    json.dump(benchmark, file, indent=4)

export_map = []

for mapped_object in semantic_map:
    export_object = {
        "id": mapped_object["id"],
        "class": mapped_object["class"],
        "position": mapped_object["position"].tolist(),
        "confidence": mapped_object["confidence"],
        "observations": mapped_object["observations"]
    }

    export_map.append(export_object)

with open("semantic_map.json", "w") as file:
    json.dump(export_map, file, indent=4)

print("Semantic map exported successfully")
with open("camera_trajectory.json", "w") as file:
    json.dump(camera_trajectory, file, indent=4)


fig=plt.figure()
ax= fig.add_subplot(111, projection="3d")
camera_x, camera_y, camera_z = camera_pose[:3, 3]
for mapped_object in semantic_map:
    x, y, z = mapped_object["position"]
    class_name = mapped_object["class"]
    object_id = mapped_object["id"]

    print(x, y, z, class_name, object_id)
    ax.scatter(x, y, z, c="blue", s=50, marker="o")
    ax.text(x, y, z, f"{class_name} (ID: {object_id})",
        fontsize=10, color="black")
ax.set_xlabel("X - Right (m)")
ax.set_ylabel("Y - Down (m)")
ax.set_zlabel("Z - Forward (m)")
ax.set_title("Monocular 3D Semantic Map")
ax.scatter(0, 0, 0, c="green", s=100, marker="^")
ax.text(0, 0, 0, "Initial Camera", color="green")

# Final camera position
ax.scatter(camera_x, camera_y, camera_z,
           c="red", s=100, marker="^")

ax.text(camera_x, camera_y, camera_z,
        "Final Camera", color="red")

plt.savefig("semantic_map.png", dpi=300, bbox_inches="tight")
plt.show()