# Monocular 3D Semantic Mapping

A real-time robotics perception and semantic mapping prototype that estimates camera motion, localizes detected objects in 3D space, and constructs a persistent semantic landmark map using a single RGB camera.

The project combines deep learning-based perception with classical computer vision and geometric robotics algorithms, without requiring a physical depth sensor, LiDAR or an IMU.

## Project Overview

The objective of this project is to investigate how monocular visual perception can be used to construct a semantically meaningful representation of an indoor environment.

The system integrates YOLO11 for object detection, Depth Anything V2 for metric depth estimation, and ORB-based visual odometry for camera pose estimation. Detected objects are projected into three-dimensional camera coordinates and subsequently transformed into a common world coordinate system.

A class-aware data association mechanism maintains persistent object identities and incrementally updates landmark positions across consecutive observations.

## Key Features

- Real-time object detection using YOLO11n.
- Monocular metric depth estimation using Depth Anything V2.
- Robust local depth sampling using a 5 × 5 median filter.
- 3D backprojection using estimated camera intrinsics.
- ORB feature extraction and Hamming-distance feature matching.
- Camera motion estimation using PnP-RANSAC.
- Camera pose accumulation using homogeneous transformations.
- Camera-to-world coordinate transformation.
- Class-aware nearest-neighbor landmark association.
- Unique landmark identities and observation tracking.
- Incremental landmark position and confidence averaging.
- Person-class exclusion from the static semantic map.
- 3D semantic map and camera trajectory visualization.
- JSON data export and terminal-based diagnostic logging.

## System Architecture

![System Architecture](assets/system_architecture.svg)

The perception pipeline consists of three primary components: object detection, metric depth estimation and visual odometry.

The outputs are integrated through geometric transformations and landmark association to construct a persistent, object-level semantic map.

## Methodology

### 1. Object Detection

YOLO11n detects objects from the live RGB image stream. Each detection provides a semantic class, bounding box, confidence score and bounding box center.

### 2. Metric Depth Estimation

Depth Anything V2 Metric Indoor Small estimates metric depth from individual RGB frames.

The predicted depth map is resized to match the original image resolution. A 5 × 5 neighborhood around each bounding box center is used to calculate a median depth value, reducing sensitivity to isolated depth outliers.

### 3. Camera Intrinsics and 3D Backprojection

Camera intrinsics are approximated using an assumed horizontal field of view of 70 degrees.

The estimated depth and pixel coordinates are used to reconstruct the corresponding 3D point in the camera coordinate system.

The coordinate convention follows the OpenCV optical frame:

- X: Right
- Y: Down
- Z: Forward

### 4. Visual Odometry

ORB features are extracted from consecutive reference and current frames. Binary descriptors are matched using Hamming distance, and the 50 best matches are selected.

Metric depth from the reference frame is used to construct 3D–2D correspondences for PnP-RANSAC.

Pose estimates are accepted based on the number and proportion of inliers. Accepted transformations are inverted and accumulated to estimate the camera pose relative to the initial world origin.

### 5. World Coordinate Transformation

Detected object positions are transformed from the current camera coordinate system into the world coordinate system using the accumulated camera pose.

The world coordinate system is initialized at the beginning of each mapping session.

### 6. Persistent Semantic Mapping

Each semantic landmark contains:

- Unique object ID
- Semantic class
- Estimated 3D world position
- Average detection confidence
- Number of observations

Landmark association uses class consistency and Euclidean distance. A maximum association distance of 1.0 m is used in the current prototype.

Each existing landmark can be associated with at most one detection per frame.

Repeated observations update the landmark position and confidence through cumulative averaging.

## Algorithm Configuration

| Parameter | Value |
|---|---:|
| YOLO model | YOLO11n |
| Detection confidence threshold | 0.25 |
| NMS IoU threshold | 0.30 |
| Depth model | Depth Anything V2 Metric Indoor Small |
| Depth sampling window | 5 × 5 |
| Assumed horizontal FOV | 70° |
| Maximum ORB features | 1000 |
| Selected feature matches | 50 |
| PnP-RANSAC iterations | 100 |
| Reprojection error threshold | 3 pixels |
| RANSAC confidence | 0.99 |
| Minimum accepted inliers | 15 |
| Minimum inlier ratio | 0.50 |
| Landmark association threshold | 1.0 m |

## Experimental Results

The system was evaluated using stationary-camera experiments and indoor camera-motion experiments involving translation and rotation.

### Stationary Camera Evaluation

| Metric | Result |
|---|---:|
| Accepted pose estimates | 65 |
| PnP inlier ratio | 100% |
| Estimated displacement | 2.8 mm |

The stationary-camera experiment demonstrated low apparent camera displacement under the tested conditions. However, fluctuations in individual object position estimates were observed despite the stable estimated camera pose.

### Landmark Association Evaluation

| NMS IoU threshold | Association threshold | Bed landmarks |
|---|---:|---:|
| Default | 0.5 m | 2 |
| 0.30 | 0.5 m | 2 |
| 0.30 | 1.0 m | 1 |

Increasing the association threshold reduced landmark fragmentation in a stationary-camera experiment involving one physical bed.

The final configuration maintained a single bed landmark across 23 observations during that experiment. This improvement does not guarantee correct association in environments containing multiple nearby objects of the same class.

### Camera Motion Evaluation

The following results were obtained during an indoor experiment involving unmeasured forward and lateral camera translation.

| Metric | Result |
|---|---:|
| Accepted pose estimates | 312 |
| Mean PnP inlier ratio | 96.47% |
| PnP success rate | 100% |
| Recorded tracking failures | 0 |
| Estimated final displacement | 0.643 m |
| Total semantic landmarks | 11 |
| Total landmark observations | 193 |

The experiment demonstrated successful execution of the complete mapping pipeline. Duplicate landmarks, semantic misclassifications and potential camera pose drift were also observed.

Since ground-truth camera motion was not measured, these results do not establish absolute localization accuracy.

## Semantic Map Visualization

![Semantic Map](experiments/motion_test_02/semantic_map.png)

The visualization represents estimated semantic landmark positions, object identities and camera motion in a common three-dimensional coordinate system.

The map is a sparse object-level representation rather than a dense point cloud or occupancy map.

### Recorded Experiment Data

The following files are available for the second motion experiment:

- [Semantic map JSON](experiments/motion_test_02/semantic_map.json)
- [Camera trajectory JSON](experiments/motion_test_02/camera_trajectory.json)
- [Terminal diagnostics](experiments/motion_test_02/terminal_log.txt)
- [3D visualization](experiments/motion_test_02/semantic_map.png)

## Repository Structure

| File | Description |
|---|---|
| semantic_mapping.py | Complete semantic mapping pipeline |
| camera_pose.py | Visual odometry development |
| object_detection.py | Real-time object detection |
| depth_estimation.py | Monocular relative depth estimation |
| metric_depth.py | Metric depth estimation |
| integrated_perception.py | Object detection and depth integration |
| metric_perception.py | Metric 3D object localization |
| world_transform_test.py | Coordinate transformation validation |
| assets/ | Architecture and visualization assets |
| docs/ | Technical documentation |
| experiments/ | Recorded experimental results |
| requirements.txt | Python dependencies |

The individual development scripts are retained to demonstrate the incremental implementation and validation of the complete system.

## Installation

### Clone the repository

```bash
git clone https://github.com/arjunmohandas123/monocular-3d-semantic-mapping.git
cd monocular-3d-semantic-mapping
```

### Create a Python environment

```bash
conda create -n semantic_mapping python=3.11
conda activate semantic_mapping
```

### Install PyTorch

Install a CUDA-enabled PyTorch and Torchvision build compatible with your NVIDIA GPU and driver using the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

The current implementation uses CUDA device 0 for YOLO inference and was tested with an NVIDIA GPU.

### Install remaining dependencies

```bash
pip install -r requirements.txt
```

Pretrained model weights are not included in the repository. An internet connection may be required during the first execution to download the models.

## Running the Application

```bash
python semantic_mapping.py
```

The application uses the default webcam and displays object detection and visual feature matching results.

Press `q` to terminate the live mapping session and display the final semantic map.

To capture terminal diagnostics using Windows PowerShell:

```powershell
cmd /c "python -u semantic_mapping.py 2>&1" | Tee-Object -FilePath terminal_log.txt
```

## Tested Hardware

| Component | Specification |
|---|---|
| Laptop | ASUS ROG Strix G16 |
| Processor | Intel Core i7-13650HX |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| RAM | 16 GB |
| Operating system | Windows 11 |
| Sensor | Integrated RGB webcam |

## Tested Software Environment

| Software | Version |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| Ultralytics | 8.4.257 |
| OpenCV | 5.1.0.95 |
| NumPy | 2.4.6 |
| Pillow | 13.0.0 |
| Transformers | 5.27.1 |
| Matplotlib | 3.11.2 |
| PyTorch CUDA build | 12.8 |

## Performance Benchmark

The complete monocular 3D semantic mapping pipeline was benchmarked on an NVIDIA RTX 4060 Laptop GPU with 8 GB VRAM.

| Metric | Measured performance |
|---|---:|
| Evaluated frames | 766 |
| Mean depth estimation latency | 45.57 ms |
| Mean object detection latency | 10.41 ms |
| Mean pipeline latency | 75.25 ms |
| Pipeline throughput | 13.29 FPS |
| Throughput including camera acquisition | 11.80 FPS |

Metric depth estimation accounted for approximately 60.6% of the total pipeline processing time, making it the primary computational bottleneck.

For detailed methodology, latency distributions and limitations, refer to:

- [Performance Benchmark](docs/performance_benchmark.md)
- [Raw Benchmark Results](experiments/benchmark_01/benchmark_results.json)

## Current Limitations

- Camera intrinsics are approximated rather than calibrated.
- Monocular depth estimates may contain scale errors and temporal fluctuations.
- Bounding box instability affects estimated object positions.
- Visual odometry is sensitive to dynamic objects, occlusions and incorrect feature correspondences.
- Fixed-distance landmark association can produce duplicate landmarks or merge nearby objects.
- Object detection is limited to the pretrained model's semantic classes.
- Loop closure and global pose optimization are not implemented.
- Absolute localization accuracy has not been validated against ground truth.

## Future Improvements

- Camera calibration and lens distortion correction.
- Instance segmentation-based depth sampling.
- Temporal object tracking using ByteTrack or BoT-SORT.
- Dynamic feature masking for visual odometry.
- Keyframe-based tracking recovery.
- Uncertainty-aware landmark association.
- Landmark merging and confirmation mechanisms.
- Loop closure and pose graph optimization.
- Quantitative evaluation using ground-truth trajectories.
- ROS 2 integration for mobile robotic platforms.
- Interactive browser-based semantic map and trajectory viewer.

## Technical Documentation

- [Mathematical Foundations](docs/mathematical_foundations.md)
- [Experimental Evaluation](docs/experimental_evaluation.md)
- [Limitations and Future Improvements](docs/limitations.md)

## References

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)

## AI Assistance and Development Transparency

*The system architecture diagram was generated using AI assistance based on the implemented perception and mapping pipeline.*

AI tools (ChatGPT) were used during selected stages of this project to assist with code refinement and debugging.

## Author

**Arjun Mohandas**

M.Sc. AI-Driven Mechatronics and Robotics  
Leibniz University Hannover, Germany

Research interests: mobile robotics, autonomous navigation, visual perception, SLAM, sensor fusion and robot learning.

## Project Status

Functional research and engineering prototype. The core perception, visual odometry, semantic mapping, visualization and data export pipelines are implemented. Further development will focus on robustness, localization accuracy and interactive visualization.