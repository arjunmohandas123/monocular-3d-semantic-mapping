# Limitations and Future Improvements

## 1. Overview

The current implementation demonstrates monocular 3D semantic mapping by combining object detection, metric depth estimation, feature-based visual odometry and spatial landmark association.

Although the system successfully generates a persistent semantic map across consecutive frames, several limitations were identified during development and experimental evaluation.

This document discusses these limitations, their potential causes and proposed improvements.

## 2. Camera Calibration

The camera intrinsic matrix is calculated using an assumed horizontal field of view of 70 degrees rather than experimentally calibrated camera parameters.

The implementation also assumes square pixels, a centred principal point and negligible lens distortion.

### Impact

- Errors in 3D backprojection.
- Potential inaccuracies in camera pose estimation.
- Systematic errors in estimated landmark positions.

### Future Improvements

- Perform checkerboard-based camera calibration using OpenCV.
- Estimate actual focal lengths and principal point.
- Estimate radial and tangential distortion coefficients.
- Incorporate distortion correction into the perception pipeline.

## 3. Monocular Depth Estimation

Depth Anything V2 provides estimated metric depth from a single RGB image. Unlike physical depth sensors, these predictions are inferred from learned visual representations.

Depth predictions may vary across consecutive frames, even when the camera and surrounding objects remain stationary.

### Impact

- Inconsistent 3D landmark positions.
- Errors in reconstructed 3D feature correspondences.
- Potential scale and translation errors in visual odometry.
- Reduced reliability near object boundaries and occlusions.

### Future Improvements

- Evaluate depth predictions against measured reference distances.
- Introduce temporal depth filtering.
- Compare different monocular depth estimation architectures.
- Investigate uncertainty-aware depth estimation.
- Compare monocular predictions against RGB-D or stereo camera measurements.

## 4. Bounding Box Instability

During stationary camera experiments, the object detector produced bounding boxes covering different regions of the same physical bed.

Since the current implementation estimates object position using depth measurements around the bounding box centre, variations in bounding box geometry can result in significantly different estimated 3D positions.

Reducing the NMS IoU threshold to 0.3 helped mitigate simultaneous duplicate detections in the subsequent experiment. Increasing the spatial association threshold from 0.5 m to 1.0 m also allowed more observations to be associated with an existing landmark.

However, these changes do not eliminate the underlying bounding box instability.

### Future Improvements

- Temporal bounding box smoothing.
- Integration of object tracking algorithms such as ByteTrack or BoT-SORT.
- Instance segmentation instead of bounding box-based depth sampling.
- Robust depth estimation using object segmentation masks.
- Estimation of object-level 3D spatial extent.

## 5. Landmark Association

The current semantic mapping implementation uses class-aware nearest-neighbour association with a fixed Euclidean distance threshold.

An observation is associated with an existing landmark when its semantic class matches and its estimated position falls within the association threshold.

Although increasing the threshold reduced duplicate landmarks in a stationary experiment, a larger threshold introduces the possibility of incorrectly merging distinct nearby objects belonging to the same semantic class.

### Future Improvements

- Class-dependent association thresholds.
- Mahalanobis distance-based association.
- Landmark position covariance estimation.
- Appearance-based feature matching.
- Global assignment using the Hungarian algorithm.
- Landmark merging and duplicate detection.

## 6. Dynamic Objects

The current implementation excludes detections classified as persons from the persistent semantic map.

However, dynamic objects are not explicitly excluded from the visual odometry feature extraction and matching process.

During an experiment involving a moving handheld object, the system experienced pose estimation failures followed by an estimated camera displacement of approximately 0.97 m, despite the camera being intended to remain stationary.

This demonstrates the potential vulnerability of the current visual odometry approach to dynamic scene content.

### Future Improvements

- Semantic masking of potentially dynamic objects.
- Motion consistency-based feature rejection.
- Optical flow-based dynamic object detection.
- Static and dynamic landmark classification.
- Integration of dynamic scene-aware visual odometry methods.

## 7. Camera Pose Estimation and Drift

Camera pose estimation is performed using ORB feature matching, depth-based 3D reconstruction and PnP with RANSAC.

Relative camera transformations are accumulated to estimate the global camera pose with respect to the initial reference frame.

Errors in individual transformations may accumulate over time.

Although high RANSAC inlier ratios were observed during several experiments, these ratios indicate geometric consistency among feature correspondences and do not independently establish absolute pose accuracy.

### Future Improvements

- Keyframe-based visual odometry.
- Local bundle adjustment.
- Improved feature matching and outlier rejection.
- Pose graph optimization.
- Loop closure detection.
- Visual-inertial sensor fusion.

## 8. Tracking Failure and Recovery

When pose estimation fails or the estimated pose does not satisfy the minimum inlier requirements, the previous valid reference frame is retained.

This prevents rejected transformations from directly updating the accumulated camera pose.

However, if the retained reference frame becomes significantly different from the current camera view, tracking recovery may become difficult.

### Future Improvements

- Maintain a collection of previous keyframes.
- Attempt pose recovery using alternative reference frames.
- Introduce visual place recognition.
- Implement relocalization following tracking failure.

## 9. Semantic Classification Errors

The object detection model may produce incorrect classifications, particularly for visually similar objects, partially visible objects and objects observed from unusual viewpoints.

The experimental semantic maps also contained low-observation landmarks whose semantic validity could not be independently confirmed.

### Future Improvements

- Temporal semantic classification consistency.
- Confidence-based landmark validation.
- Minimum observation requirements before landmark confirmation.
- Fine-tuning the detector using environment-specific datasets.
- Probabilistic semantic label fusion.

## 10. Landmark Position Representation

Each mapped object is represented by a single 3D position, semantic class, unique identifier, average detection confidence and observation count.

The estimated position corresponds to a sampled visible surface region rather than the true geometric centre of the physical object.

Consequently, the current semantic map does not represent complete object geometry.

### Future Improvements

- Object-level 3D bounding boxes.
- Semantic point cloud generation.
- Instance-level 3D reconstruction.
- Voxel-based semantic mapping.
- Object orientation and dimension estimation.

## 11. Landmark Update Strategy

Landmark positions and detection confidence values are updated using cumulative averaging.

While this approach reduces the influence of individual noisy observations, it does not explicitly account for measurement uncertainty, viewing geometry or changing environmental conditions.

The average detection confidence should not be interpreted as a measure of 3D localization accuracy.

### Future Improvements

- Weighted landmark averaging.
- Kalman filter-based landmark estimation.
- Measurement uncertainty propagation.
- Robust statistical estimation.
- Probabilistic landmark representations.

## 12. Computational Performance

The perception pipeline combines multiple computational components, including neural network inference, feature extraction, feature matching, pose estimation and visualization.

The current implementation processes these components sequentially and has not been systematically optimized for deployment on resource-constrained robotic platforms.

### Future Improvements

- Benchmark individual pipeline components.
- Investigate asynchronous processing.
- Optimize neural network inference using ONNX or TensorRT.
- Evaluate mixed-precision inference.
- Introduce configurable perception and mapping update frequencies.
- Evaluate deployment on embedded robotic computing platforms.

## 13. Experimental Validation

The current evaluation includes stationary camera experiments, camera motion experiments, dynamic object experiments and landmark association tests.

However, a calibrated ground-truth camera trajectory and independently measured 3D landmark positions were not available.

Therefore, the reported results characterize the behaviour and internal consistency of the system rather than establishing absolute localization or mapping accuracy.

### Future Improvements

- Evaluate using established RGB-D and visual odometry benchmark datasets.
- Compare estimated trajectories against ground-truth trajectories.
- Calculate Absolute Trajectory Error (ATE).
- Calculate Relative Pose Error (RPE).
- Measure landmark localization RMSE.
- Perform controlled and repeated parameter ablation studies.
- Evaluate performance across different indoor environments and lighting conditions.

## 14. System Scope

The current implementation is a monocular visual odometry and object-level semantic mapping prototype.

It does not currently implement:

- Loop closure.
- Global map optimization.
- Relocalization.
- Occupancy grid generation.
- Navigation and path planning.
- ROS2 integration.
- Map reuse across independent sessions.

Consequently, it should not be considered a complete SLAM or autonomous navigation system.

## 15. Future Development Roadmap

| Priority | Improvement | Expected Benefit |
|---|---|---|
| High | Camera calibration | Improved geometric consistency |
| High | Ground-truth evaluation | Quantitative accuracy assessment |
| High | Dynamic feature rejection | Improved pose robustness |
| High | Instance segmentation | More consistent object depth sampling |
| High | Uncertainty-aware landmark association | Reduced incorrect associations |
| Medium | Keyframe-based tracking | Improved tracking recovery |
| Medium | Landmark validation and merging | Improved semantic map quality |
| Medium | Loop closure and pose graph optimization | Reduced accumulated drift |
| Medium | ROS2 integration | Robotic system compatibility |
| Long-term | Semantic point cloud and voxel mapping | Richer environmental representation |
| Long-term | Visual-inertial fusion | Improved localization robustness |
| Long-term | Autonomous navigation integration | Practical robotic deployment |

## 16. Conclusion

The current project establishes a functional foundation for monocular 3D semantic mapping using a standard RGB camera.

The experiments demonstrate the feasibility of combining learned perception with classical geometric computer vision while highlighting challenges related to depth uncertainty, dynamic environments, landmark association and accumulated pose errors.

Future development will focus on improving geometric accuracy, robustness, uncertainty handling and integration with autonomous robotic systems.

All improvements proposed in this document represent future development directions and are not claimed as implemented or experimentally validated features of the current system.