# Experimental Evaluation

## 1. Objective

The experiments were conducted to evaluate the behavior of the monocular semantic mapping pipeline under different indoor operating conditions.

The primary objectives were:

- Evaluate stationary-camera pose stability.
- Investigate object localization consistency.
- Identify duplicate semantic landmarks.
- Evaluate the effect of detection and association thresholds.
- Investigate visual odometry under camera motion and dynamic objects.
- Validate persistent semantic mapping and data export.

## 2. Experimental Setup

All experiments were conducted using a monocular RGB webcam in an indoor environment.

| Component | Configuration |
|---|---|
| Camera | Integrated RGB webcam |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| Detection model | YOLO11n |
| Depth model | Depth Anything V2 Metric Indoor Small |
| Visual odometry | ORB and PnP-RANSAC |
| Camera intrinsics | FOV-based approximation |
| Environment | Indoor residential environment |

No physical depth sensor, external motion capture system or calibrated ground-truth trajectory was used.

The experiments represent exploratory prototype evaluation rather than standardized benchmark testing.

## 3. Evaluation Metrics

The following metrics were used to investigate system behavior:

- Number of accepted camera poses.
- PnP inlier ratio.
- Estimated camera displacement.
- Estimated cumulative trajectory length.
- Tracking failures and rejected poses.
- Number of semantic landmarks.
- Number of observations associated with each landmark.
- Duplicate landmark generation.
- Variation in estimated object coordinates.

The PnP inlier ratio measures geometric consistency between feature correspondences and the estimated transformation. It must not be interpreted as absolute localization accuracy.

## 4. Experiment 1: Stationary Camera Stability

### Objective

Evaluate whether the visual odometry pipeline maintains a stable estimated camera position when the physical camera remains stationary.

### Results

| Metric | Result |
|---|---:|
| Complete pose estimates | 65 |
| Accepted pose estimates | 65 |
| Inliers per estimate | 50/50 |
| Mean inlier ratio | 100% |
| Estimated displacement | 2.8 mm |

The estimated camera position remained approximately:

$$
P_c=[0.0010,\ 0.0007,\ 0.0025]^T\text{ m}
$$

The results indicate low apparent camera displacement during the observed stationary sequence.

### Object Position Stability

Despite the stable estimated camera pose, individual object positions exhibited variation.

The following statistics were calculated from estimated world-frame object positions.

| Object | Observations | X standard deviation | Y standard deviation | Z standard deviation |
|---|---:|---:|---:|---:|
| Person | 65 | 0.040 m | 0.019 m | 0.103 m |
| Bed | 65 | 0.071 m | 0.051 m | 0.156 m |
| Chair | 16 | 0.026 m | 0.017 m | 0.066 m |

The bed exhibited approximately 15.6 cm of standard deviation along the depth axis.

This demonstrates that stable camera pose estimation does not necessarily guarantee stable object localization.

Potential contributing factors include bounding box variation, monocular depth fluctuations and the selection of different visible object surfaces.

## 5. Experiment 2: Duplicate Landmark Investigation

### Initial Observation

During semantic mapping, multiple landmarks were generated for a single physical bed.

The camera remained stationary, and only one physical bed was present in the observed scene.

In the initial recorded sequence:

- 37 complete frames were analyzed.
- 31 frames contained two bed detections.
- Six frames contained one bed detection.
- Two persistent bed landmarks were generated.

The simultaneous detections indicated that landmark duplication was not exclusively caused by the world coordinate transformation or association algorithm.

### Bounding Box Instability

The bounding box associated with the bed was observed to change between consecutive frames.

Since the implementation estimates object depth around the bounding box center, changes in the bounding box can affect both the sampled depth and the reconstructed 3D position.

The resulting error mechanism is:

1. Bounding box position changes.
2. Bounding box center changes.
3. A different depth region is sampled.
4. Estimated camera-frame coordinates change.
5. Estimated world-frame coordinates change.
6. The association distance may exceed the threshold.
7. A new landmark may be created for an already mapped object.

This mechanism is consistent with the observed behavior, although individual error contributions were not independently isolated.

## 6. Experiment 3: Non-Maximum Suppression Adjustment

### Objective

Investigate whether reducing the NMS IoU threshold decreases simultaneous duplicate detections.

The NMS IoU threshold was reduced to 0.30 while retaining the landmark association threshold of 0.5 m.

### Results

| Metric | Result |
|---|---:|
| Accepted pose estimates | 45 |
| Inliers per estimate | 49–50 |
| Final estimated displacement | 0.0107 m |
| Maximum estimated displacement | 0.0128 m |
| Bed observations | 22 |
| Persistent bed landmarks | 2 |

Simultaneous duplicate bed detections were not observed in the analyzed sequence. However, two persistent bed landmarks were still generated.

One observation produced an association distance of approximately 0.737 m, exceeding the configured threshold of 0.5 m.

The observation was consequently assigned a new landmark ID.

### Final Landmark Positions

| Landmark | X (m) | Y (m) | Z (m) | Observations |
|---|---:|---:|---:|---:|
| Bed ID 0 | -0.010 | 0.947 | 2.722 | 18 |
| Bed ID 1 | 0.387 | 0.819 | 1.928 | 4 |

The estimated separation between the two landmarks was approximately 0.897 m.

Both landmarks were associated with a scene containing one physical bed.

### Interpretation

Reducing the NMS threshold addressed simultaneous detection overlap in the observed sequence but did not eliminate temporal landmark fragmentation.

Detection-level suppression and map-level association address different aspects of the duplication problem.

## 7. Experiment 4: Landmark Association Threshold Adjustment

### Objective

Evaluate whether increasing the spatial association threshold improves landmark consistency when object position estimates fluctuate.

The association threshold was increased from 0.5 m to 1.0 m while maintaining the NMS IoU threshold at 0.30.

### Results

| Metric | Result |
|---|---:|
| Accepted pose estimates | 28 |
| Inliers per estimate | 50/50 |
| Mean inlier ratio | 100% |
| Final estimated displacement | 0.0026 m |
| Maximum estimated displacement | 0.0028 m |
| Bed observations | 23 |
| Persistent bed landmarks | 1 |
| Largest recorded association distance | 0.766 m |

The final estimated bed position was:

$$
P_w=[0.28766,\ 0.97126,\ 2.46830]^T\text{ m}
$$

The final average detection confidence was approximately 0.389.

All 23 bed observations were associated with the same landmark ID.

### Configuration Comparison

| Configuration | NMS IoU | Association threshold | Bed landmarks |
|---|---:|---:|---:|
| Initial configuration | Default | 0.5 m | 2 |
| Modified NMS | 0.30 | 0.5 m | 2 |
| Modified NMS and association | 0.30 | 1.0 m | 1 |

The final configuration improved landmark consistency in this particular stationary-camera experiment.

However, increasing the association threshold introduces the possibility of incorrectly merging distinct nearby objects belonging to the same semantic class.

The experiments were conducted in separate live sequences rather than using identical recorded inputs. Therefore, the comparison should not be interpreted as a controlled ablation study.

## 8. Experiment 5: Dynamic Objects and Tracking Failure

### Objective

Investigate the behavior of visual odometry when objects move independently of the camera or temporarily obstruct the camera view.

### Observations

During earlier development experiments, moving a mobile phone and introducing partial camera occlusion resulted in:

- Reduced feature matching consistency.
- Rejected camera pose estimates.
- Temporary tracking failure.
- Large apparent camera motion following tracking recovery.

In one sequence, the estimated camera displacement approached 0.97 m following recovery, despite the experiment primarily involving movement of an object in the scene.

The recovered pose was subsequently followed by high PnP inlier ratios.

### Interpretation

RANSAC can reject inconsistent feature correspondences, but it does not guarantee that the remaining correspondences belong to the stationary environment.

If moving objects dominate the selected feature matches, the estimated transformation may represent object motion rather than actual camera motion.

Excluding persons from the semantic map does not eliminate dynamic features from the visual odometry pipeline.

Potential improvements include dynamic feature masking, keyframe-based recovery and additional pose consistency checks.

## 9. Experiment 6: Camera Motion Test 01

### Objective

Evaluate the complete mapping pipeline during combined camera rotation and translation.

### Experimental Procedure

The camera was manually rotated and translated within the indoor environment, including a small forward movement.

The actual physical camera trajectory was not independently measured.

### Visual Odometry Results

| Metric | Result |
|---|---:|
| Accepted camera poses | 359 |
| Recorded PnP failures | 0 |
| Rejected poses | 0 |
| Mean PnP inlier ratio | 97.08% |
| Minimum PnP inlier ratio | 62% |
| Estimated final displacement | 0.774 m |
| Maximum estimated displacement | 0.781 m |
| Estimated cumulative trajectory length | 3.537 m |

### Semantic Mapping Results

| Metric | Result |
|---|---:|
| Total semantic landmarks | 19 |
| Unique semantic classes | 11 |
| Total landmark observations | 623 |

### Visualization

![Motion Test 01](../experiments/motion_test_01/semantic_map_reconstructed.png)

*Visualization reconstructed from the original exported semantic map and camera trajectory data.*

### Recorded Behavior

The system generated a persistent semantic map and exported the estimated camera trajectory.

Multiple observations were associated with existing landmarks, demonstrating that the system maintained object identities across consecutive frames.

However, duplicate landmarks were generated for several object classes.

The observed environment contained one physical bed, one cup and one bottle, while the resulting map contained multiple landmarks associated with these classes.

This demonstrates that increasing the association threshold alone does not fully resolve landmark fragmentation during camera motion.

Potential causes include:

- Accumulated camera pose error.
- Changes in viewing perspective.
- Bounding box instability.
- Monocular depth variation.
- Semantic misclassification.

### Interpretation

The system maintained successful pose estimation throughout the recorded experiment.

However, high PnP inlier ratios indicate geometric consistency rather than absolute localization accuracy.

The physical camera trajectory was not measured, preventing quantitative localization accuracy evaluation.

## 10. Experiment 7: Camera Motion Test 02

### Objective

Evaluate the integrated system during manually applied forward and lateral camera translation.

The exact physical translation distance was not measured.

### Visual Odometry Results

| Metric | Result |
|---|---:|
| Accepted camera poses | 312 |
| Recorded PnP failures | 0 |
| Recorded tracking failures | 0 |
| Mean PnP inlier ratio | 96.47% |
| Minimum PnP inlier ratio | 62% |
| Estimated final displacement | 0.643 m |
| Maximum estimated displacement | 1.048 m |
| Estimated cumulative trajectory length | 3.941 m |

The final estimated camera position was:

$$
P_c=[-0.3923,\ -0.4555,\ -0.2282]^T\text{ m}
$$

The camera trajectory contains the initial world origin followed by 312 accepted camera positions.

The estimated direction and magnitude of camera motion were not independently validated. The negative coordinate components also warrant further investigation given the intended forward and lateral motion.

### Semantic Mapping Results

| Metric | Result |
|---|---:|
| Total semantic landmarks | 11 |
| Unique semantic classes | 8 |
| Total landmark observations | 193 |
| Landmarks with at least five observations | 3 |
| Landmarks with fewer than five observations | 8 |

### Final Semantic Map

| ID | Class | X (m) | Y (m) | Z (m) | Observations |
|---:|---|---:|---:|---:|---:|
| 0 | Bed | 0.531 | 1.171 | 2.738 | 90 |
| 1 | Remote | -0.497 | 0.978 | 1.665 | 11 |
| 2 | Cake | -0.828 | 0.844 | 1.299 | 2 |
| 3 | Bed | 0.457 | 1.021 | 1.789 | 73 |
| 4 | Tie | -0.792 | 0.814 | 1.199 | 1 |
| 5 | Broccoli | -0.816 | 0.814 | 1.206 | 1 |
| 6 | Cell phone | -0.585 | 0.556 | 0.991 | 2 |
| 7 | Remote | -0.602 | 0.385 | 0.740 | 2 |
| 8 | Bed | -0.362 | 0.296 | 0.611 | 4 |
| 9 | Bottle | -0.282 | 1.452 | 1.657 | 3 |
| 10 | Dining table | 0.208 | 1.211 | 1.653 | 4 |

### Visualization

![Motion Test 02](../experiments/motion_test_02/semantic_map.png)

### Observation-Based Landmark Filtering

An exploratory analysis was performed using a minimum observation count of five.

Only three landmarks satisfied this criterion:

| Landmark | Observations |
|---|---:|
| Bed ID 0 | 90 |
| Bed ID 3 | 73 |
| Remote ID 1 | 11 |

This would remove eight low-observation landmarks.

However, two bed landmarks would still remain, demonstrating that observation-count filtering alone cannot resolve persistent landmark duplication.

This filtering was performed as an analysis of the exported results and is not implemented in the current live mapping pipeline.

### Semantic Misclassification

Some low-observation classes, including cake, tie and broccoli, were considered potential false-positive detections.

Without manually annotated ground-truth images, these detections cannot be conclusively classified as false positives.

A landmark confirmation mechanism could reduce the influence of isolated detections in future implementations.

## 11. Experimental Data

The following recorded outputs are available for offline analysis and reproducibility.

### Motion Test 01

- [Semantic map JSON](../experiments/motion_test_01/semantic_map.json)
- [Camera trajectory JSON](../experiments/motion_test_01/camera_trajectory.json)
- [Terminal diagnostics](../experiments/motion_test_01/terminal_log.txt)
- [Reconstructed semantic map visualization](../experiments/motion_test_01/semantic_map_reconstructed.png)

### Motion Test 02

- [Semantic map JSON](../experiments/motion_test_02/semantic_map.json)
- [Camera trajectory JSON](../experiments/motion_test_02/camera_trajectory.json)
- [Terminal diagnostics](../experiments/motion_test_02/terminal_log.txt)
- [Semantic map visualization](../experiments/motion_test_02/semantic_map.png)

These outputs enable offline inspection of landmark positions, observation counts, estimated camera trajectories and tracking diagnostics.

The Motion Test 01 visualization was reconstructed from the original exported numerical data. The Motion Test 02 visualization was captured during the original experiment.

Both datasets contain estimated camera trajectories rather than independently measured ground-truth trajectories.

## 12. Evaluation Limitations

The current experiments have several limitations:

- Camera intrinsics were approximated.
- No calibrated depth measurements were available.
- No ground-truth camera trajectory was recorded.
- Experiments were conducted in a limited indoor environment.
- Parameter comparisons used separate live camera sequences.
- No standardized detection accuracy evaluation was performed.
- No absolute trajectory error or relative pose error was calculated.
- End-to-end mapping performance was not benchmarked systematically.
- Consecutive camera observations may be highly correlated.

Consequently, the reported results characterize prototype behavior rather than establishing generalizable localization accuracy.

## 13. Conclusions

The experiments demonstrate the successful integration of monocular object detection, metric depth estimation, visual odometry and persistent semantic mapping.

The stationary-camera experiments demonstrated low apparent camera displacement under favorable conditions.

The landmark association experiments identified bounding box instability and spatial association thresholds as important factors influencing map consistency.

Adjusting the NMS and association thresholds reduced landmark fragmentation in a stationary-camera sequence. However, duplicate landmarks remained present during camera motion.

The dynamic object experiments also demonstrated that high PnP inlier ratios do not necessarily imply correct camera motion estimation.

Future development should prioritize calibrated camera geometry, robust object tracking, uncertainty-aware landmark association, dynamic feature rejection and quantitative evaluation against ground truth.