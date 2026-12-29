# Mathematical Foundations

This document describes the mathematical principles and algorithms implemented in the Monocular 3D Semantic Mapping project.

## 1. Camera Coordinate System

The system follows the OpenCV optical coordinate convention:

- X-axis: Right
- Y-axis: Down
- Z-axis: Forward

The world coordinate system is initialized at the first reference camera frame. All subsequent camera poses and semantic landmark positions are expressed relative to this origin.

## 2. Pinhole Camera Model

The relationship between a three-dimensional camera-frame point and its corresponding image coordinates is described by the pinhole camera model.

$$
s\begin{bmatrix}u\\v\\1\end{bmatrix}
=
K\begin{bmatrix}X\\Y\\Z\end{bmatrix}
$$

The intrinsic camera matrix is:

$$
K=
\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}
$$

Where:

- $f_x,f_y$: Focal lengths in pixels.
- $c_x,c_y$: Principal point coordinates.
- $u,v$: Image pixel coordinates.
- $X,Y,Z$: Camera-frame coordinates.
- $s$: Projective scale factor, equal to Z under this camera model.

### Approximation of Camera Intrinsics

Since the webcam was not geometrically calibrated, the focal length is estimated using an assumed horizontal field of view of 70 degrees.

$$
f_x=\frac{W}{2\tan(\theta_x/2)}
$$

Assuming square pixels:

$$
f_y=f_x
$$

The principal point is approximated as the image center:

$$
c_x=\frac{W}{2},\qquad c_y=\frac{H}{2}
$$

For an image resolution of 640 × 480 pixels:

| Parameter | Approximate value |
|---|---:|
| Horizontal FOV | 70° |
| fx | 457.01 px |
| fy | 457.01 px |
| cx | 320 px |
| cy | 240 px |

These values are approximations rather than calibrated camera parameters.

## 3. Monocular Metric Depth Estimation

Depth Anything V2 Metric Indoor Small estimates a depth map from a single RGB image.

$$
D=f_{\theta}(I)
$$

Where:

- $I$: Input RGB image.
- $f_{\theta}$: Pretrained depth estimation model.
- $D$: Predicted metric depth map.

The predicted depth map is resized to the original image resolution using bicubic interpolation.

Although the model predicts metric depth, its output is an estimate rather than a direct physical measurement.

## 4. Robust Object Depth Sampling

For a detected bounding box, the center pixel is calculated as:

$$
u_c=\frac{x_{min}+x_{max}}{2}
$$

$$
v_c=\frac{y_{min}+y_{max}}{2}
$$

Instead of relying on a single depth pixel, the implementation extracts a 5 × 5 neighborhood around the integer-valued bounding box center.

Invalid, non-finite and non-positive depth values are excluded.

The representative object depth is calculated as:

$$
Z=\operatorname{median}(D_{\Omega})
$$

Where $\Omega$ represents the local depth sampling region.

Median sampling reduces sensitivity to isolated depth outliers. However, it cannot guarantee correct object depth when the sampled region contains background pixels or when the bounding box center changes significantly.

## 5. Three-Dimensional Backprojection

The pinhole projection equations are:

$$
u=f_x\frac{X}{Z}+c_x
$$

$$
v=f_y\frac{Y}{Z}+c_y
$$

Rearranging these equations gives:

$$
X=\frac{(u-c_x)Z}{f_x}
$$

$$
Y=\frac{(v-c_y)Z}{f_y}
$$

The reconstructed camera-frame point is:

$$
P_c=
\begin{bmatrix}
X\\Y\\Z
\end{bmatrix}
$$

This point represents an estimated visible surface location near the detection center, not necessarily the physical center of the object.

## 6. ORB Feature Extraction and Matching

ORB combines oriented FAST keypoint detection with rotated BRIEF binary descriptors.

The implementation extracts up to 1000 features per frame.

Feature descriptors are matched between the reference frame and current frame using Hamming distance.

For two binary descriptors:

$$
d_H(a,b)=\sum_{i=1}^{n}(a_i\oplus b_i)
$$

Where:

- $a,b$: Binary feature descriptors.
- $\oplus$: Exclusive OR operation.
- $n$: Descriptor length in bits.

ORB uses 256-bit descriptors.

The implementation uses brute-force matching with cross-checking. Matches are sorted by descriptor distance, and the best 50 matches are selected for pose estimation.

## 7. Construction of 3D–2D Correspondences

For every selected feature match:

1. Obtain the reference-frame pixel coordinates.
2. Retrieve its estimated depth from the reference depth map.
3. Backproject the reference pixel into a 3D point.
4. Obtain the corresponding 2D pixel coordinates in the current frame.

This produces a set of correspondences:

$$
\mathcal{C}=\{(P_i,p_i)\}_{i=1}^{N}
$$

Where:

- $P_i$: Three-dimensional reference-frame feature point.
- $p_i$: Corresponding current-frame image point.

At least six valid correspondences are required by the implementation before attempting pose estimation.

## 8. Perspective-n-Point Pose Estimation

The Perspective-n-Point problem estimates the relative camera transformation from known 3D points and their corresponding 2D image projections.

The transformation between reference and current camera coordinates is:

$$
P_{curr}=RP_{ref}+t
$$

Where:

- $R$: Rotation matrix.
- $t$: Translation vector.

The pose estimation objective can be expressed as minimizing reprojection error:

$$
\min_{R,t}\sum_i
\left\|
p_i-\pi(K(RP_i+t))
\right\|^2
$$

Here, $\pi$ denotes perspective projection.

The implementation uses OpenCV's `solvePnPRansac` to estimate the relative transformation while rejecting inconsistent correspondences.

## 9. RANSAC and Pose Validation

Random Sample Consensus improves robustness by estimating candidate transformations from subsets of correspondences and identifying geometrically consistent observations.

The inlier ratio is defined as:

$$
r=\frac{N_{inliers}}{N_{correspondences}}
$$

A pose is accepted when both conditions are satisfied:

$$
N_{inliers}\geq15
$$

$$
r\geq0.5
$$

The RANSAC configuration uses:

| Parameter | Value |
|---|---:|
| Maximum iterations | 100 |
| Reprojection threshold | 3 pixels |
| Confidence | 0.99 |
| Minimum accepted inliers | 15 |
| Minimum inlier ratio | 50% |

Rejected poses are not accumulated into the camera trajectory, and the previous reference frame is retained.

A high inlier ratio indicates consistency with the estimated transformation. It does not independently establish absolute camera localization accuracy.

## 10. Rodrigues Rotation Representation

OpenCV returns the estimated rotation as a rotation vector.

The rotation vector can be represented as:

$$
r=\theta\hat{k}
$$

Where:

- $\theta$: Rotation angle in radians.
- $\hat{k}$: Unit rotation axis.

The rotation angle is obtained from:

$$
\theta=\|r\|
$$

The corresponding rotation matrix is calculated using Rodrigues' formula:

$$
R=I+\sin(\theta)[\hat{k}]_{\times}
+(1-\cos(\theta))[\hat{k}]_{\times}^{2}
$$

The implementation uses `cv2.Rodrigues()` for this conversion.

## 11. Homogeneous Transformation Matrices

Rotation and translation are combined into a homogeneous transformation matrix:

$$
T=
\begin{bmatrix}
R&t\\
0&1
\end{bmatrix}
$$

This transformation belongs to the Special Euclidean group SE(3).

Its inverse is:

$$
T^{-1}=
\begin{bmatrix}
R^T&-R^Tt\\
0&1
\end{bmatrix}
$$

The inverse is required because PnP estimates the transformation from reference-frame points into the current camera frame, whereas camera pose accumulation requires the current camera pose relative to the reference frame.

## 12. Camera Pose Accumulation

The initial camera pose is represented by the identity matrix:

$$
T_{w,0}=I_{4\times4}
$$

For every accepted relative transformation:

$$
T_{w,k}=T_{w,ref}T_{curr,ref}^{-1}
$$

Where:

- $T_{w,k}$: Current camera-to-world transformation.
- $T_{w,ref}$: Reference camera-to-world transformation.
- $T_{curr,ref}$: Relative transformation returned by PnP.

The camera position is extracted from the translation component:

$$
p_k=T_{w,k}[0:3,3]
$$

The estimated displacement from the initial origin is:

$$
d_k=\sqrt{x_k^2+y_k^2+z_k^2}
$$

The estimated cumulative trajectory length is:

$$
L=\sum_{k=1}^{N}\|p_k-p_{k-1}\|
$$

Displacement and cumulative trajectory length represent different quantities and should not be used interchangeably.

## 13. Camera-to-World Coordinate Transformation

The reconstructed object position is converted into homogeneous coordinates:

$$
\tilde{P}_c=
\begin{bmatrix}
X\\Y\\Z\\1
\end{bmatrix}
$$

The corresponding world-frame position is:

$$
\tilde{P}_w=T_{w,k}\tilde{P}_c
$$

Equivalently:

$$
P_w=R_{w,k}P_c+t_{w,k}
$$

This allows observations obtained from different camera viewpoints to be represented within a common coordinate system.

Map updates are performed only when the current camera pose has been accepted.

## 14. Class-Aware Landmark Association

Each semantic landmark contains a unique ID, semantic class, estimated world position, average detection confidence and observation count.

For a new observation, the Euclidean distance to an existing landmark is:

$$
d_i=\|P_{obs}-P_i\|_2
$$

Expanded:

$$
d_i=\sqrt{
(x_{obs}-x_i)^2+
(y_{obs}-y_i)^2+
(z_{obs}-z_i)^2
}
$$

Association candidates must satisfy:

- Identical semantic class.
- Distance within the association threshold.
- Landmark not already associated during the current frame.

The nearest valid landmark is selected:

$$
i^*=\arg\min_{i\in\mathcal{A}}d_i
$$

The current association threshold is:

$$
d_{max}=1.0\text{ m}
$$

If no valid candidate exists, a new semantic landmark is created.

This is a greedy nearest-neighbor association method rather than a probabilistic or globally optimized data association algorithm.

## 15. Incremental Landmark Position Estimation

Repeated observations update the landmark position using cumulative averaging.

For an existing landmark with n observations:

$$
\mu_{n+1}=
\frac{n\mu_n+P_{obs}}{n+1}
$$

The equivalent recursive expression is:

$$
\mu_{n+1}=
\mu_n+\frac{P_{obs}-\mu_n}{n+1}
$$

Detection confidence is updated similarly:

$$
c_{n+1}=
\frac{nc_n+c_{obs}}{n+1}
$$

This approach reduces sensitivity to individual observations without storing the complete observation history.

However, cumulative averaging assumes that observations correspond to the same stationary object. It does not explicitly account for measurement uncertainty, systematic depth errors or camera pose drift.

The averaged detection confidence is not a measure of geometric localization uncertainty.

## 16. Dynamic Object Exclusion

Detections classified as persons are excluded from the persistent semantic map.

This reduces the inclusion of potentially dynamic landmarks.

However, person-associated visual features are not explicitly removed from the visual odometry pipeline. Other moving objects may also influence camera pose estimation and landmark association.

## 17. Error Propagation and Limitations

The backprojection equations demonstrate how depth and pixel-coordinate errors influence the estimated 3D position.

For the horizontal coordinate:

$$
X=\frac{(u-c_x)Z}{f_x}
$$

The corresponding first-order sensitivities are:

$$
\frac{\partial X}{\partial u}=\frac{Z}{f_x}
$$

$$
\frac{\partial X}{\partial Z}=\frac{u-c_x}{f_x}
$$

Similarly:

$$
\frac{\partial Y}{\partial v}=\frac{Z}{f_y}
$$

$$
\frac{\partial Y}{\partial Z}=\frac{v-c_y}{f_y}
$$

These relationships explain why bounding box instability, depth fluctuations and inaccurate camera intrinsics can introduce errors into reconstructed object positions.

Additional errors arise from feature matching, relative pose estimation and accumulated camera motion.

The current implementation does not explicitly propagate these uncertainties or maintain landmark covariance matrices.

## 18. Potential Mathematical Extensions

Future extensions include:

- Camera intrinsic calibration and distortion modeling.
- Measurement covariance estimation.
- Mahalanobis distance-based landmark association.
- Kalman filtering for landmark position estimation.
- Robust temporal object tracking.
- Bundle adjustment.
- Pose graph optimization and loop closure.
- Ground-truth trajectory evaluation using absolute and relative pose errors.

These methods are proposed extensions and are not implemented in the current prototype.

## References

- Hartley, R. and Zisserman, A. Multiple View Geometry in Computer Vision.
- Rublee et al. ORB: An Efficient Alternative to SIFT or SURF, 2011.
- Fischler and Bolles. Random Sample Consensus, 1981.
- Yang et al. Depth Anything V2, 2024.
- OpenCV Camera Calibration and 3D Reconstruction documentation.
- Ultralytics YOLO documentation.