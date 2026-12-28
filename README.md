# Monocular 3D Semantic Mapping

A real-time robotic perception pipeline using a single RGB camera, integrating object detection, monocular depth estimation and 3D object localization.

## Project Status

Under active development.

## Implemented Features

- Real-time object detection using YOLO11n
- Relative depth estimation using Depth Anything V2
- Monocular metric depth estimation
- Object detection and depth estimation fusion
- Median-based depth extraction
- Pinhole camera intrinsic estimation
- 2D-to-3D backprojection
- Real-time object localization in camera coordinates
- GPU-accelerated inference and FPS monitoring

## Technologies

- Python
- PyTorch
- OpenCV
- NumPy
- Ultralytics YOLO
- Hugging Face Transformers
- Depth Anything V2
- NVIDIA CUDA

## Project Structure

| File | Description |
|---|---|
| object_detection.py | Real-time object detection |
| depth_estimation.py | Relative depth estimation |
| integrated_perception.py | YOLO and relative depth fusion |
| metric_depth.py | Metric depth and backprojection experiments |
| metric_perception.py | Integrated 3D object localization |

## Preliminary Performance

Hardware: NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)

| Pipeline | Observed FPS |
|---|---|
| YOLO object detection | 28-42 |
| Relative depth estimation | 17-20 |
| YOLO + relative depth | 13-15 |
| YOLO + metric depth | 12-13 |

These are preliminary observations, not standardized benchmarks.

## Run

```bash
python metric_perception.py
```

Press Q to exit.

## Current Limitations

- Camera intrinsics are estimated rather than calibrated.
- Metric depth is predicted from monocular images.
- Quantitative 3D localization accuracy has not yet been validated.
- Object positions are currently expressed in the camera coordinate frame.

## Roadmap

- [x] Object detection
- [x] Relative depth estimation
- [x] Metric depth estimation
- [x] Camera intrinsic estimation
- [x] 3D backprojection
- [ ] Camera pose estimation
- [ ] Camera-to-world transformation
- [ ] Semantic mapping
- [ ] Quantitative evaluation
- [ ] Final demonstration

## Author

Arjun Mohandas

MSc AI-Driven Mechatronics and Robotics  
Leibniz University Hannover
