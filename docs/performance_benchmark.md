# Performance Benchmark

## 1. Objective

Evaluate the computational performance of the integrated monocular 3D semantic mapping pipeline and identify its primary processing bottlenecks.

## 2. Hardware Configuration

| Component | Specification |
|---|---|
| CPU | Intel Core i7-13650HX |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| RAM | 16 GB |
| Operating system | Windows 11 |
| Camera | Integrated RGB webcam |

## 3. Benchmark Methodology

Processing latency was measured using Python's high-resolution `time.perf_counter()` function.

CUDA synchronization was applied at relevant timing boundaries to account for asynchronous GPU execution.

The first 20 frames were excluded to reduce model warm-up effects.

| Metric | Value |
|---|---:|
| Total processed frames | 786 |
| Warm-up frames | 20 |
| Evaluated frames | 766 |

## 4. Component-Level Performance

All latency measurements are expressed in milliseconds.

| Component | Mean | Median | Standard deviation | P95 |
|---|---:|---:|---:|---:|
| Metric depth estimation | 45.57 | 45.41 | 1.17 | 47.70 |
| YOLO object detection | 10.41 | 9.27 | 2.39 | 16.60 |
| ORB feature extraction | 3.75 | 3.68 | 0.34 | 4.30 |
| Feature matching and pose estimation stage | 5.20 | 4.17 | 2.02 | 8.37 |
| Object processing and annotation | 2.69 | 2.66 | 0.96 | 4.21 |
| Complete pipeline | 75.25 | 74.26 | 5.29 | 84.72 |
| Camera acquisition and pipeline | 84.71 | 83.90 | 5.55 | 94.69 |

## 5. Processing Throughput

| Metric | Result |
|---|---:|
| Pipeline throughput | 13.29 FPS |
| Camera acquisition and pipeline throughput | 11.80 FPS |

Throughput was calculated as the reciprocal of mean processing latency.

## 6. Computational Bottleneck Analysis

Metric depth estimation accounted for approximately 60.56% of the measured pipeline processing time, making it the dominant computational bottleneck.

YOLO object detection accounted for approximately 13.83%, while the remaining measured stages contributed comparatively lower processing costs.

Approximately 10.15% of pipeline processing time was outside the individually measured stages.

## 7. Potential Optimization Strategies

Future performance improvements could investigate:

- FP16 inference.
- TensorRT model optimization.
- Reduced depth estimation input resolution.
- Asynchronous perception pipelines.
- Adaptive depth estimation frequency.
- Reduced diagnostic logging.
- More efficient visualization and landmark association.

These optimizations have not been implemented or benchmarked in the current evaluation.

## 8. Benchmark Limitations

- Results were obtained from a single experimental session.
- CUDA synchronization introduces measurement overhead.
- Object processing latency includes annotation and does not isolate landmark association.
- Processing throughput does not necessarily represent independently measured display refresh rate.
- Performance may vary with scene complexity, feature availability and semantic map size.
- GPU memory consumption and power utilization were not measured.
- Computational performance does not establish localization or mapping accuracy.

## 9. Conclusion

The integrated system achieved approximately 13.29 FPS for pipeline processing and 11.80 FPS when including camera acquisition.

The results demonstrate the feasibility of interactive monocular semantic mapping on consumer-grade GPU hardware.

Metric depth estimation represents the primary opportunity for future computational optimization.