# Project Decision Log

This document records major technical, architectural, and deployment decisions for the Space Debris Detection System.

---

## 1. Edge Deployment Framework (TFLite vs ONNX vs NCNN)

**TFLite** and **ONNX Runtime** are both inference runtimes — you export your trained YOLOv8n weights into their format and run them locally. **Edge Impulse** is a full MLOps platform (train + optimize + deploy) built primarily around its own EON compiler for microcontroller-class TinyML models (FOMO, small CNNs) rather than full YOLO detection heads.

|                           | TFLite                                                       | ONNX Runtime                                         | Edge Impulse                                     |
| ------------------------- | ------------------------------------------------------------ | ---------------------------------------------------- | ------------------------------------------------ |
| **What it is**            | Google's mobile/embedded inference runtime                   | Cross-platform inference runtime                     | End-to-end MLOps platform (train + deploy)       |
| **YOLOv8 export support** | Native `.tflite` export via Ultralytics                      | Native `.onnx` export via Ultralytics                | Requires "Bring Your Own Model" workaround       |
| **RPi 4 CPU speed**       | Finicky without manual multi-threading/XNNPACK configuration | Comparable or better than baseline TFLite on ARM CPU | Not designed for full YOLO detector backbones    |
| **Ultralytics Benchmark** | Included in standard export list                             | Included as standard portable format                 | Not part of Ultralytics' benchmarked export list |
| **Ecosystem fit**         | Good — well-documented, offline                              | Good — cross-platform interchange format             | Poor fit for YOLOv8n detection on RPi4           |
| **License**               | Apache 2.0                                                   | MIT                                                  | Free tier + paid tiers                           |

### Final Verification & Decision Lock (DEC-01 Locked)

**OFFICIALLY LOCKED: ONNX Runtime (CPU Execution Provider) with Static INT8 Quantization is locked as the primary production runtime for edge deployment.**

- **Empirical Edge Verification:** On physical Raspberry Pi 5 (ARM Cortex-A76, `aarch64`), ONNX Runtime FP32 achieved **144.83 ms** at 640px (138.67 MB RSS), **285.15 ms** at 800px (175.30 MB RSS), and **515.19 ms** at 1024px (216.73 MB RSS) — all verified by raw JSON logs (`outputs/benchmarks/pi5_onnx_*_benchmark.json`). Static INT8 post-training quantization compressed the ONNX model to **3.59 MB** ($3.43\times$ reduction) with a measured **96.19% mAP@50** / **81.79% mAP@50-95** on 50 test frames (`outputs/evaluations/spark2021_int8_test_metrics.json`, -2.55 pts vs 640px FP32).
- **Runtime Portability & Stability:** ONNX Runtime delivers battle-tested numerical stability across Linux ARM SBCs (`aarch64`), x86_64 server nodes, and Windows workstations with standard pip wheels, avoiding custom compilation requirements.
- **Qualified Operating Points & Open Hardware Items:**
  - **Raspberry Pi 5 (Physical Testbed, Verified FP32):** Qualified across **640px** (`144.83 ms`, 98.74% mAP@50), **800px** (`285.15 ms`, 98.94% mAP@50), and **1024px** (`515.19 ms`, 99.02% mAP@50).
  - **Raspberry Pi 5 INT8 & NCNN (Pending On-Device Measurement):** On-device Pi 5 latency benchmarks for `best_int8.onnx` and `best_ncnn_model/` have **not yet been measured**; any INT8 latency estimates (e.g., ~92 ms at 640px / ~310 ms at 1024px) are unverified projections.
  - **Raspberry Pi 4B:** Not available in the physical testbed; no physical Pi 4 benchmarks were recorded.

---

## 2. Baseline Model Architecture & Training Optimization

### Decisions

1. **Model Selection:** `YOLOv8n` (Nano) selected as baseline due to lightweight parameter footprint (~3.0M parameters, 8.2 GFLOPs) ideal for real-time edge execution.
2. **GPU Acceleration & Dataloader Optimization:**
   - Default CPU training (~34 hrs/5 epochs) migrated to **NVIDIA RTX 2050 GPU (CUDA)** for preliminary prototyping.
   - Enabled dataset RAM caching (`cache=True`) to eliminate disk I/O bottlenecks.
   - Mixed precision (`amp=True`) and 4 dataloader workers (`workers=4`) enabled.
   - *[Historical Correction: Initial speculative estimate was ~8–10 minutes; actual measured RTX 2050 5-epoch training duration was 5,441 seconds (~90.7 minutes). In Phase 2, deep 50-epoch training was transitioned to the departmental 32 GB NVIDIA Quadro GV100 workstation (DEC-06 / DEC-10).]*

---

## 3. Week 1 Smoke Test Results Summary

- **Run ID:** `experiments/week1_smoke_test`
- **Dataset:** SwissCube (17,289 train images, 3,242 val images)
- **Metrics Achieved (5 Epochs):**
  - **mAP@0.5:** `0.9903`
  - **mAP@0.5:0.95:** `0.9211`
  - **Precision:** `0.974`
  - **Recall:** `0.962`
- **Checkpoints Saved:** `experiments/week1_smoke_test/weights/best.pt` and `last.pt`.

---

## 4. Object Taxonomy & Dataset Strategy

> [!NOTE]
> **SUPERSEDED by DEC-10:** The preliminary collapsed 3-class proposal (`satellite`, `debris`, `rocket_body`) and focal loss plan was superseded by the SPARK-2021 11-class ground-truth taxonomy (10 satellites + 1 synthetic debris class). See DEC-10.

- **Preliminary Strategy (Superseded):** Collapsed multi-spacecraft classes into `satellite` superclass; `debris` mapped 1:1. Deferred `rocket_body` synthesis to v2/stretch goals.
- **Active Strategy (DEC-10):** Full 11-class training on SPARK-2021 (10 satellite classes + consolidated synthetic debris class across 25,000 ground truth annotations).

---

## 5. Photometric Augmentation Pipeline (Domain Gap Mitigation)

### Context & Design

Synthetic satellite imagery (SPARK, SwissCube) exhibits clean rendering artifacts (uniform lighting, zero sensor noise, perfect optical focus) that do not reflect real-world space domain telescope or star tracker conditions.

### Decisions

1. **Photometric-Only Transforms:** Implemented `src/data/augment.py` using composable photometric adjustments (brightness/contrast jitter, Gaussian blur, sensor read noise). Because pixel positions are unchanged, bounding box annotations remain 100% invariant and require no coordinate recalculations.
2. **Strict Split Isolation:** Augmentations are applied exclusively to training splits (`train/`); validation and test sets remain unaltered to guarantee uncorrupted metric evaluation.
3. **Distinction from Online Training Augmentations:** The offline photometric pipeline (`src/data/augment.py`) is decoupled from the online geometric augmentations in `src/train.py` (`degrees=180`, `flipud=0.5`, `erasing=0.4`), where coordinate transforms are handled on-the-fly by the Ultralytics training engine.

---

## 6. Stage 3 Orbit Propagation & Independent Catalog Awareness (DEC-05)

### Architecture & Mechanics

An independent orbital propagation pipeline (src/data/tle_pipeline.py) operates as a decoupled catalog layer alongside the vision detector.

`
+---------------------------------------+      +------------------------------------------+
|       Optical Vision Subsystem        |      |   Independent Orbital Catalog Subsystem  |
|  YOLOv8 Detection (BBox + Class)      |      |   Live CelesTrak TLEs (Active Catalog)   |
+---------------------------------------+      +------------------------------------------+
                   |                                                 |
                   v                                                 v
         Detected Class Label                      SGP4 Orbit Propagation (Known Satellites)
                   |                                                 |
                   +---------> [ NORAD Lookup ] -------------------> 3D Geocentric XYZ (km)
                                     |                                       |
                   +-----------------+-------------------+                   v
                   |                                     |           Catalog Ephemeris
                   v                                     v           Overlay (DEC-05)
          Known Spacecraft Class                Debris / CubeSat
          (e.g., AcrimSat, Sentinel-6)          (UNCATALOGED)
                   |                                     |
                   v                                     v
          Catalog ID Resolved                   NO Fixed NORAD ID
          SGP4 Position Calculated              SGP4 Propagation Unsupported
`

### Decisions

1. **Decoupled Catalog Architecture:** The vision detector cannot deterministically resolve orbital ephemeris from a 2D bounding box alone. The TLE module is an **independent catalog layer** that maps identified spacecraft models to candidate NORAD IDs.
2. **Uncataloged Space Debris & CubeSat Limitation:** **Synthetic space debris and generic CubeSats have NO deterministic catalog IDs in CelesTrak.** The TLE layer explicitly cannot propagate or predict orbits for uncataloged debris fragments or multi-manifest CubeSats without prior radar or multi-station optical state vector estimation.
3. **SPARK-2021 Class Mapping:** Updated the catalog mapping from deprecated Phase 1 classes to active SPARK-2021 spacecraft assets (AcrimSat: 26032, Aquarius: 37673, Aura: 28376, Calipso: 29108, Cloudsat: 29107, CubeSat: None / uncataloged, Jason: 26997, Sentinel-6: 46984, Terra: 25994, TRMM: 25063, Debris: None / uncataloged).
---

## 7. Edge Export Pipeline & Optimization

### Implementation

Developed `edge/export.py` to automate conversion of trained PyTorch weights (`best.pt`) into optimized edge formats:

1. **ONNX Export (`best.onnx`):**
   - Exported at FP32 with Opset 12 and ONNX graph simplification enabled (`simplify=True`).
   - Serves as portable cross-platform fallback.
2. **NCNN Export (`best_ncnn_model/`):**
   - Generates `.param` and `.bin` binaries optimized for ARM CPU instruction sets (NEON, fp16 math).
   - Serves as the primary deployment format for the Raspberry Pi 4 edge target.
3. **Automated Sanity Verification:**
   - Script performs automated forward-pass verification using `onnxruntime` with synthetic tensors to validate graph structure and output shapes before edge transfer.

---

## 8. Empirical Edge Benchmarking & Latency Analysis

> [!WARNING]
> **SUPERSEDED by Phase 1 Rigorous Benchmark Suite & DEC-01:** The preliminary 30–50 iteration smoke test below with an uncalibrated memory measurement (~0.0 MB RSS) has been superseded by the research-grade `edge/benchmark.py` harness enforcing $\ge 10$ discarded warmup runs, $\ge 100$ timed runs, CPU thread pinning, and whole-process peak RSS profiling via `psutil`.

### Historical Smoke Test (Superseded)

| Engine           | Thread Config | Mean Latency  | p95 Latency   | Throughput (FPS) | Memory Footprint (RAM) | Status |
| ---------------- | ------------- | ------------- | ------------- | ---------------- | ---------------------- |:---:|
| **ONNX Runtime** | `threads=1`   | 223.20 ms     | 385.64 ms     | 4.5 FPS          | ~0.0 MB RSS            | *Superseded* |
| **ONNX Runtime** | `threads=4`   | 209.71 ms     | 226.12 ms     | 4.8 FPS          | ~0.0 MB RSS            | *Superseded* |
| **NCNN**         | `threads=4`   | **165.21 ms** | **178.48 ms** | **6.1 FPS**      | **~10.9 MB RSS**       | *Superseded* |

### Key Takeaways & Validation

- **NCNN Performance Lead:** NCNN with 4 threads achieved a **~21% latency reduction** (165.21 ms vs 209.71 ms) and **~27% higher FPS** (6.1 vs 4.8) compared to 4-thread ONNX Runtime.
- **Latency Stability:** NCNN delivered substantially tighter p95 variance (178.48 ms vs 226.12 ms in ONNX multi-thread and 385.64 ms in ONNX single-thread).
- **Architecture Validation:** Empirically confirms the Section 1 recommendation to establish NCNN as the primary edge deployment runtime for ARM CPU SBCs (RPi 4).

---

## DEC-04: SPARK Dataset Annotation Audit & Debris Taxonomy Resolution

**Date:** 2026-10-14  
**Author:** Data & Edge Lead (Role 2)  
**Status:** Decided & Locked (`one-way` reversibility)  
**Evidence Artifact:** `docs/spark_class_audit.json`

### Empirical Audit Findings

On Day 1 of Phase 1, `scripts/audit_spark_annotations.py` executed a complete row-by-row audit across all annotation rows in the raw SPARK dataset (`data/raw/spark/train.csv` and `data/raw/spark/val.csv`).

| Split                   | Total Image Files | Total Label Rows | Detected Classes             | Debris Rows |
| :---------------------- | :---------------- | :--------------- | :--------------------------- | :---------- |
| **Train (`train.csv`)** | 60,000            | 60,000           | 10 classes (6,000 per class) | **0**       |
| **Val (`val.csv`)**     | 20,000            | 20,000           | 10 classes (2,000 per class) | **0**       |
| **Total**               | 80,000            | 80,000           | 10 classes (8,000 per class) | **0**       |

**Detected Class Frequencies (Exactly 8,000 rows each across train+val):**

1. `Cheops` (8,000)
2. `LisaPathfinder` (8,000)
3. `ObservationSat1` (8,000)
4. `Proba2` (8,000)
5. `Proba3` (8,000)
6. `Proba3ocs` (8,000)
7. `Smart1` (8,000)
8. `Soho` (8,000)
9. `VenusExpress` (8,000)
10. `XMM Newton` (8,000)

### Decision & Project Alignment (Historical Adoption of Branch B)

1. **Finding F1 Confirmed:** The initial SPARK release evaluated in Phase 1 contained **zero annotated debris fragments**. It was strictly a 10-class spacecraft dataset.
2. **Phase 1 Branch B Lock:** Formally defined as 10-class spacecraft detection for Phase 1 baseline reproducibility.
3. **Superseded by DEC-10:** Ground-truth space debris detection was subsequently restored via the SPARK-2021 dataset.

---

## DEC-05: TLE Independent Catalog Layer & Uncataloged Debris Limitation

**Date:** 2026-10-14  
**Author:** Software Architecture Lead  
**Status:** Decided & Locked  

1. **Decoupled Architecture:** Optical 2D bounding box detection cannot deterministically resolve 3D orbital state vectors. The TLE subsystem operates as an **independent catalog layer** mapping identified operational satellite classes to candidate NORAD IDs.
2. **Debris Limitation:** **Synthetic space debris has NO catalog ID in CelesTrak.** The TLE pipeline cannot perform SGP4 propagation or conjunction analysis for uncataloged debris fragments without prior multi-station orbit determination.

---

## DEC-06: Compute Hardware Allocation Strategy

**Date:** 2026-10-16  
**Author:** Systems Lead  
**Status:** Decided & Locked  

1. **Local Host (NVIDIA RTX 2050 4GB / Intel Core i5-11400H):** Dedicated to dataset audits, preprocessing, unit test harnesses, and local development proxies.
2. **Compute Workstation (NVIDIA Quadro GV100 32GB / 16-Core Xeon):** Dedicated to high-resolution (1024 px) multi-class deep training (50+ epochs) and high-throughput batch evaluation.
3. **Target Edge Hardware (Raspberry Pi 4B & Raspberry Pi 5 / ARM Cortex-A72 & Cortex-A76):** Dedicated to physical embedded verification against the PRD target ($\le 1000\text{ ms}$).

---

## DEC-07: Model Input Resolution & Multi-Scale Trade-off Strategy

**Date:** 2026-10-17 (Updated 2026-10-23 with Physical Pi 5 Benchmarks)  
**Author:** ML & Edge Systems Team  
**Status:** Decided & Validated on Physical SBC Hardware  
**Evidence Artifacts:**
- 640px Evaluation: `outputs/evaluations/spark2021_test_640.json`
- 800px Evaluation: `outputs/evaluations/spark2021_test_800.json`
- 1024px Evaluation: `outputs/evaluations/spark2021_test_metrics.json`
- Single-Machine 16-Core Xeon Benchmarks: `outputs/benchmarks/spark2021_onnx_*_benchmark.json`
- Physical Raspberry Pi 5 Benchmarks: `outputs/benchmarks/pi5_onnx_*_benchmark.json`

1. **Primary High-Resolution Training (1024x1024 px):** Adopted for deep training on the 32 GB Quadro GV100 to maximize feature extraction for small orbital bodies (CubeSat, debris fragments).
2. **Empirical Multi-Scale Pareto Profile (Evaluated on 30,000 Test Images & Physical Hardware):**
   - **1024x1024 px:** 99.02% mAP@50, **86.98% mAP@50-95** (Debris: 85.39%).
     - 16-Core Xeon (4T): **65.20 ms**, Peak RSS: **207.36 MB**.
     - **Raspberry Pi 5 (4T):** **515.19 ms** (1.9 FPS), Peak RSS: **216.73 MB** *(PASS $\le 1000\text{ ms}$ gate)*.
   - **800x800 px:** 98.94% mAP@50, **86.47% mAP@50-95** (Debris: 84.31%).
     - 16-Core Xeon (4T): **35.79 ms**, Peak RSS: **162.71 MB**.
     - **Raspberry Pi 5 (4T):** **285.15 ms** (3.5 FPS), Peak RSS: **175.30 MB** *(PASS $\le 1000\text{ ms}$ gate)*.
   - **640x640 px:** 98.74% mAP@50, **85.06% mAP@50-95** (Debris: 82.81%).
     - 16-Core Xeon (4T): **23.70 ms**, Peak RSS: **129.34 MB**.
     - **Raspberry Pi 5 (4T):** **144.83 ms** (6.9 FPS), Peak RSS: **138.67 MB** *(PASS: $6.9\times$ faster than PRD gate)*.
3. **Edge Optimization Takeaway:** 800px provides the optimal balance of accuracy and latency (-0.51% mAP drop for $1.81\times$ speedup on Pi 5), while 640px provides high-throughput edge capability (6.9 FPS on Pi 5).

---

## DEC-09: Model Checkpoint Freeze Protocol (Phase 5 Candidate)

**Date:** 2026-10-23  
**Author:** ML & Systems Team  
**Status:** Decided & Documented  
- **Official Candidate Checkpoint:** `experiments/spark2021_yolov8n_50e/weights/best.pt`
- **Model Checkpoint SHA-256:** `34fe3d10b045849fef33e29f10028e878fbd7745a71e2839aa02875e47c8795d`
- **Exported ONNX Checkpoint:** `experiments/spark2021_yolov8n_50e/weights/best.onnx`
- **ONNX Model SHA-256:** `df2cde420af209acddcc9aceb5e9d9ca909d75cdca16474bc7f71aca60260912`
- **Git Freeze Tag:** `model-freeze` (Requires explicit tagging in repository)

---

## DEC-10: Transition to SPARK-2021 11-Class Dataset (Synthetic Debris Integration)

**Date:** 2026-10-19  
**Author:** ML & Edge Systems Team  
**Status:** Decided & Executed (`supersedes DEC-04 Branch B`)  
**Evidence Artifacts:**
- Dataset Audit: `outputs/audits/latest_spark2021.json`
- Training Run: `experiments/spark2021_yolov8n_50e`
- Split Leakage Audit: `outputs/audits/split_leakage_audit.json`
- Evaluation Reports: `outputs/evaluations/spark2021_val_metrics.json`, `outputs/evaluations/spark2021_test_metrics.json`
- Single-Machine Benchmarks: `outputs/benchmarks/spark2021_onnx_640_benchmark.json`, `outputs/benchmarks/spark2021_onnx_1024_benchmark.json`

### Empirical Findings:
1. **Resolution of Debris Deficiency:** While the initial release of SPARK evaluated in Phase 1 contained zero debris annotations (DEC-04), the official **SPARK-2021 dataset** contains **25,000 confirmed debris annotations** across 5 synthetic geometric debris types alongside 125,000 satellite annotations across 10 spacecraft classes (150,000 images total).
2. **11-Class Model Convergence (1024px Test Set):** A 50-epoch deep training run on an NVIDIA Quadro GV100 (`spark2021_yolov8n_50e`) converged cleanly to:
   - Overall Test mAP@50: **99.02%**
   - Overall Test mAP@50-95: **86.98%** (85.06% at 640px)
   - **Synthetic Debris Class (Class 6) Test Precision:** **97.75%**
   - **Synthetic Debris Class (Class 6) Test Recall:** **97.34%**
   - **Synthetic Debris Class (Class 6) Test mAP@50:** **98.34%**
   - **Synthetic Debris Class (Class 6) Test mAP@50-95:** **85.39%** (82.81% at 640px)
3. **Edge Optimization:** The model was compiled to ONNX FP32 (23.70 ms at 640px, 65.20 ms at 1024px on 4 CPU threads on identical 16-core workstation) and NCNN (`best_ncnn_model/`), providing dual runtime deployment readiness for the Raspberry Pi 4.
4. **Leakage Audit Status (Split Leakage NOT Ruled Out):** Initial global perceptual dHash collapsed due to uniform solid black space backgrounds (>95% black pixels), resulting in false-duplicate cross-class matches. Because global thumbnail hashing failed to isolate foreground spacecraft from empty background space, split leakage has NOT been ruled out. Trajectory-level sequence splitting and bounding-box ROI perceptual hashing are required.

### Architectural Decision:
- **Supersession of Branch B:** The project returns to its primary original objective: quantitative detection and edge tracking of both **operational spacecraft AND synthetic space debris**.
- **Dataset Contract:** `configs/spark2021.yaml` (11 classes) is established as the primary dataset contract moving forward.

---

## DEC-11: Physical Raspberry Pi 5 Hardware Verification & Multi-Scale Edge Pareto Confirmation

**Date:** 2026-10-23  
**Author:** Edge Systems Lead  
**Status:** Validated on Physical SBC Hardware  
**Evidence Artifacts:**
- 640px Pi 5 Benchmark: `outputs/benchmarks/pi5_onnx_640_benchmark.json`
- 800px Pi 5 Benchmark: `outputs/benchmarks/pi5_onnx_800_benchmark.json`
- 1024px Pi 5 Benchmark: `outputs/benchmarks/pi5_onnx_1024_benchmark.json`

### Empirical Findings:
1. **PRD Gate $\le 1000\text{ ms}$ Formally Passed:**
   - At 640px (4 threads), mean latency is **144.83 ms** (median 143.77 ms, p95 150.42 ms, 6.9 FPS), beating the PRD gate by **$6.90\times$**.
   - At 800px (4 threads), mean latency is **285.15 ms** (median 284.24 ms, 3.5 FPS), beating the PRD gate by **$3.51\times$**.
   - At 1024px (4 threads), mean latency is **515.19 ms** (median 515.45 ms, 1.9 FPS), beating the PRD gate by **$1.94\times$**.
2. **RAM Footprint:** Measured peak process RSS ranges from **138.67 MB** (640px) to **216.73 MB** (1024px), consuming $<5.5\%$ of the Raspberry Pi 5's available system RAM.
3. **Thermal & Multi-Core Scaling:** 4-thread execution achieved a $2.61\times$ speedup over single-thread (378.56 ms vs 144.83 ms) with stable p95 latencies ($\le 5\text{ ms}$ variance).
4. **Architectural Confirmation:** ONNX Runtime FP32 on Raspberry Pi 5 satisfies all edge deployment criteria without requiring aggressive INT8 quantization for real-time throughput. INT8 remains an optional optimization for memory footprint reduction.
5. **Hardware Validation Note:** This confirms that YOLOv8-Nano ONNX Runtime FP32 on physical Raspberry Pi 5 comfortably satisfies the real-time target ($\le 1000\text{ ms}$) across all tested resolutions. Physical Raspberry Pi 4B was not available in the testbed; all physical edge testing targets Raspberry Pi 5, with on-device Pi 5 INT8 and NCNN benchmark runs pending hardware re-access.

---

## Related References

- [SPARK-2021 Comprehensive Report](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/docs/SPARK_2021_TRAINING_AND_EVALUATION_REPORT.md)
- [Phase 1 Verification & Results](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/docs/PHASE_1_VERIFICATION_AND_RESULTS.md)
- [CV Basics & Object Detection Fundamentals](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/docs/cv_basics.md)
- [Photometric Augmentation Pipeline](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/src/data/augment.py)
- [SGP4 Orbital Tracker & TLE Pipeline](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/src/data/tle_pipeline.py)
- [Edge Model Exporter](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/edge/export.py)
- [Edge Benchmark Suite](file:///c:/Users/Sharanya%20Nagar/Desktop/ISRO_Hardware/space-debris-detection-system/edge/benchmark.py)
