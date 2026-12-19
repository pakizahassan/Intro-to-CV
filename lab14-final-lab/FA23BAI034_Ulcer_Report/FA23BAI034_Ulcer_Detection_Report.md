# Multi-Scale Ulcer Localization and Detection Under Specular Reflections

**Roll Number:** FA23BAI034
**Name:** _[write your name here]_
**Course / Task:** Computer Vision — Final Lab Assessment (Object Detection)
**Comparison:** Classical Sliding-Window ML (HOG + LBP + Color + SVM) vs. Deep CNN (YOLOv8s) vs. Vision Transformer (RT-DETR-L)

---

## 1. Summary of Findings

| | Classical (HOG/LBP + SVM) | CNN (YOLOv8s) | Transformer (RT-DETR-L) |
|---|---|---|---|
| mAP@0.50 | 0.030 | **0.605** | 0.586 |
| mAP@0.50:0.95 | 0.006 | 0.374 | **0.381** |
| False positives / image | 88.18 | **0.17** | 0.24 |
| Speed (FPS) | 0.69 | **74.8** | 20.3 |

- Both deep detectors are far better than the classical pipeline. The classical detector is nearly unusable at its operating point (about 88 false positives per image).
- YOLOv8s and RT-DETR-L are close. YOLOv8s has slightly higher mAP@0.50, fewer false positives and about 3.7× the speed. RT-DETR-L has slightly higher mAP@0.50:0.95 and AP@0.75. With only 71 test images (84 ulcers) and one training run each, these gaps are small and should not be treated as significant.
- One round of Hard Negative Mining **did not improve** the classical detector (precision 0.0086 → 0.0087, glare false positives went up from 449 to 520).
- **Important dataset note:** the dataset used here contains **no ulcers smaller than 32×32 px** (0% in train, val and test). So the "tiny ulcer" trap from the assignment is not present, and **AP_small is undefined (reported as −1 by COCO, shown as N/A below)**. AP_medium and AP_large are reported instead.

---

## 2. Experimental Setup

### 2.1 Dataset

Roboflow "Foot Ulcer Detection" export (YOLOv8 format), converted to a single class (`ulcer`). Splits are the dataset's own train / valid / test splits (the test set is separate from validation).

| Split | Images | Ulcer boxes | Boxes / image | Images with ≥ 2 ulcers | Small (< 32²) | Medium (32²–96²) | Large (> 96²) | Images with glare (first 300) |
|---|---|---|---|---|---|---|---|---|
| Train | 540 | 620 | 1.15 | 63 | 0.0% | 18.9% | 81.1% | 54.3% |
| Val | 130 | 148 | 1.14 | 13 | 0.0% | 23.6% | 76.4% | 63.8% |
| Test | 71 | 84 | 1.18 | 10 | 0.0% | 15.5% | 84.5% | 54.9% |

Glare was detected with a simple mask (HSV: V ≥ 230 and S ≤ 40, followed by a 3×3 morphological opening). A false positive counts as "glare-induced" if its box contains at least 15 glare pixels or 1% of its area as glare.

So two of the three embedded traps are present (specular glare appears in over half the images, and about 14% of test images contain multiple ulcers), but the tiny-lesion trap is not.

### 2.2 Hardware and Software

- GPU: Tesla T4 (Google Colab)
- Ultralytics 8.4.231, PyTorch 2.14.1 (CUDA), Python 3.13
- Seed: 0
- Common settings: image size 640, NMS IoU threshold 0.50 (as required by the assessment)

### 2.3 Stage 1 — Classical Detector

| Item | Setting |
|---|---|
| Descriptor | HOG (64×64 window, 9 bins, 1764-D) + LBP uniform histogram (10-D) + HSV color histogram (8×4 = 32-D) |
| Classifier | StandardScaler + LinearSVC (C = 0.01, balanced class weights) |
| Training patches | 1,240 positives (620 boxes + horizontal flips), 2,160 healthy-tissue negatives, 590 glare-region negatives |
| Detector | Multi-scale sliding window, working size 320 px (long side), window sizes 48 / 64 / 96 / 128 / 176 px (image pyramid), stride 16 |
| Post-processing | Greedy NMS at IoU 0.50, top 100 detections per image |
| Operating point | SVM decision margin ≥ 0 |
| Hard Negative Mining | One round: the first SVM was run on 200 training images and up to 30 highest-scoring false windows per image were added (6,000 hard negatives), then the SVM was retrained |

### 2.4 Stages 2 and 3 — Deep Detectors

| Item | YOLOv8s (CNN + FPN/PAN) | RT-DETR-L (Transformer) |
|---|---|---|
| Parameters / GFLOPs | 11.1 M / 28.6 | 32.8 M / 109.9 |
| Initialization | COCO pretrained | COCO pretrained |
| Epochs / batch | 40 / 16 | 40 / 8 |
| Augmentation | Mosaic 1.0, Copy-Paste 0.3, scale 0.5, h-flip 0.5, close_mosaic 5 (same for both) | same |
| Optimizer | AdamW (auto, lr 0.002) | AdamW (auto, lr 0.002) |
| Losses logged | box (CIoU), cls, dfl | GIoU, L1, cls |
| Training time (T4) | 469 s (~7.8 min) | 1,921 s (~32 min) |
| Operating confidence | 0.25 | 0.25 |

All 540 training images were used for both deep models (the 2,000-image cap in the notebook was not reached).

---

## 3. Stage 1 Results — Classical Detector, Glare False Positives and Hard Negative Mining

### 3.1 Before vs. After One Round of Hard Negative Mining

Test set: 71 images, 84 ground-truth ulcers. TP/FP/FN use IoU ≥ 0.5 at SVM margin ≥ 0.

| Metric | Before HNM | After HNM | Change |
|---|---|---|---|
| True positives | 56 | 55 | −1 |
| False positives | 6,486 | 6,261 | −225 (−3.5%) |
| False negatives | 28 | 29 | +1 |
| Precision | 0.00856 | 0.00871 | +0.00015 |
| Recall | 0.667 | 0.655 | −0.012 |
| FP / image | 91.35 | 88.18 | −3.17 |
| **Glare-induced FPs (exact count)** | **449** | **520** | **+71** |
| Glare-induced FPs / image | 6.32 | 7.32 | +1.00 |
| Glare share of all FPs | 6.9% | 8.3% | +1.4 pts |
| mAP@0.50 | 0.040 | 0.030 | −0.010 |
| mAP@0.50:0.95 | 0.0097 | 0.0062 | −0.0035 |
| AR@100 | 0.190 | 0.163 | −0.027 |

**Glare false positives:** the classical detector produced **449** glare-induced false positives before HNM and **520** after, out of 6,486 and 6,261 total false positives.

**Effect of Hard Negative Mining:** one round removed about 3.5% of the false positives, but precision stayed essentially the same (about 0.9%), recall and mAP dropped slightly, and the glare false positives increased. So in this experiment HNM did not meaningfully help.

Notes on the result (hypotheses, not tested in the notebook):

- Most false positives (over 90%) are not glare-related by the mask criterion, so the main weakness is the weak classifier, not glare alone. A linear SVM with strong regularization (C = 0.01) on global 64×64 handcrafted descriptors has trouble separating large, varied ulcer tissue from surrounding skin.
- Ulcers here are mostly large (over 80% are larger than 96×96 px). Windows that fall inside a large ulcer but have IoU < 0.3 with the ground-truth box are mined as "negatives" even though they contain ulcer texture, which can add label noise to the retrained SVM.
- More mining rounds, a non-linear classifier, or a classifier-score cascade would be natural next steps.

---

## 4. Stages 2 and 3 — Deep Detector Results

### 4.1 Required Benchmark Table

Test set (71 images). mAP values are from pycocotools. FP/image is at the operating threshold (SVM margin 0 for classical, confidence 0.25 for the deep models). FPS = test images per second, including pre/post-processing; the deep models ran on the T4 GPU.

| Detector Paradigm | mAP@0.50 | mAP@0.50:0.95 | AP_small | False Positives / Image | Inference Speed (FPS) |
|---|---|---|---|---|---|
| Classical ML (Sliding Window + HOG/LBP/SVM, after HNM) | 0.030 | 0.006 | N/A (no small GT) | 88.18 | 0.7 |
| Deep CNN Detector (YOLOv8s) | 0.605 | 0.374 | N/A (no small GT) | 0.17 | 74.8 |
| Vision Transformer Detector (RT-DETR-L) | 0.586 | 0.381 | N/A (no small GT) | 0.24 | 20.3 |

### 4.2 Strict Size Breakdown (AP_small / AP_medium / AP_large)

| Detector | AP_small | AP_medium | AP_large | AP@0.75 | AR@100 |
|---|---|---|---|---|---|
| Classical (after HNM) | N/A | 0.000 | 0.007 | 0.000 | 0.163 |
| YOLOv8s | N/A | 0.126 | 0.421 | 0.380 | 0.474 |
| RT-DETR-L | N/A | 0.132 | 0.431 | 0.411 | 0.512 |

`AP_small = −1` in the COCO output means there are no ground-truth boxes in that size range, so it is not a measured score. Both deep detectors are much weaker on medium ulcers (about 0.13 AP) than on large ones (about 0.42–0.43 AP), which suggests that smaller lesions are already harder for them, but the dataset has too few medium lesions in the test set (13 of 84) to draw a firm conclusion about tiny ulcers.

### 4.3 Operating-Point Statistics (confidence ≥ 0.25, IoU ≥ 0.5)

| Detector | TP | FP | FN | Precision | Recall | FP / image | Glare FPs | Glare FP / image |
|---|---|---|---|---|---|---|---|---|
| Classical (after HNM, margin ≥ 0) | 55 | 6,261 | 29 | 0.009 | 0.655 | 88.18 | 520 | 7.32 |
| YOLOv8s | 46 | 12 | 38 | 0.793 | 0.548 | 0.17 | 1 | 0.014 |
| RT-DETR-L | 49 | 17 | 35 | 0.742 | 0.583 | 0.24 | 1 | 0.014 |

Both deep detectors were almost immune to glare false positives in this test set (1 each). However, at confidence 0.25 they miss 35–38 of the 84 ulcers, which is a high false-negative rate for a screening setting (see Question 3).

### 4.4 Ultralytics' Own Test Evaluation (for reference)

| Model | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|
| YOLOv8s | 0.933 | 0.548 | 0.648 | 0.376 |
| RT-DETR-L | 0.883 | 0.548 | 0.587 | 0.381 |

These numbers differ slightly from the pycocotools table above (for example, YOLO mAP@0.50 is 0.648 vs. 0.605) because the two toolkits interpolate the precision–recall curve differently. The main table uses pycocotools for all three detectors so the comparison is consistent. With either toolkit, both deep models are clearly ahead of the classical detector, and the ranking between YOLOv8s and RT-DETR-L on mAP@0.50 depends on the toolkit.

---

## 5. Training Curves and Convergence

### 5.1 Box-Regression and Classification Loss

![Training curves: bbox regression loss, classification loss and validation mAP for YOLOv8s (top row) and RT-DETR-L (bottom row)](images/training_curves.png)

*Top row: YOLOv8s. Bottom row: RT-DETR-L. Columns: bounding-box regression loss (train solid, val dashed), classification loss, and validation mAP.*

### 5.2 Convergence Comparison

![Validation mAP@0.50:0.95 per epoch, YOLOv8s vs RT-DETR-L](images/convergence_comparison.png)

| Convergence statistic | YOLOv8s | RT-DETR-L |
|---|---|---|
| Epochs trained | 40 | 40 |
| Best val mAP@0.50:0.95 | 0.321 (epoch 40) | 0.358 (epoch 39) |
| Epoch reaching 90% of best | 27 | 21 |
| Final val box loss | 1.690 (box/CIoU) | 0.596 (GIoU) |
| Relative variation of val box loss over last 5 epochs (std / mean) | 0.0083 | 0.0142 |
| Wall-clock training time | 469 s | 1,921 s |

Observations:

- **Speed of convergence (in epochs):** RT-DETR-L reached 90% of its best validation mAP earlier (epoch 21 vs. 27), and was already at mAP@0.50 = 0.46 after epoch 1, helped by its pretrained weights. In wall-clock time, YOLOv8s was about 4× faster to train.
- **Still improving:** the best epoch for both models is at or near the last epoch (40 and 39), so both are probably under-trained at 40 epochs. Longer training would likely raise both scores.
- **Early instability:** YOLOv8s validation mAP was near zero in most of epochs 2–7 (apart from a brief rise at epoch 5), and its validation classification loss spiked to several hundred (about 1,000 at the peak) in the first epochs before settling. RT-DETR-L showed a collapse at epoch 4 (mAP@0.50:0.95 about 0.005) and a dip at epoch 9, and recovered each time. Both detectors were therefore unstable early in fine-tuning on this small dataset.
- **Box-regression stability:** the loss over the last five epochs varied slightly less for YOLOv8s (0.0083 vs. 0.0142). The two models use different box losses (CIoU+DFL vs. GIoU+L1), so the absolute loss values cannot be compared directly. Some validation-loss points for RT-DETR-L are missing in the log (gaps in the dashed lines), so its validation loss curve is less complete.
- **Validation → test:** the models improved from validation to test (best val mAP@0.50:0.95 0.321 / 0.358 vs. test 0.374 / 0.381). Because the val and test sets are small and different, this should not be read as a real generalization gain.

---

## 6. Qualitative Failure Analysis

### 6.1 Side-by-Side Comparison (4 challenging test images)

![Side-by-side comparison: ground truth, classical, YOLOv8s, RT-DETR-L](images/qualitative_comparison.png)

Columns: Ground truth (green) | Classical HOG+LBP+SVM after HNM | YOLOv8s | RT-DETR-L.
Box colours for predictions: cyan = true positive, red = false positive, magenta = glare-induced false positive.

Two images were selected for clustered ulcers (rows 1–2) and two for heavy glare (rows 3–4). Rows 3 and 4 look like the same foot photograph, so they are probably near-duplicate images in the test split (see Limitations).

| Row | Image type | Classical (after HNM) | YOLOv8s | RT-DETR-L |
|---|---|---|---|---|
| 1 | Clustered, 3 ulcers (low-contrast pale skin) | Hundreds of overlapping red false positives, only a few cyan matches | No detection ≥ 0.25 (all 3 missed) | No detection ≥ 0.25 (all 3 missed) |
| 2 | Clustered, 3 ulcers (one large, two small ones adjacent to it) | Dense false positives, magenta glare false positives near the bright logo at the bottom right | All 3 ulcers detected, no false positives | All 3 ulcers detected, no false positives |
| 3 | Heavy glare / bright background (paper ruler) | Many magenta glare false positives over the bright regions | 1 true positive, no false positives | 1 true positive, no false positives |
| 4 | Same scene as row 3 | Same pattern as row 3 | 1 true positive, no false positives | 1 true positive, no false positives |

Findings:

1. **Specular glare:** the classical detector is badly affected by bright regions (magenta boxes cover the glare and bright background). Both deep detectors ignore these regions, which matches the glare false positive counts in Section 4.3 (1 each, versus 520 for the classical detector).
2. **Clustered ulcers:** in row 2 both deep detectors correctly separated one large and two smaller adjacent ulcers, so NMS at IoU 0.50 did not remove true neighbouring lesions in this example, probably because the boxes overlap only a little. This example therefore does not show the NMS failure discussed in Question 1.
3. **Missed lesions:** row 1 is a failure case for both deep detectors (all three ulcers missed at confidence 0.25). The scores of any lower-confidence predictions on this image were not recorded, so it is unknown whether a lower threshold would recover them.
4. **CNN vs Transformer:** on these four images the two deep detectors behave the same, so no qualitative difference between them can be claimed from this sample.

---

## 7. Stage 4 — Handwritten Localization and NMS Verification

### 7.1 Boxes Used

The pair B1, B2 are two high-scoring duplicate predictions from YOLOv8s (confidence ≥ 0.05, NMS relaxed to IoU 0.95 so that both survive) on the same ulcer in test image `image236_png.rf.fbce8f0357de0645a7617a58515033ff.jpg`.

Boxes are `[x1, y1, x2, y2]` in pixels.

| Box | Coordinates | Confidence |
|---|---|---|
| B1 (prediction) | [161, 231, 375, 429] | 0.929 |
| B2 (prediction) | [163, 225, 383, 432] | 0.872 |
| Bgt (ground truth) | [159, 226, 378, 433] | — |

![Stage 4 boxes: ground truth (green), B1 (cyan), B2 (orange)](images/stage4_boxes.png)

### 7.2 IoU between B1 and Bgt (step by step)

1. **Area of B1:** width = 375 − 161 = 214, height = 429 − 231 = 198, area = 214 × 198 = **42,372**
2. **Area of Bgt:** width = 378 − 159 = 219, height = 433 − 226 = 207, area = 219 × 207 = **45,333**
3. **Intersection box:**
   - x1 = max(161, 159) = 161, y1 = max(231, 226) = 231
   - x2 = min(375, 378) = 375, y2 = min(429, 433) = 429
   - width = 375 − 161 = 214, height = 429 − 231 = 198
   - Intersection = 214 × 198 = **42,372** (B1 lies completely inside Bgt)
4. **Union:** 42,372 + 45,333 − 42,372 = **45,333**
5. **IoU = 42,372 / 45,333 = 0.9347**

### 7.3 GIoU between B1 and Bgt (step by step)

1. **Smallest enclosing box C:**
   - x1 = min(161, 159) = 159, y1 = min(231, 226) = 226
   - x2 = max(375, 378) = 378, y2 = max(429, 433) = 433
   - Area(C) = (378 − 159) × (433 − 226) = 219 × 207 = **45,333**
2. **GIoU = IoU − (Area(C) − Union) / Area(C)**
   = 0.9347 − (45,333 − 45,333) / 45,333
   = 0.9347 − 0
   = **0.9347**

GIoU equals IoU here because B1 is entirely inside Bgt, so the enclosing box is Bgt itself and the penalty term is zero.

### 7.4 NMS (IoU threshold = 0.50) between B1 and B2

1. **Area of B2:** (383 − 163) × (432 − 225) = 220 × 207 = **45,540**
2. **Intersection of B1 and B2:**
   - x: max(161, 163) = 163 to min(375, 383) = 375, width = 212
   - y: max(231, 225) = 231 to min(429, 432) = 429, height = 198
   - Intersection = 212 × 198 = **41,976**
3. **Union:** 42,372 + 45,540 − 41,976 = **45,936**
4. **IoU(B1, B2) = 41,976 / 45,936 = 0.9138**
5. **Greedy NMS:**
   - Sort by score: B1 (0.929) first, B2 (0.872) second.
   - Keep B1. Compare B2 with B1: IoU = 0.9138 > 0.50, so **B2 is suppressed**.
   - Result: **B1 survives, B2 is suppressed.**

### 7.5 Verification Against Code

| Quantity | Hand calculation | Code output |
|---|---|---|
| Intersection (B1, Bgt) | 42,372 | 42,372 |
| Union (B1, Bgt) | 45,333 | 45,333 |
| Enclosing area | 45,333 | 45,333 |
| IoU (B1, Bgt) | 0.9347 | 0.93468 (own implementation), 0.93468 (torchvision `box_iou`) |
| GIoU (B1, Bgt) | 0.9347 | 0.93468 (own implementation), 0.93468 (torchvision `generalized_box_iou`) |
| IoU (B1, B2) | 0.9138 | 0.91379 |
| NMS survivor at 0.50 | B1 (index 0) | `[0]` (own implementation), `[0]` (torchvision `nms`) |

The hand calculation matches the code exactly.

Extra observation: B2 actually fits the ground truth slightly better than B1 (IoU 0.9508 and GIoU 0.9506 for B2 vs. 0.9347 for B1), but NMS keeps B1 because it ranks boxes by confidence, not by localization quality. This is one of the known weaknesses of score-based NMS.

---

## 8. Analytical Assessment Questions

### Question 1 — The NMS Dilemma in Clustered Ulcers

**Why a fixed NMS threshold discards true lesions.** Dense CNN detectors (like YOLOv8) assign several nearby predictions to each ground-truth object during training, so at inference they produce many duplicate boxes per lesion. Greedy NMS removes duplicates with a fixed rule: keep the highest-scoring box and delete every box whose IoU with it exceeds the threshold (here 0.50). The rule uses only box overlap and cannot tell a duplicate of the same ulcer from a different ulcer. For small, adjacent ulcers the boxes are small, so a shift of only a few pixels produces a high IoU. For example, two 20×20 px boxes offset by 6 px have IoU = 280 / 520 ≈ 0.54, which is above 0.50, so the second (real) lesion is deleted. Raising the threshold keeps neighbours but lets more duplicates through (more false positives), so one fixed value cannot be right for both cases.

**How DETR / RT-DETR avoids this.** DETR-style models predict a fixed set of object queries and train them with **Hungarian bipartite matching**: each ground-truth box is matched to exactly one query by minimizing a matching cost (classification cost + L1 + GIoU box cost), and all unmatched queries are trained to predict "no object". This one-to-one assignment penalizes duplicate predictions during training, and the decoder's self-attention lets queries communicate, so each lesion ends up with one confident query. At inference the top-scoring queries are used directly and **no NMS is needed**, so two adjacent lesions are not removed because of box overlap.

**What our experiment shows.** In the clustered example (row 2 of Section 6.1), YOLOv8s with NMS at 0.50 and RT-DETR-L both found all three ulcers, so the NMS problem did not appear on this image. The lesions there are not small and overlap little. The benefit of set prediction for tightly packed tiny lesions is therefore a design argument, and was not measured in this experiment.

### Question 2 — Image Pyramids vs. Feature Pyramid Networks

| Aspect | Image Pyramid (our classical detector) | Feature Pyramid Network (YOLOv8s / RT-DETR) |
|---|---|---|
| Mechanism | Rescale the image to several sizes and run the detector on each | Run the backbone once and build multi-scale feature maps (strides 8/16/32) with a top-down path and lateral connections |
| Computation | Cost grows with the number of scales and number of windows, and features are recomputed for every window (our run: 5 window sizes, stride 16, **0.69 FPS**) | Features are shared; one backbone pass plus a small fusion cost (YOLOv8s: 28.6 GFLOPs, **74.8 FPS**) |
| Detail for tiny objects | Every scale keeps full pixel detail, but upscaling adds no new information and the handcrafted descriptors (HOG/LBP) carry little semantic meaning | The high-resolution level (stride 8) receives semantic information from deeper levels through the top-down path, so small objects get both fine detail and context |
| Weakness | Very slow, many redundant windows and false positives | Fine detail is still reduced by early downsampling, so objects well below 32×32 px can fade at stride 8 or more |

In short, the image pyramid keeps spatial detail at the price of heavy repeated computation and weak features, while FPN is far cheaper and has stronger semantics, but depends on the detail that survives the backbone. The measured speed gap (0.69 vs. 74.8 FPS) and accuracy gap (mAP@0.50 0.030 vs. 0.605) in our results agree with this. Our dataset had no ulcers smaller than 32×32 px, so the tiny-lesion advantage of FPN was **not** tested empirically.

### Question 3 — Clinical Risk Trade-Offs (False Positives vs. False Negatives)

In screening, a missed early or small ulcer (false negative) is usually more harmful than an extra flagged region (false positive) that a clinician can dismiss in seconds. I would therefore bias the system toward **sensitivity**, then control false alarms with additional measures.

**Threshold tuning**

- Choose the confidence threshold on the validation set from the precision–recall or FROC curve: set a target sensitivity first (for example at least 95%), then pick the highest threshold that reaches it and report the resulting false positives per image.
- Our current operating point (confidence 0.25) misses 38/84 (YOLOv8s) and 35/84 (RT-DETR-L) ulcers, which is too many for screening. A lower threshold would raise recall at the cost of more false positives. The notebook does not evaluate lower thresholds, so the exact trade-off still has to be measured.
- Use two tiers: high-confidence detections are shown as alerts, and lower-confidence ones go to a "review" list, so clinicians are not flooded.
- Calibrate scores (for example temperature scaling) so that a threshold has a stable meaning.

**Loss formulation**

- **Focal loss** (γ ≈ 2, higher α for the ulcer class) down-weights the many easy background pixels/anchors so training focuses on hard examples, such as small or faint ulcers. This run used the models' default classification losses, not focal loss, so this would be a change to test.
- **CIoU / GIoU loss** improves localization (overlap, center distance, aspect ratio). For tiny lesions, where a shift of a few pixels changes IoU a lot, a scale-aware box loss would be a useful addition.
- Add an explicit asymmetric cost (for example weight false negatives more than false positives in the loss or sample weights), and include glare patches as hard negatives so the model learns glare is not an ulcer.

**Reducing glare false alarms without hurting sensitivity**

- Hard negative mining on glare regions, glare-aware augmentation, and specular-highlight suppression or inpainting before detection.
- Evaluate with sensitivity at a fixed number of false positives per image rather than mAP alone, and keep a clinician in the loop for the final decision.

---

## 9. Limitations and Honest Notes

- **No small ulcers in this dataset** (0% below 32×32 px), so AP_small is not measurable and the tiny-lesion trap was not tested. The results should not be used to claim anything about tiny ulcers.
- **Small test set:** 71 images and 84 ulcers, one training run per model, one seed. Differences between YOLOv8s and RT-DETR-L (about 0.02 mAP) are within what could be noise.
- **Possible near-duplicate images:** rows 3 and 4 of the qualitative figure look like the same photo. Roboflow exports often contain augmented copies of the same source image; if copies of one image appear in both train and test, scores could be optimistic. This was not checked and is worth verifying.
- **Classical baseline is weak** and was run with limited budget (600 training images for patches, 200 for hard-negative mining, one HNM round, linear SVM). It should not be taken as the best a classical method can do.
- **Under-trained deep models:** best validation scores came at or near the final epoch.
- **FPS is not directly comparable across paradigms:** the deep models ran on a T4 GPU, the classical detector is a Python/OpenCV CPU pipeline, and the figures include per-image pre/post-processing.
- **Two metric toolkits:** the main table uses pycocotools; Ultralytics' own validation gives slightly different values (Section 4.4).
- **Glare definition** is a simple brightness/saturation mask, so the glare-FP counts are approximate.

---

## 10. Files and Reproducibility

- Notebook: `FA23_BAI_034_Lab_14.ipynb` (runs on Google Colab with a T4 GPU; dataset zip expected on Google Drive)
- Figures used in this report (in the `images/` folder next to this file):
  - `training_curves.png`
  - `convergence_comparison.png`
  - `qualitative_comparison.png`
  - `stage4_boxes.png`
