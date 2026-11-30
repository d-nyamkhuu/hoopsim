# Basketball Video Analytics: Models, Label Formats and What the Simulator Must Export

Research date: 2026-11-16. Purpose: make the Blender basketball simulator export labels that drop straight into the training pipelines people actually use for basketball and sports video analytics.

## 0. How to read this report

**Provenance tags** are used on every schema claim:

- **[V]** verified: read this session in a primary source (paper text, official repo code or README, official docs). The URL is cited.
- **[I]** inferred: derived from verified material (for example, class index order inferred from alphabetical class lists, or a coordinate computed from verified dimensions). The derivation is stated.
- **[U]** unverified: widely used convention or recalled knowledge that was not confirmed from a primary source this session. Treat as "check before relying on it".
- **[S]** secondary: read this session, but from a secondary source (Wikipedia, a government sports-dimension guide, a search-engine summary or snippet) rather than the primary document.

Model-family names in the tables (for example PARSeq, OSNet, SlowFast, VideoMAE, ActionFormer, BMN, RTMPose, Mask2Former, HRNet) are general domain knowledge and are not individually sourced. Only the models tied to a cited pipeline (RF-DETR, SAM2, SmolVLM2, ResNet, ViTPose++, SigLIP/UMAP/K-means, TrackNet, MixSort, DeepLabv3) were seen in sources this session.

**Access notes.** Roboflow Universe pages returned HTTP 403 to automated fetching, so Roboflow class lists below come from Roboflow's own notebooks (GitHub), Roboflow blog posts, the `roboflow/sports` code, and search-engine snippets. They are labelled accordingly. The FIBA rulebook PDF could not be retrieved (404 or too large), so FIBA dimensions come from a government sports-dimension guide that paraphrases the FIBA rules, plus Roboflow's FIBA preset.

---

## 1. Conventions that the exporter must pin down

Mismatched conventions are the most common silent bug when converting synthetic labels. These are the conventions each target format uses.

### 1.1 Pixel coordinates

| Format | Box encoding | Origin / indexing | Units | Source |
|---|---|---|---|---|
| COCO JSON | `[x, y, width, height]` with top-left corner | top-left corner of image, **0-indexed** | absolute pixels | [V] COCO format page |
| COCO keypoints | `[x1, y1, v1, ...]` | 0-indexed | absolute pixels | [V] COCO format page |
| YOLO txt (Ultralytics) | `x_center y_center width height` | image-relative | **normalized 0-1** | [V] Ultralytics docs |
| MOTChallenge gt.txt | `bb_left, bb_top, bb_width, bb_height` | **1-based**: "the top left corner corresponds to (1, 1)" | absolute pixels | [V] MOT16 paper |
| AVA CSV | `x1, y1, x2, y2` (corners) | image-relative | **normalized 0-1** | [V] AVA sample rows in mmaction2 tests; [V] AVA download page |
| TrackNet CSV | ball centre `X, Y` | original-resolution pixels, `(0, 0)` used when there is no ball | absolute pixels | [V] TrackNetV3 `dataset.py` |
| SoccerNet calibration / GSR lines | point lists | image-relative | normalized `x`, `y` | [V] SoccerNet-GSR paper (sample JSON) |

### 1.2 World / court frames used by existing datasets

| Dataset / tool | Origin | Axes | Units | Source |
|---|---|---|---|---|
| Roboflow `sports` basketball config | court corner (vertex 0) | x along court length (0 to length), y along court width (0 to width), planar only | cm (or feet) | [V] `roboflow/sports@feat/basketball` `sports/basketball/config.py` |
| DeepSportradar / Keemotion (calib3d) | "far-left corner of the basketball court as seen from the main camera setup, on the inner side of the court lines" | **z pointing downward**; x/y directions are only in a figure | cm | [V] deepsport_utilities `calibration.md` (GitLab) |
| SoccerNet-GSR (soccer) | pitch centre mark | X toward the right goal, Y along the middle line toward the camera, **Z toward Earth's centre (down)** | metres (implicit) | [V] SoccerNet-GSR paper |
| SoccerNet camera calibration JSON | not restated | pan/tilt/roll as ZXZ intrinsic rotations, `position_meters` | metres | [V] sn-calibration README |
| Blender | scene origin | **Z up**, right-handed; camera looks down its local -Z with +Y up | metres (default) | [U] Blender convention |

**Recommendation.** Use one canonical simulator world frame: **origin at centre court on the floor, +X toward the "right" basket (as seen from the main broadcast camera), +Y toward the far sideline, +Z up, metres**. Store the court type (`NBA` or `FIBA`) and a fixed transform to each derived frame: Roboflow corner frame (cm), DeepSportradar frame (cm, z down) and SoccerNet-GSR style (centre, z down). Export the camera as OpenCV-style `K`, `R`, `t` (world to camera, camera +Z forward, +Y down), and also the raw Blender camera (location, quaternion, lens mm, sensor width, sensor fit, shift_x/y). The Blender-to-OpenCV camera-axis flip is a fixed `diag(1, -1, -1)` on the camera frame [U, standard]. Document it once and unit-test it by reprojecting court keypoints.

---

## 2. Model tasks and recommended label formats

| Task | Typical model families (real pipelines) | Canonical training label format(s) | Notes / sources |
|---|---|---|---|
| Player / referee / ball / rim detection | YOLOv5/8/11 (Ultralytics), RF-DETR, DETR family, Faster R-CNN | **YOLO txt + data.yaml**, **COCO JSON** | Roboflow basketball pipeline uses RF-DETR with a 10-class detector [V] (Roboflow notebook). SoccerSynth-Detection exports YOLO [V]. |
| Small, fast ball detection or tracking | TrackNet v1/v2/v3 (heatmap U-Net over a stack of frames), YOLO with high input resolution or tiling | **TrackNet CSV** (`Frame,Visibility,X,Y`) per clip, plus YOLO/COCO boxes for detector-style models | TrackNet: 640x360 input, Gaussian heatmap σ²=10 [V]. TrackNetV3: 512x288 input, binary disk of radius σ=2.5 px, `seq_len` 8 [V]. |
| Hoop / rim / backboard detection | YOLO / RF-DETR class `rim`, `hoop`, `backboard` | YOLO / COCO boxes (optionally keypoints for rim centre and backboard corners) | Roboflow `rim` class [V]; community datasets use `Hoop`, `Backboard` [S, search snippets]. |
| Multi-object tracking (MOT) | Tracking-by-detection: SORT, DeepSORT, ByteTrack, BoT-SORT, MixSort (SportsMOT); SAM2 mask propagation (Roboflow basketball) | **MOTChallenge `gt.txt` + `seqinfo.ini`** (SportsMOT layout); COCO-video conversion via `mot_to_coco.py` | SportsMOT follows the MOT17 layout [V]. ByteTrack, BoT-SORT and DeepSORT repos confirmed to exist [V]. Roboflow tracks players with SAM2 [V]. |
| Player re-identification | OSNet/ResNet/CLIP-ViT embeddings with metric learning | Crops in folders, ID-encoded filenames (query/gallery split) | DeepSportradar re-ID filename: person-id, sequence, frame [V]. Market-1501-style `PPPP_cXsY_FFFFFF_NN.jpg` [U]. |
| Jersey number recognition | Detect number (class `number`), then OCR/VLM (SmolVLM2, PARSeq) or a 00-99 classifier (ResNet) | Crop image + string label (JSONL); tracklet-level JSON `{player_id: number, -1 = not visible}` (SoccerNet) | Roboflow: SmolVLM2 86% vs ResNet 93% accuracy on 3.6k NBA crops [V]. SoccerNet jersey GT format [V]. |
| Team classification | Unsupervised: SigLIP embeddings, UMAP, K-means (k=2); or colour histograms; or supervised classifier | Usually no labels at train time. For evaluation: per-track `team` attribute (left/right or team id) | Roboflow method [V]. SoccerNet-GSR `attributes.team` = left/right [V]. |
| Court keypoints / field registration / homography | YOLO-pose / RF-DETR keypoint models (Roboflow 33 court points); HRNet heatmaps of keypoints and line extremities (soccer), KpSFR grid keypoints, TVCalib (segment-based camera optimisation) | **COCO keypoints JSON** (one `court` instance, 33 keypoints, v flags) or **YOLO-pose txt**; per-frame homography or camera params JSON | Roboflow basketball-court-detection-2: 33 landmarks, class `court`, COCO keypoint export [V] (Roboflow blog). "No Bells Just Whistles": 23 lines + keypoint sets, σ=22 px heatmaps [V]. |
| Court line segmentation | DeepLabv3 / U-Net semantic segmentation | Per-pixel semantic mask (one class per line); or SoccerNet-style polyline JSON | DeepSportradar calibration baseline "predicts the 20 lines of the basketball court" with DeepLabv3 [V]. SoccerNet: 26 line/element classes as point lists [V]. |
| Camera calibration (full 3D) | Line/keypoint detection then PnP or optimisation; direct regression | K, R, T (+ distortion) per frame: DeepSportradar `Calib`; SoccerNet `camera_{i}.json` | [V] both repos. |
| Player pose | ViTPose / ViTPose++, YOLO-pose, HRNet, RTMPose | **COCO keypoints (17)** or YOLO-pose `kpt_shape: [17, 3]` | Roboflow basketball notebooks use ViTPose++ (`usyd-community/vitpose-plus-large`) [V]. TrackID3x3 uses 10 joints [V]. |
| Instance segmentation (players) | Mask R-CNN, Mask2Former, YOLO-seg | **COCO JSON** with polygon or RLE `segmentation`; YOLO-seg polygons | DeepSportradar: COCO format, one class (human, id 0) [V]. |
| Ball 3D localisation | Ball detection, then diameter regression, then back-projection with calibration | Ball centre 3D (cm, world), `visible` flag, ball size in px, calibration | DeepSportradar ball challenge: metric is MADE (mean absolute diameter error) [V]; deepsport item keys `image`, `calib`, `ball{center, visible}` [V]. |
| Player 2D/3D court position (game state) | Detection + tracking + homography (bottom-centre of box to court plane) | SoccerNet-GSR `Labels-GameState.json` (`bbox_image`, `bbox_pitch`, `track_id`, `attributes{role, jersey, team}`) | [V] GSR paper. TrackID3x3 reuses this as TI-HOTA (τ = 1 m) [V]. |
| Action recognition (clip-level) | TSN, I3D, SlowFast, VideoMAE; skeleton-based PoseC3D | Kinetics-style CSV (`label, youtube_id, time_start, time_end, split, is_cc`) or folder-per-class; SpaceJam: 16-frame player-centred clips + joints `.npy` | Kinetics header [V]; SpaceJam [V]. |
| Temporal action localisation | ActionFormer, BMN, etc. | ActivityNet JSON (`database -> video -> annotations[{segment:[start,end], label}]`) | [V] ActivityNet v1.3 JSON. |
| Spatio-temporal action detection (per player) | SlowFast + detector, VideoMAE-AVA | **AVA CSV**: `video_id, timestamp, x1, y1, x2, y2, action_id, person_id` | [V] AVA download page and sample rows. |
| Event spotting (instantaneous) | NetVLAD++/CALF/E2E-Spot, T-DEED | **SoccerNet Labels-v2-style JSON** (`gameTime`, `label`, `position` in ms, `team`, `visibility`) | [V] fields used by the SoccerNet evaluator (with exceptions noted in 3.6). |
| Shot outcome (made/missed) | Detector classes (`ball-in-basket`, `player-jump-shot`) with temporal logic; 3D CNN clip classifiers | Detector boxes; clip labels (Basketball-51: 2p/3p/ft/mp × make/miss) | Roboflow `ShotEventTracker` logic [V]; Basketball-51 [V]. |
| Ball possession | Detector class `player-in-possession`; nearest-player heuristics | Per-frame `possessor_track_id` or detector class | Roboflow class [V]. |
| 3D ball trajectory | Multi-view triangulation; monocular physics fitting | Per-frame ball 3D position + events (bounce, rim contact) | APIDIS: approximate 3D for one minute [V]; Kubric-style contact events [V]. |

---

## 3. Field-level format specifications

### 3.1 COCO JSON (detection, keypoints, panoptic) [V]

Source: COCO data format page source, `https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/format-data.htm` (rendered at `https://cocodataset.org/#format-data`).

Top level: `info`, `images`, `annotations`, `licenses` (+ `categories`).

- `image`: `id` int, `width`, `height`, `file_name`, `license`, `flickr_url`, `coco_url`, `date_captured`.
- Detection `annotation`: `id`, `image_id`, `category_id`, `segmentation` (RLE or list of polygons), `area` float, `bbox` `[x, y, width, height]`, `iscrowd` 0/1. Boxes are "measured from the top left image corner and are 0-indexed". A single occluded object may need multiple polygons.
- `categories[]`: `id`, `name`, `supercategory`.
- Keypoint `annotation` adds `keypoints` `[x1, y1, v1, ...]` (length 3k) and `num_keypoints` (count with v > 0). Visibility: **v=0 not labeled (x=y=0), v=1 labeled but not visible, v=2 labeled and visible**.
- Keypoint `categories[]` adds `keypoints` (list of k names) and `skeleton` (list of index pairs, 1-based in the official person category [U]).
- Panoptic: per-image `annotation{image_id, file_name, segments_info[]}`. PNG ids are `R + G*256 + B*256^2`. `segment_info{id, category_id, area, bbox, iscrowd}`. Categories add `isthing` and `color`.

COCO-17 person keypoint order [V, from Ultralytics coco8-pose.yaml]: `nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle`.

Example detection annotation (illustrative):

```json
{"id": 101, "image_id": 7, "category_id": 3, "bbox": [812.0, 233.5, 41.0, 118.0],
 "area": 3120.4, "iscrowd": 0, "segmentation": [[812.0, 240.1, 830.2, 233.5, 853.0, 351.5, 815.4, 350.0]]}
```

**Simulator note.** COCO allows extra fields per annotation, which `pycocotools` ignores [U]. Add `track_id`, `occlusion`, `truncation`, `team_id`, `jersey_number` and `role` as extra keys rather than inventing a new format.

### 3.2 Ultralytics YOLO (detect, segment, pose) and data.yaml [V]

Sources: `https://docs.ultralytics.com/datasets/detect`, `/datasets/segment`, `/datasets/pose` (via Context7 `/websites/ultralytics`).

- One `.txt` per image with the same stem. One row per object. All coordinates are normalized to 0-1.
- **Detect:** `<class> <x_center> <y_center> <width> <height>`.
- **Segment:** `<class> <x1> <y1> <x2> <y2> ... <xn> <yn>`, polygon with at least 3 points. Rows can differ in length. Every object needs a polygon.
- **Pose:** `<class> <x> <y> <w> <h> <px1> <py1> [<v1>] ... <pxn> <pyn> [<vn>]`. Visibility: 0 = not labeled, 1 = labeled but occluded, 2 = labeled and visible.
- **data.yaml** keys: `path`, `train`, `val`, `test`, `names` (index to name map). Pose adds `kpt_shape: [K, 2 or 3]` and `flip_idx` (left/right swap permutation used by flip augmentation). Optional `kpt_names`.

Reference pose YAML (coco8-pose, abridged):

```yaml
path: coco8-pose
train: images/train
val: images/val
kpt_shape: [17, 3]
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
names:
  0: person
```

**Court keypoints in YOLO-pose.** Treat the whole court as one object of class `court` with K = 33 points. Points outside the image get `0 0 0`. The box can be the visible court-floor extent clipped to the image [I]. A court-specific `flip_idx` (horizontal image flip swaps the left and right halves of the court) is given in section 4.4.

### 3.3 MOTChallenge gt.txt, seqinfo.ini, SportsMOT layout [V]

Source: MOT16 paper (Milan et al., arXiv 1603.00831), Table 5 and Table 6; SportsMOT README `https://github.com/MCG-NJU/SportsMOT`.

CSV with 9 values per line, one object instance per line:

| Pos | Name | GT meaning | Detection/result meaning |
|---|---|---|---|
| 1 | frame | frame number (1-based, image `000001.jpg`) | same |
| 2 | id | trajectory ID | -1 for detections |
| 3 | bb_left | top-left x (pixels, **1-based**) | same |
| 4 | bb_top | top-left y | same |
| 5 | bb_width | width in pixels | same |
| 6 | bb_height | height in pixels | same |
| 7 | conf | **flag: 1 = consider, 0 = ignore** | detector confidence |
| 8 | class | object type (MOT16 IDs below) | ignored (-1) |
| 9 | visibility | **visibility ratio 0-1 "due to occlusion and due to image border cropping"** | ignored (-1) |

MOT16 class IDs: 1 Pedestrian, 2 Person on vehicle, 3 Car, 4 Bicycle, 5 Motorbike, 6 Non motorized vehicle, 7 Static person, 8 Distractor, 9 Occluder, 10 Occluder on the ground, 11 Occluder full, 12 Reflection.

MOT paper GT example: `1, 1, 794.2, 47.5, 71.2, 174.8, 1, 1, 0.8`.

**SportsMOT** [V]: "organized in the form of MOT Challenge 17". 240 clips (basketball, football, volleyball), 720p, 25 FPS, average 485 frames per clip, more than 150K frames and 1.6M boxes. "All players on the court are supposed to be tracked" (arXiv 2304.05170 abstract). The README does not say whether referees are excluded [U]. GT example rows `1, 7, 749, 217, 34, 125, 1, 1, 1`, which reads as conf=1, class=1, visibility=1 constant [I]. Per-sport clip counts are not stated on the README [U].

Layout:

```
splits_txt/{basketball,volleyball,football,train,val,test}.txt
scripts/{mot_to_coco.py, sportsmot_to_trackeval.py}
dataset/{train,val}/<VIDEO_NAME>/{gt/gt.txt, img1/000001.jpg..., seqinfo.ini}
dataset/test/<VIDEO_NAME>/{img1/, seqinfo.ini}
```

`seqinfo.ini` [V, SportsMOT example]:

```ini
[Sequence]
name=v_-6Os86HzwCs_c001
imDir=img1
frameRate=25
seqLength=825
imWidth=1280
imHeight=720
imExt=.jpg
```

(The `[Sequence]` header follows MOT17 practice [U].)

Simulator implication: the simulator knows the true visibility, so fill column 9 with the true visible-pixel ratio. Fill column 7 with 0 for people who should be ignored (for example bench players or spectators, if the class policy excludes them). Use custom class IDs (1 player, 2 referee, 3 ball, and so on), documented in a sidecar file, because standard MOT tools only score class 1 [U].

### 3.4 Re-identification crop datasets

- **DeepSportradar player re-ID** [V] (`https://github.com/DeepSportradar/player-reidentification-challenge`): sequences of 20 frames. The query is the person at the first frame, and the gallery is the same identities in frames 2-20. Filename fields: "the first one is the person-id; the second one is the sequence where the image was taken", and the third is the frame number. Train has 436 ids and 8,569 images. Metric is mAP.
- **Market-1501 convention** [U]: `0001_c1s1_001051_00.jpg` = person id, camera, sequence, frame, box index. Most torchreid-style loaders parse this.
- Simulator: export crops named `{track_id:04d}_c{camera_id}s{sequence_id}_{frame:06d}_{k:02d}.jpg` plus a CSV with occlusion ratio, so it can be read as Market-style or DeepSportradar-style [I].

### 3.5 TrackNet ball labels

**Original TrackNet (tennis)** [V] (arXiv 1907.03698): each frame has "Frame Name", "Visibility Class", "X", "Y", "Trajectory Pattern".

- Visibility Class: **0 = ball not within frame; 1 = easily identified; 2 = in frame but not easily identified; 3 = occluded by other objects**. Blurred or occluded positions were labeled with help from neighbouring frames.
- X, Y: pixel coordinates. For blurred afterimages, the label is "the latest position of the ball's trace".
- Trajectory Pattern: **0 flying, 1 hit, 2 bouncing**.
- GT heatmap: amplified 2D Gaussian with **σ² = 10** (ball radius about 5 px), at 640x360 input.

**TrackNetV2/V3 (badminton) CSV** (`https://github.com/qaz812345/TrackNetV3`):

- Columns `Frame, Visibility, X, Y` [V, README and `dataset.py`].
- X, Y are in **original image pixels**: code scales by `w / WIDTH` with WIDTH=512 and HEIGHT=288 [V].
- `(0, 0)` means no ball, and that frame gets an empty heatmap [V].
- Visibility is binary 0/1 [I, it is used as a binary flag in predictions].
- GT "heatmap" is a binary disk of radius σ = 2.5 px at 512x288 [V, `_get_heatmap`].
- Layout: `data/{train,val,test}/matchN/{csv/<rally>_ball.csv, frame/<rally>/0.png..., video/<rally>.mp4}` [V].

Example (illustrative):

```
Frame,Visibility,X,Y
0,1,645,212
1,1,652,205
2,0,0,0
```

Simulator: export the TrackNet CSV per clip **and** a richer ball CSV carrying the original 4-level visibility class, blur streak endpoints and 3D position (section 8).

### 3.6 SoccerNet action spotting (Labels-v2.json) and prediction format

Sources: SoccerNet evaluator code `SoccerNet/Evaluation/ActionSpotting.py` and `utils.py` (`https://github.com/SoccerNet/SoccerNet`), `https://github.com/SoccerNet/sn-spotting` (Evaluation README).

- Labels file: top-level `annotations` list. Each item has `gameTime` (string `"{half} - {mm}:{ss}"`), `label` (string), `position` (**milliseconds**, string), and optionally `visibility`. The evaluator treats `"not shown"` specially [V].
- A `team` field (`home`/`away`/`not applicable`) and the value `"visible"` for shown actions are widely used in Labels-v2 [U, not seen in the evaluator code].
- 17 classes [V, `EVENT_DICTIONARY_V2`]: Penalty, Kick-off, Goal, Substitution, Offside, Shots on target, Shots off target, Clearance, Ball out of play, Throw-in, Foul, Indirect free-kick, Direct free-kick, Corner, Yellow card, Red card, Yellow->red card.
- Ball Action Spotting (Labels-ball.json, 12 classes) [V]: Pass, Drive, Header, High Pass, Out, Cross, Throw In, Shot, Ball Player Block, Player Successful Tackle, Free Kick, Goal.
- Predictions [V]: `{"UrlLocal": "...", "predictions": [{"gameTime": "1 - 0:31", "label": "Ball out of play", "position": "31500", "half": "1", "confidence": "0.0066"}]}`. One `results_spotting.json` per game.

Recommended basketball adaptation [I]: keep identical keys, replace `half` with `period` (1-4, OT), and add `frame`, `team`, `player_track_id` and an `attributes` object.

### 3.7 SoccerNet camera calibration and field-line annotations [V]

Source: `https://github.com/SoccerNet/sn-calibration`.

- Line annotations: each field element has the list of its extremities, as pairs of 2D points. Circles are lists of points; their order "is no longer guaranteed". Normalized x/y [V, from the GSR sample JSON].
- 26 classes: Big rect. left/right {bottom, main, top}; Small rect. left/right {bottom, main, top}; Circle central/left/right; Goal left/right {crossbar, post left, post right}; Middle line; Side line {bottom, left, right, top}.
- Camera file `camera_{frame_index}.json`: `pan_degrees`, `tilt_degrees`, `roll_degrees` (ZXZ intrinsic), `position_meters` [3], `x_focal_length`, `y_focal_length`, `principal_point` [2], optional `radial_distortion` [6], `tangential_distortion` [2], `thin_prism_distortion` [4] (OpenCV full model).
- Metric: JaC@t = TP/(TP+FN+FP) at t = 5 px of reprojection to the annotated lines; final score = Completeness x JaC@5.

### 3.8 SoccerNet Game State Reconstruction (Labels-GameState.json) [V]

Source: SoccerNet-GSR paper (arXiv 2404.11335, sample JSON in the supplement); `https://github.com/SoccerNet/sn-gamestate`.

- `info`: `version`, `game_id`, `id`, `num_tracklets`, `action_position`, `action_class`, `visibility`, `game_time_start/stop`, `clip_start/stop`, `name`, `im_dir`, `frame_rate`, `seq_length`, `im_ext`.
- `images[]`: `is_labeled`, `image_id`, `file_name`, `height`, `width`, `has_labeled_person`, `has_labeled_pitch`, `has_labeled_camera`, `ignore_regions_x/y`.
- Athlete `annotations[]`: `id`, `image_id`, `track_id`, `supercategory`, `category_id`, `attributes{role ∈ player|goalkeeper|referee|other, jersey (string or null), team ∈ left|right (null for non-players)}`, `bbox_image{x, y, x_center, y_center, w, h}`, `bbox_pitch{x_bottom_left, y_bottom_left, x_bottom_right, y_bottom_right, x_bottom_middle, y_bottom_middle}`.
- Pitch `annotations[]`: `supercategory: "pitch"`, `lines{<class name>: [{x, y}, ...]}` (normalized).
- The jersey number is propagated to the whole tracklet if visible in at least one frame. Team is left/right relative to the camera.
- Metric: GS-HOTA. Localisation uses a Gaussian kernel on pitch distance, τ = 5 m, and identity requires all attributes to match.

**This is the closest existing schema to a full "game state" master file. The simulator's canonical per-sequence JSON should be a superset of it** (section 8).

### 3.9 Jersey number datasets

- SoccerNet Jersey [V] (`https://github.com/SoccerNet/sn-jersey`): `images/<player_id>/` thumbnails per tracklet. GT JSON is `{"<player_id>": <int number>}`, with **-1 = not visible**. 2,853 tracklets (+1,211 challenge). Metric: accuracy.
- Roboflow `basketball-jersey-numbers-ocr` [V via blog]: 3.6k NBA 2025 playoff crops, JSONL, imbalanced ("8" 315 times vs "6" 8 times), some of 00-99 missing. **The synthetic generator should balance all 100 numbers (00-99, including 0 vs 00).**

### 3.10 DeepSportradar (ACM MMSports challenges, Keemotion basketball)

- Instance segmentation [V]: COCO JSON, **one class, id 0, "humans" (players, coaches, referees)**. Small: the repo's `gen_annotations.py` output gives trainval 260 images (2,018 annotations), test 64, challenge 84, while the README text says trainval 246 (train 211, val 35); the two are not reconciled in the repo. Metric OM = OIR x DPR (occlusion-focused).
- Camera calibration [V]: `calib3d.Calib` with K, R, T (submission includes kc, C, P, Pinv, Kinv). Undistorted images only, 960x540 challenge inputs, 728 image/calib pairs. Metric: MSE (cm) of projected points. The baseline segments **20 court lines**.
- Ball 3D [V]: items `image`, `calib`, `ball{center: Point3D, visible}`. Task: estimate ball diameter in px from a thumbnail. Metrics MADE (primary), MAPE, MARE.
- World frame [V]: origin far-left court corner (inner line edge), cm, z down.

### 3.11 Temporal and spatio-temporal action formats

- **Kinetics CSV** [V] (`https://s3.amazonaws.com/kinetics/400/annotations/train.csv`): header `label,youtube_id,time_start,time_end,split,is_cc`, about 10 s clips, for example `abseiling,-3B32lodo2M,59,69,train,0`.
- **ActivityNet v1.3 JSON** [V]: `{"version", "taxonomy": [{nodeId, nodeName, parentId, parentName}], "database": {<video_id>: {"duration", "subset", "resolution", "url", "annotations": [{"segment": [start_s, end_s], "label"}]}}}`.
- **AVA v2.2 CSV** [V]: `video_id, middle_frame_timestamp, x1, y1, x2, y2, action_id, person_id`. Boxes are normalized, there is one row per (person, action), and timestamps are at 1 Hz (902-1798 s in AVA). Example: `0f39OWEqJ24,0902,0.031,0.162,0.670,0.995,12,0`. The label map is a pbtxt (`ava_action_list_v2.2.pbtxt`) or `id: name` text in mmaction2. Excluded-timestamps CSV lists `video_id, timestamp` [U for columns].
- **SpaceJam** [V] (`https://github.com/simonefrancia/SpaceJam`): about 32,560 examples. Each example is a 16-frame RGB clip centred on one player (`.mp4`) plus a joints file (`.npy`, (x, y) image coordinates; joint count not stated [U]). Labels are JSON. **10 classes** (from the README histogram): Walk, No Action, Run, Defense, Dribble, Ball in Hand, Pass, Block, Pick, Shoot. Label indices are not documented on the README [U].

---

## 4. Court keypoints

### 4.1 Official dimensions used

| Feature | NBA | FIBA | Sources |
|---|---|---|---|
| Court | 94 x 50 ft (28.65 x 15.24 m) | 28 x 15 m (inner edge of boundary) | [S] Wikipedia table; [V] FIBA venue guide; [S] WA guide |
| 3-pt arc radius (from basket centre) | 23 ft 9 in (7.24 m) | 6.75 m | [V] NBA Rule 1; [S] WA guide |
| 3-pt straight lines from sideline | 3 ft (0.914 m) | 0.90 m | [V] NBA Rule 1; [S] WA guide |
| Basket centre (floor point) from baseline | 5 ft 3 in (1.600 m) | 1.575 m | [I] NBA: backboard 4 ft [U] + 6 in + 9 in rim radius (Roboflow preset 160 cm agrees); [S] WA guide for FIBA |
| Lane (key) width | 16 ft (4.88 m) | 4.90 m | [S] Wikipedia; FIBA [I] from WA guide's 2.45 m from midpoint |
| Free-throw line from baseline | 19 ft (15 ft from backboard face + 4 ft backboard offset) | 5.80 m (far edge) | [V] NBA 15 ft from backboard face; 19 ft total is [I] (depends on the 4 ft offset; Roboflow preset 579 cm agrees); [S] WA guide |
| Centre circle radius | 6 ft (1.83 m) | 1.80 m (outer edge) | [S] Wikipedia (12 ft diameter); [S] WA guide |
| Restricted area / no-charge arc radius | 4 ft (1.22 m) | 1.25 m | [V] NBA Rule 1; [S] WA guide |
| Sideline hash / throw-in line | 28 ft from baseline, 3 ft long | 8.325 m from endline [U: Roboflow preset 830 cm; not retrieved from FIBA text] | [V] NBA Rule 1 |
| Rim | 10 ft high, 18 in inner diameter, inner edge 6 in from backboard | 3.05 m high, about 45 cm | [V] NBA Rule 1; FIBA [U] / Roboflow preset 45 cm |
| Backboard | 6 ft x 3.5 ft; inner rectangle 24 x 18 in | 1.80 x 1.05 m [U] | [V] NBA Rule 1 |

Derived 3-pt junction (where the straight line meets the arc), measured from the baseline [I]:

- NBA: 5.25 + sqrt(23.75² - 22²) = **14.20 ft (4.327 m)**.
- FIBA: 1.575 + sqrt(6.75² - 6.60²) = **2.990 m**.

### 4.2 Roboflow basketball-court-detection-2 keypoint schema (33 points)

Sources:

- [V] Roboflow blog: 33 landmarks, single class `court`, COCO keypoint export with v flags (v=2 visible, v=1 hidden but known, v=0 off-screen and omitted).
- [V] `roboflow/sports` branch `feat/basketball`, `sports/basketball/config.py`, which gives vertex coordinates and edges.
- [V] Roboflow notebooks index the config vertices directly by the model's keypoint output, for both model versions: the 3-second-violation notebook (model `basketball-court-detection-2/10`, branch `feat/basketball_radar`, `sports/configs/basketball.py`) uses `np.array(CONFIG.vertices)[filter]`, and the player-identification and make-or-miss notebooks (model `/14`, branch `feat/basketball`, `sports/basketball/config.py`) use `np.array(config.vertices)[landmarks_mask]`. The two branches have the same 33-vertex order and the same NBA presets, and the `basketball_radar` branch annotates each vertex with the same label string (`# 1`, `# 2`, `# 4`, ... `# 41`). So **model keypoint index i = config vertex i** for both model versions.

Frame: origin = court corner (vertex 0), x along length, y along width. "Left" means low x.

Columns:

- **RF-NBA / RF-FIBA (cm)** are the Roboflow presets.
- **Rule NBA** and **Rule FIBA** are rulebook-derived values. Where they differ from the presets, the delta is shown. Only 3 landmark groups differ (NBA 3-pt junction, NBA sideline hash, FIBA 3-pt junction).
- **Centered** gives the recommended simulator frame (metres, origin at centre court, x toward the right basket, y toward the far sideline). Which physical sideline counts as y = 0 in Roboflow's frame (near or far relative to the camera) is ambiguous [U]. The config's edge comments call the y = 0 edges the "top border", while the `court_corner_indexes` docstring calls vertex 0 "bottom-left". The Centered columns below assume **Roboflow y = 0 maps to simulator -Y**, which is the near sideline if +Y is toward the far sideline. Mirroring y does not change the landmark set, but it does swap indices 1↔4, 2↔3, 7↔8 and so on, so validate against one real labelled image before relying on y orientation.

| Idx | RF label string | Landmark (description) | Rule NBA (x, y) ft | RF-NBA preset (x, y) cm | Rule FIBA (x, y) m | RF-FIBA preset (x, y) cm | Centered NBA (m) | Centered FIBA (m) |
|---|---|---|---|---|---|---|---|---|
| 0 | 01 | Left baseline × sideline y=0 (court corner) | (0, 0) | (0, 0) | (0, 0) | (0, 0) | (-14.326, -7.620) | (-14.000, -7.500) |
| 1 | 02 | Left baseline × 3-pt straight line (y=0 side) | (0, 3) | (0, 91) | (0, 0.90) | (0, 90) | (-14.326, -6.706) | (-14.000, -6.600) |
| 2 | 04 | Left baseline × lane line (y=0 side) | (0, 17) | (0, 518) | (0, 5.05) | (0, 505) | (-14.326, -2.438) | (-14.000, -2.450) |
| 3 | 05 | Left baseline × lane line (y=W side) | (0, 33) | (0, 1006) | (0, 9.95) | (0, 995) | (-14.326, +2.438) | (-14.000, +2.450) |
| 4 | 07 | Left baseline × 3-pt straight line (y=W side) | (0, 47) | (0, 1433) | (0, 14.10) | (0, 1410) | (-14.326, +6.706) | (-14.000, +6.600) |
| 5 | 08 | Left baseline × sideline y=W (court corner) | (0, 50) | (0, 1524) | (0, 15.00) | (0, 1500) | (-14.326, +7.620) | (-14.000, +7.500) |
| 6 | 09 | Left basket centre (config calls it the basket centre; see note) | (5.25, 25) | (160, 762) | (1.575, 7.50) | (157, 750) | (-12.725, 0) | (-12.425, 0) |
| 7 | 10 | Left 3-pt junction, straight line meets arc (y=0 side) | **(14.20, 3)** | **(424, 91)**, Δ = -9 cm | **(2.990, 0.90)** | **(330, 90)**, Δ = +31 cm | (-9.998, -6.706) | (-11.010, -6.600) |
| 8 | 11 | Left 3-pt junction (y=W side) | **(14.20, 47)** | **(424, 1433)**, Δ = -9 cm | **(2.990, 14.10)** | **(330, 1410)**, Δ = +31 cm | (-9.998, +6.706) | (-11.010, +6.600) |
| 9 | 12 | Left free-throw line × lane line (y=0 side), elbow | (19, 17) | (579, 518) | (5.80, 5.05) | (580, 505) | (-8.534, -2.438) | (-8.200, -2.450) |
| 10 | 13 | Left free-throw line centre | (19, 25) | (579, 762) | (5.80, 7.50) | (580, 750) | (-8.534, 0) | (-8.200, 0) |
| 11 | 14 | Left free-throw line × lane line (y=W side), elbow | (19, 33) | (579, 1006) | (5.80, 9.95) | (580, 995) | (-8.534, +2.438) | (-8.200, +2.450) |
| 12 | 15 | Left sideline hash / throw-in line (y=0 sideline) | **(28, 0)** | **(835, 0)**, Δ = -18 cm | (8.325, 0) | (830, 0) | (-5.791, -7.620) | (-5.675, -7.500) |
| 13 | 16 | Left 3-pt arc apex on the court's long axis | (29, 25) | (884, 762) | (8.325, 7.50) | (832, 750) | (-5.486, 0) | (-5.675, 0) |
| 14 | 17 | Left sideline hash / throw-in line (y=W sideline) | **(28, 50)** | **(835, 1524)**, Δ = -18 cm | (8.325, 15.00) | (830, 1500) | (-5.791, +7.620) | (-5.675, +7.500) |
| 15 | 19 | Midcourt line × sideline (y=0) | (47, 0) | (1432, 0) | (14, 0) | (1400, 0) | (0, -7.620) | (0, -7.500) |
| 16 | 21 | Centre court (centre-circle centre) | (47, 25) | (1432, 762) | (14, 7.50) | (1400, 750) | (0, 0) | (0, 0) |
| 17 | 23 | Midcourt line × sideline (y=W) | (47, 50) | (1432, 1524) | (14, 15.00) | (1400, 1500) | (0, +7.620) | (0, +7.500) |
| 18 | 25 | Right sideline hash / throw-in line (y=0) | **(66, 0)** | (2030, 0) | (19.675, 0) | (1970, 0) | (+5.791, -7.620) | (+5.675, -7.500) |
| 19 | 26 | Right 3-pt arc apex | (65, 25) | (1981, 762) | (19.675, 7.50) | (1968, 750) | (+5.486, 0) | (+5.675, 0) |
| 20 | 27 | Right sideline hash / throw-in line (y=W) | **(66, 50)** | (2030, 1524) | (19.675, 15.00) | (1970, 1500) | (+5.791, +7.620) | (+5.675, +7.500) |
| 21 | 28 | Right free-throw line × lane line (y=0), elbow | (75, 17) | (2286, 518) | (22.20, 5.05) | (2220, 505) | (+8.534, -2.438) | (+8.200, -2.450) |
| 22 | 29 | Right free-throw line centre | (75, 25) | (2286, 762) | (22.20, 7.50) | (2220, 750) | (+8.534, 0) | (+8.200, 0) |
| 23 | 30 | Right free-throw line × lane line (y=W), elbow | (75, 33) | (2286, 1006) | (22.20, 9.95) | (2220, 995) | (+8.534, +2.438) | (+8.200, +2.450) |
| 24 | 31 | Right 3-pt junction (y=0) | **(79.80, 3)** | (2441, 91) | **(25.010, 0.90)** | (2470, 90) | (+9.998, -6.706) | (+11.010, -6.600) |
| 25 | 32 | Right 3-pt junction (y=W) | **(79.80, 47)** | (2441, 1433) | **(25.010, 14.10)** | (2470, 1410) | (+9.998, +6.706) | (+11.010, +6.600) |
| 26 | 33 | Right basket centre (see note) | (88.75, 25) | (2705, 762) | (26.425, 7.50) | (2643, 750) | (+12.725, 0) | (+12.425, 0) |
| 27 | 34 | Right baseline × sideline y=0 (corner) | (94, 0) | (2865, 0) | (28, 0) | (2800, 0) | (+14.326, -7.620) | (+14.000, -7.500) |
| 28 | 35 | Right baseline × 3-pt straight line (y=0) | (94, 3) | (2865, 91) | (28, 0.90) | (2800, 90) | (+14.326, -6.706) | (+14.000, -6.600) |
| 29 | 37 | Right baseline × lane line (y=0) | (94, 17) | (2865, 518) | (28, 5.05) | (2800, 505) | (+14.326, -2.438) | (+14.000, -2.450) |
| 30 | 38 | Right baseline × lane line (y=W) | (94, 33) | (2865, 1006) | (28, 9.95) | (2800, 995) | (+14.326, +2.438) | (+14.000, +2.450) |
| 31 | 40 | Right baseline × 3-pt straight line (y=W) | (94, 47) | (2865, 1433) | (28, 14.10) | (2800, 1410) | (+14.326, +6.706) | (+14.000, +6.600) |
| 32 | 41 | Right baseline × sideline y=W (corner) | (94, 50) | (2865, 1524) | (28, 15.00) | (2800, 1500) | (+14.326, +7.620) | (+14.000, +7.500) |

Notes:

- **RF label string** is the config's `labels` list (gaps such as 03, 06, 18 suggest the original annotation template had 41 candidate points, of which 33 are kept) [I]. Whether these strings are the keypoint names inside the COCO export is unverified [U].
- Roboflow presets are integer cm. Right-side values follow from `court_length - value` [V, code]. Preset deltas against the rulebook-derived values: NBA 3-pt junction 424 cm vs 433 cm; NBA sideline hash 835 cm vs 853 cm (28 ft); FIBA 3-pt junction 330 cm vs 299 cm.
- **Indices 6 and 26 (basket centre):** the config places them at the floor point beneath the basket centre, which is not a painted mark. Whether Roboflow annotators clicked the floor projection or the rim itself in images is **unverified**. Export both, as `basket_floor_point` (z = 0) and `rim_center` (z = 3.05 m, 10 ft), and map index 6/26 to the floor point only for homography use. For a Roboflow-compatible label, check against a sample of the real dataset before training.
- **Recommendation:** the simulator should compute keypoint world coordinates from its own court mesh/spec (rulebook values), keep **Roboflow's index order 0-32** for the compatible export, and write the court spec (NBA/FIBA and every dimension) into the dataset metadata. Do not hard-code Roboflow's presets: they are slightly off for three landmark groups, and a homography fit tolerates that, but metric accuracy does not.
- Line-width convention: rules measure some lines to inner edges and some to outer edges, and lines are 2 in (NBA) or 5 cm (FIBA) wide [V]. Define each keypoint at the **intersection of line centrelines** in the sim and document it [I]. Annotators of real data click visually, so this is within line-width noise.

### 4.3 Recommended extended keypoint set (superset, exported in addition)

These points improve homography robustness and enable full 3D calibration (non-coplanar points). All are [I] from rule dimensions:

- Lane: the 2 lane-line hash marks per side on the baseline (NBA: 3 ft outside the lane line, 6 in long), the 4 free-throw-circle hash marks per side (NBA: 13 ft from the baseline, 3 ft from the lane lines), and the lane-space marks.
- Free-throw circle: top of circle (FT line + 6 ft) and the 2 tangency points with the lane lines extended.
- Restricted-area arc: apex (basket floor point + 4 ft / 1.25 m) and the 2 endpoints where it meets the straight segments.
- Centre circle: 4 points (intersections with the midcourt line and with the long axis); NBA inner 2 ft circle optional.
- Substitution-box marks (NBA 4 ft each side of the midcourt line); coaching-box lines.
- 3-pt arc: points at 30°, 45°, 60° about the basket (helps when the corners are off-screen).
- **3D (non-planar):** rim centre, rim front/back/left/right points (z = 10 ft), backboard 4 outer corners, inner-rectangle 4 corners, backboard bottom-centre, and stanchion base. These give the camera height and focal length, which a planar homography cannot.

### 4.4 Court flip_idx for YOLO-pose horizontal flip [I]

A horizontal image flip maps x to L - x on a symmetric court:

`flip_idx: [27,28,29,30,31,32,26,24,25,21,22,23,18,19,20,15,16,17,12,13,14,9,10,11,7,8,6,0,1,2,3,4,5]`

---

## 5. Public basketball (and transferable sports) datasets

| Dataset | Content / labels | Classes | Notes, pain points | Source |
|---|---|---|---|---|
| Roboflow `basketball-player-detection-3-ycjdo` (RF-DETR model used in Roboflow's 2025 notebooks) | Boxes | 10: `ball`, `ball-in-basket`, `number`, `player`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `referee`, `rim` | Notebook uses ids number=2, player-family=[3..7], jump-shot=5, layup-dunk=6, ball-in-basket=1 [V]; so ball=0, referee=8, rim=9 [I, alphabetical]. Action states are encoded as player sub-classes. | [V] roboflow/notebooks `basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb` |
| Roboflow `basketball-player-detection-2` (older model, 3-second-violation notebook) | Boxes | Different list; player = class id 2 | Do not conflate with the 10-class model above [V for player=2 only]. | [V] roboflow/notebooks `...3-second-violations.ipynb` |
| Roboflow `basketball-court-detection-2` | Keypoints | 1 class `court`, 33 kp | Section 4.2 | [V] Roboflow blog, sports config |
| Roboflow `basketball-jersey-numbers-ocr` | Number crops + text | 00-99 (incomplete) | 3.6k crops, imbalanced; distance and occlusion errors | [V] Roboflow blog |
| Roboflow `basketball-player-detection-imrui` | Boxes | 14, including `ball`, `basket`, `player-block`, `player-box-out`, `player-defence`, `player-dribble`, ... (rest truncated) | Action-as-class style | [S] search snippet only (truncated list) |
| BZhe "Basketball Players" (Universe) | Boxes | 9: Ball, Hoop, Period, Player, Ref, Shot Clock, Team Name, Team Points, Time Remaining | Includes scoreboard / overlay classes | [S] search snippet |
| "Basketball Broadcast" (Universe) | Boxes | 11: 3-Point Line, Backboard, Ball, Court, Paint, Free Throw Key, Half Court, Hoop, Made Basket, Player, Referee | Court regions as boxes | [S] search snippet |
| Other Universe sets | Boxes | ball / player / referee; ball / basketball-player / referee | Most common minimal schema | [S] search snippets |
| SportsMOT (basketball split) | MOT boxes + ids | players | Fast, variable-speed motion; "similar yet distinguishable appearance"; broadcast 720p25 | [V] repo and arXiv 2304.05170 |
| DeepSportradar (Keemotion) | Instance masks, calibration, ball 3D, re-ID | human (single class) | Fixed side cameras at FIBA arenas; small (hundreds of images); occlusion-focused metric | [V] repos |
| APIDIS | 7 calibrated cameras, about 2 h of one pro game | Events for the whole game (possession, throws, violations, fouls...); ball/player/referee positions for 1 minute | Low colour contrast, dynamic players; unsynchronised 22 fps / pseudo-sync 25 fps | [S] search summary of ispgroup.gitlab.io/code/apidis and surveys (project page not opened directly) |
| SpaceJam | 16-frame player clips + joints | 10 actions (section 3.11) | Heavy class imbalance (Walk about 11.7k vs Shoot about 0.2k) | [V] repo README + histogram |
| Basketball-51 | 10,311 broadcast clips from 51 NBA games | 8: 2p0, 2p1, 3p0, 3p1, ft0, ft1, mp0, mp1 (0 = miss, 1 = make; mp = mid-range) | Camera motion, angle changes, overlays, "difficulty in tracking the ball"; 8-class accuracy about 59% | [V] CS&IT paper (DOI 10.5121/csit.2021.110712) |
| NSVA | NBA 2018-19, 132 games, about 32k clips; captioning, coarse/fine/event action recognition, player identification | Coarse / fine / event levels (names not on README) [U] | Action results modest (event-level success rate about 38%) | [S] search summary of arXiv 2208.04897; [V] repo lists the 3 tasks |
| BARD (2024-25 NBA) | 14,676 clips, multi-label JSON (`player, action, result, assisted, other_player, color`) | e.g. "2PT Shot", "Rebound" | Uses jersey numbers and team colours as identity | [V] bodai.unibs.it |
| TrackID3x3 | 3x3 basketball, 277,926 frames (indoor, outdoor, drone) | ids, team, jersey (outdoor), 10-joint pose | Occlusion, ID switches, low resolution and blur (indoor) | [V] arXiv 2503.18282 |
| SoccerNet (transferable formats) | Spotting, calibration, GSR, jersey, ReID | Section 3 | Formats worth copying | [V] |

### 5.1 Pain points synthetic data should target (consolidated)

- **Ball:** tiny (about 10-25 px at broadcast wide shot [I]), motion-blurred streaks and afterimages (TrackNet labels "latest position of the trace" [V]), occluded by hands and bodies, similar colour to floor/crowd/ads (TrackNet "Taipei" example [V]), and leaving the frame. Basketball-51 cites "difficulty in tracking the ball" [V].
- **Players:** heavy mutual occlusion in the paint, identical uniforms within a team ("appearance alone is not enough" [V] Roboflow), motion blur [V], ID switches during occlusion [V] TrackID3x3, fast variable-speed motion [V] SportsMOT.
- **Jersey numbers:** visible only intermittently. Errors peak "when players are far from the camera, such as spot-up shooters waiting in the corner" [V]. Datasets are class-imbalanced [V].
- **Broadcast artifacts:** camera cuts, replays, close-ups, overlays/scoreboards, ads and audience motion [V] Basketball-51; zoom/pan changes break per-clip homography.
- **Court registration:** few visible landmarks in tight shots; varied court paint and logos per arena; reflections on hardwood [I].
- **Labelling effort:** real datasets are small (DeepSportradar about 300 images) or limited to 1 minute of positions (APIDIS).

---

## 6. Event / action taxonomy recommendation

Two layers. Each has its source noted: S = SpaceJam, R = Roboflow detector, B51 = Basketball-51, BARD, AP = APIDIS, SN = SoccerNet (analogue), U = added from the brief / domain knowledge.

### 6.1 Instantaneous events (spotting; SoccerNet-like JSON, one timestamp each)

| Event label | Attributes | Source |
|---|---|---|
| `shot` (release) | `shot_type ∈ {jump_shot, layup, dunk, hook, tip_in, free_throw}`, `points ∈ {2, 3, 1}`, `zone ∈ {paint, mid_range, three, free_throw}`, `outcome ∈ {made, missed}`, `blocked: bool`, `assisted: bool` | S (Shoot), R (jump-shot, layup-dunk), B51 (2p/3p/ft/mp × make/miss), BARD (2PT Shot, result, assisted) |
| `made_basket` (ball fully passes down through the rim plane) | `points` | R (`ball-in-basket`), B51 |
| `rim_contact`, `backboard_contact` | `basket ∈ {left, right}` | U (physics events, like Kubric collisions) |
| `block` | blocker / shooter track ids | S (Block), R (`player-shot-block`) |
| `rebound` | `kind ∈ {offensive, defensive}` | BARD, AP |
| `pass` | `pass_type ∈ {chest, bounce, overhead, lob, alley_oop}`, passer, receiver | S, AP, SN-ball (Pass, High Pass) |
| `catch` / `reception` | receiver | U |
| `dribble` (each floor bounce) | handler | S (Dribble), SN-ball (Drive analogue) |
| `steal` | stealer, victim | U |
| `turnover` | `kind ∈ {bad_pass, lost_ball, out_of_bounds, travel, offensive_foul, shot_clock, other}` | U |
| `foul` | `kind ∈ {personal, shooting, offensive, technical}` | AP, SN (Foul) |
| `violation` | `kind ∈ {travel, double_dribble, three_seconds, backcourt, goaltending}` | AP; 3-second detection is a Roboflow notebook use case [V] |
| `out_of_bounds` | | SN analogue (Ball out of play) |
| `inbound` / `throw_in` | | SN analogue (Throw-in) |
| `jump_ball` / `tip_off` | | SN analogue (Kick-off), U |
| `possession_change` | from/to team | AP (possession periods), U |
| `screen` / `pick` | screener | S (Pick) |
| `period_start`, `period_end`, `timeout`, `substitution` | | U (needed only if full-game sim) |

### 6.2 Per-player action states (intervals; AVA-style per player per timestamp, plus ActivityNet segments)

`no_action/stand`, `walk`, `run`, `jump`, `defend` (defensive stance), `dribble`, `hold_ball` (ball in hand), `pass`, `shoot`, `layup_dunk`, `block`, `screen` (pick), `box_out`, `rebound`, `possession` (boolean flag).

- Sources: SpaceJam's 10 classes map 1:1: Walk, No Action, Run, Defense, Dribble, Ball in Hand, Pass, Block, Pick, Shoot [V]. Roboflow detector states: in-possession, jump-shot, layup-dunk, shot-block [V]. `box_out` and `player-defence` come from the imrui search snippet [S].
- Export as both (a) AVA CSV at a fixed rate (1 Hz like AVA, and a higher rate such as 5 or 25 Hz for basketball [I]), and (b) Roboflow-style detector sub-classes for the YOLO export (`player-in-possession`, `player-jump-shot`, ...) via a configurable mapping.

---

## 7. What synthetic-data pipelines export (survey)

| Pipeline / dataset | Exports | Source |
|---|---|---|
| Kubric (MOVi) | Per frame: `video`, `depth`, `segmentations`, `forward_flow`, `backward_flow`, `normal`, `object_coordinates`. Camera: `focal_length`, `sensor_width`, `field_of_view`, `positions`, `quaternions`. Instances: `positions`, `quaternions`, `velocities`, `angular_velocities`, `bboxes`, `bbox_frames`, `bboxes_3d`, `image_positions`, **`visibility` ("visibility of the object in number of pixels for each frame")**, material/mass. **Collision events** (`contact_normal`, `force`, `frame`). | [V] kubric `challenges/movi/README.md` |
| Unity Perception (SOLO) | Per frame: `frame, sequence, step, timestamp`. Capture: `position`, `rotation` (quaternion), `velocity`, `acceleration`, `projection`, camera `matrix`, `dimension`. Annotations: BoundingBox2D (`instanceId, labelId, labelName, origin, dimension`), BoundingBox3D (`translation, size, rotation, velocity, acceleration`), semantic and instance segmentation, **Keypoint (`location`, `cameraCartesianLocation`, `state` 0/1/2)**; definitions files for sensors, annotations (label enum, keypoint templates + skeleton) and metrics. | [V] Unity SoloSchema.md |
| BEDLAM (synthetic humans) | SMPL-X ground truth bodies, 32-bit EXR depth, separate masks for body / clothing / hair / environment, sequence CSV | [V] bedlam.is.tue.mpg.de (camera params not stated on page [U]) |
| SoccerSynth-Detection (UE) | YOLO boxes (players, ball); 37,621 clear + 17,052 motion-blurred images; randomised lighting, grass, apparel, camera shake; camera placement modelled on SoccerNet / SportsMOT | [V] arXiv 2501.09281. Synthetic-only training matched or beat real-only cross-dataset AP50:95; synthetic pretraining helped low-data fine-tuning. |
| SoccerNet-Depth | 12.4k synthetic frame + depth pairs from football **and basketball** video games | [S] search summary of the CVPRW 2024 paper (PDF not opened) |
| DeepSportradar | Calibration K/R/T, ball 3D (cm), visible flag | [V] |

Takeaways for us [I]:

- Export **visibility as a number** (visible pixels and visible fraction), not just a flag.
- Export **collision/contact events**: ball-floor (dribble/bounce), ball-rim, ball-backboard, ball-hand.
- Export **blur-free twins** or blur parameters, as SoccerSynth does with a separate blurred subset.
- Export **3D + camera** so any 2D label can be regenerated later.

---

## 8. Simulator export checklist

Principle: write **one canonical, lossless master record per sequence** (GSR-like JSON + per-frame dense maps), then derive every training format with converters. Never make a derived format the only output.

### 8.1 Sequence / clip metadata

- [ ] `seqinfo.ini` (MOT17 style: name, imDir, frameRate, seqLength, imWidth, imHeight, imExt).
- [ ] Master JSON `info`: sim version, random seed, court spec (league NBA/FIBA + every dimension in metres), world-frame definition, unit = m, fps, shutter angle/exposure, resolution, render engine/samples.
- [ ] Domain-randomisation parameters per sequence (lighting, floor texture/logo, uniforms, crowd, camera rig type), for later ablations.
- [ ] Camera-cut / shot boundaries: `shot_id` per frame, cut type (hard cut, replay, close-up, wide), `is_replay`, `has_overlay` (scoreboard).

### 8.2 Camera (every frame)

- [ ] OpenCV `K` (fx, fy, cx, cy, skew 0), distortion (zeros unless simulated), `R`, `t` world to camera, camera centre `C`, and the 3x4 `P`.
- [ ] Raw Blender camera: location, rotation quaternion, lens mm, sensor width/height, sensor fit, shift_x/y, clip range.
- [ ] SoccerNet-style `camera_{frame}.json` (pan/tilt/roll ZXZ, `position_meters`, focal lengths, principal point).
- [ ] DeepSportradar-style calib (cm, origin far-left corner, z down) via fixed transform.
- [ ] Court-plane homography H (court metres to image px) and its inverse, per frame.

### 8.3 Per-object, per-frame annotations (players, referees, coaches, bench, ball, rim/hoop, backboard, net)

- [ ] `track_id` (persistent across the sequence, including through cuts) and `instance_id` matching the instance mask.
- [ ] `category` / `role` ∈ {player, referee, coach, bench, ball, rim, backboard, net, ...}; `team_id`; team colours (RGB of jersey/shorts); `jersey_number` as a string ("0" vs "00"); `jersey_visible` (number legible: front/back facing the camera, pixel height above a threshold).
- [ ] 2D boxes: **amodal box** (full extent, including occluded and out-of-frame parts) and **visible box** (tight on visible mask pixels), both in 0-indexed pixels.
- [ ] `visible_pixels`, `total_pixels` (unoccluded render), **`occlusion_ratio`** = 1 - visible/total, **`truncation_ratio`** (fraction outside the image), `occluded_by` (track ids).
- [ ] 3D: world position (feet midpoint on the floor for people; centre for ball), velocity, heading/orientation, 3D box; court position (x, y in m) = GSR `bbox_pitch` equivalent.
- [ ] Pose: **COCO-17 2D keypoints with v ∈ {0,1,2} computed by depth test**, plus 3D joints (world), plus extras (heels/toes, mid-hip, neck, head top) to cover ViTPose++/foot models and the TrackID3x3 10-joint set; rig params (SMPL/SMPL-X if used).
- [ ] Action state(s) for the player at this frame (section 6.2) and `has_ball` (possession).

### 8.4 Ball (every frame, even when invisible)

- [ ] 3D centre (m), radius, velocity, spin; 2D centre px; projected diameter px (DeepSportradar ball-size task).
- [ ] Visibility class **0-3 (TrackNet v1 semantics)**, derived as: 0 out of frame; 1 clear; 2 hard to see (blur streak longer than diameter, low contrast, or under about N px); 3 occluded above a threshold. Also a binary flag for TrackNetV3 and the raw `visible_fraction`.
- [ ] Motion-blur streak: start/end px over the shutter interval; label point = latest position (TrackNet convention) **and** mid-exposure position.
- [ ] State: `in_air`, `held_by` (track id), `dribbling`, `in_basket`; trajectory phase (flying / hit / bounce, the TrackNet v1 analogue).

### 8.5 Court and hoop geometry (every frame)

- [ ] **33 Roboflow-order court keypoints** (2D px + v flag: 2 visible, 1 occluded by players but in frame, 0 out of frame), plus the **extended set** (section 4.3) with 3D points (rim, backboard corners).
- [ ] Before training against Roboflow models, validate on at least one real labelled `basketball-court-detection-2` image: (a) which sideline is Roboflow y = 0, and (b) whether indices 6/26 are clicked at the floor point or the rim.
- [ ] Rim: 3D centre, rim ellipse in image (or 4 rim points), rim box; backboard 4 corners 2D/3D; net box/mask.
- [ ] Court line semantic mask (one class per line, about 20 for basketball, like DeepSportradar), plus line polylines in SoccerNet calibration style (normalized points per line class).
- [ ] Court floor mask and region masks (paint, 3-pt area, restricted area) for zone attribution.

### 8.6 Dense per-pixel outputs (every frame)

- [ ] Instance id map (16-bit PNG or EXR), semantic map, COCO-panoptic PNG optional.
- [ ] Depth (EXR, metres, z-depth vs ray-distance documented).
- [ ] Optical flow forward/backward (EXR); normals optional.
- [ ] Blur-free RGB twin (or zero-shutter render) alongside the motion-blurred RGB, at least for a subset.

### 8.7 Events and actions (per sequence)

- [ ] `events.json` in SoccerNet Labels-v2-style keys (`gameTime`, `label`, `position` ms, `visibility`, `team`) + `frame`, `period`, `player_track_id`, `attributes` (section 6.1).
- [ ] Physics contact events (ball-floor, ball-rim, ball-backboard, ball-hand, player-player).
- [ ] Per-player action intervals; derived AVA CSV and ActivityNet JSON; clip-level Kinetics-style CSV (e.g. a "shot clip" labelled with Basketball-51's 8 codes).

### 8.8 Derived training exports (converters from the master record)

- [ ] **YOLO detect**: configurable class map. Defaults: (a) minimal `ball, player, referee, rim`; (b) Roboflow-10-compatible `ball, ball-in-basket, number, player, player-in-possession, player-jump-shot, player-layup-dunk, player-shot-block, referee, rim`. Plus `data.yaml`.
- [ ] **YOLO-seg** polygons from instance masks; **YOLO-pose** for players (17 kp, flip_idx) and for the court (33 kp, court flip_idx).
- [ ] **COCO JSON**: detection + segmentation (RLE) + person keypoints + court keypoints (category `court`, 33 names, skeleton = config edges), with extra keys (`track_id`, `occlusion`, ...).
- [ ] **MOT17/SportsMOT tree**: `img1/`, `gt/gt.txt` (vis = true visible ratio), `seqinfo.ini`, split txt files.
- [ ] **TrackNet CSV** (`Frame,Visibility,X,Y`, original pixels, `0,0,0` when absent) + extended ball CSV.
- [ ] **Re-ID crops** (Market-style names) and **jersey crops** (JSONL `{image, number}` balanced over 00-99, + tracklet-level `{player_id: number or -1}`).
- [ ] **GSR-style `Labels-GameState.json`** (court coordinates in metres).
- [ ] **AVA CSV**, **ActivityNet JSON**, **Kinetics CSV**, **SoccerNet-style spotting JSON**.
- [ ] Per-frame camera JSON (OpenCV, SoccerNet, DeepSportradar flavours) + homography.

### 8.9 Coverage targets driven by real-data pain points

- [ ] Broadcast-like camera rigs (high sideline PTZ main cam with pan/zoom following play, baseline cams, close-ups) and hard cuts / replays within clips.
- [ ] Motion blur (physically based shutter) with a large share of fast-ball frames; ball colour vs ads/crowd confounders; ball in hand and dribble occlusions.
- [ ] Crowded paint scenarios (rebounds, post-ups) for heavy occlusion; same-team identical uniforms; similar skin and hair distributions.
- [ ] Jersey numbers across all 00-99 with far-camera corner shooters; front/back/side views; wrinkles and occlusion by arms.
- [ ] Varied arenas: floor wood tones, painted keys, logos, lighting and reflections; NBA and FIBA line sets.
- [ ] Balanced action classes (SpaceJam is skewed toward Walk; shots and blocks are rare).

---

## 9. Sources (opened this session unless noted)

**Formats and docs**

- COCO data format (page source): https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/format-data.htm (rendered: https://cocodataset.org/#format-data)
- Ultralytics dataset docs: https://docs.ultralytics.com/datasets/detect , https://docs.ultralytics.com/datasets/segment , https://docs.ultralytics.com/datasets/pose
- MOT16 benchmark paper (format tables): https://arxiv.org/abs/1603.00831
- SportsMOT: https://github.com/MCG-NJU/SportsMOT , https://arxiv.org/abs/2304.05170
- TrackNet paper: https://arxiv.org/abs/1907.03698 ; TrackNetV3: https://github.com/qaz812345/TrackNetV3 (`dataset.py`, `utils/general.py`, `predict.py`)
- SoccerNet: https://github.com/SoccerNet/sn-spotting , https://github.com/SoccerNet/SoccerNet (evaluator `SoccerNet/Evaluation/ActionSpotting.py`, `utils.py`), https://github.com/SoccerNet/sn-calibration , https://github.com/SoccerNet/sn-jersey , https://github.com/SoccerNet/sn-gamestate , GSR paper https://arxiv.org/html/2404.11335
- AVA: https://sites.research.google/gr/ava/download/ ; sample rows: https://github.com/open-mmlab/mmaction2 (tests/data/ava_dataset/ava_sample.csv, tools/data/ava/label_map.txt)
- ActivityNet v1.3 JSON: https://github.com/activitynet/ActivityNet (Evaluation/data/activity_net.v1-3.min.json)
- Kinetics: https://github.com/cvdfoundation/kinetics-dataset ; https://s3.amazonaws.com/kinetics/400/annotations/train.csv

**Basketball pipelines, datasets and courts**

- Roboflow sports (basketball branch config): https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/config.py ; main repo https://github.com/roboflow/sports
- Roboflow notebooks: https://github.com/roboflow/notebooks (basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb, basketball-ai-make-or-miss-jumpshot-detection.ipynb, basketball-ai-automatic-detection-of-3-second-violations.ipynb)
- Roboflow blog: https://roboflow.com/blog/identify-basketball-players , https://roboflow.com/blog/train-rf-detr-keypoint
- Roboflow Universe (NOT opened: HTTP 403 to the fetcher; class lists cited via search-engine snippets): https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2 , https://universe.roboflow.com/bzhe/basketball-players-fy4c2-uin1j , https://universe.roboflow.com/basketball-w376e/basketball-broadcast , https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-imrui
- DeepSportradar: https://github.com/DeepSportradar/instance-segmentation-challenge , https://github.com/DeepSportradar/camera-calibration-challenge , https://github.com/DeepSportradar/ball-3d-localization-challenge , https://github.com/DeepSportradar/player-reidentification-challenge , https://github.com/gabriel-vanzandycke/deepsport , calibration convention https://gitlab.com/deepsport/deepsport_utilities/-/raw/main/calibration.md , paper https://arxiv.org/abs/2208.08190
- SpaceJam: https://github.com/simonefrancia/SpaceJam
- Basketball-51: https://aircconline.com/csit/papers/vol11/csit110712.pdf (DOI 10.5121/csit.2021.110712)
- NSVA: https://github.com/jackwu502/NSVA (counts via search summary of arXiv 2208.04897) ; BARD: https://bodai.unibs.it/?p=1198
- TrackID3x3: https://arxiv.org/html/2503.18282
- APIDIS: https://ispgroup.gitlab.io/code/apidis (NOT opened; via search summary)
- NBA Rule No. 1: https://official.nba.com/rule-no-1-court-dimensions-equipment/
- Court comparison table (secondary): https://en.wikipedia.org/wiki/Basketball_court
- FIBA-based court markings (secondary; FIBA rulebook PDF could not be retrieved): https://cits.wa.gov.au/sport-and-recreation/sports-dimensions-guide/basketball ; FIBA venue guide https://venueguide.fiba.basketball/vanue-design

**Registration, tracking, synthetic data**

- No Bells Just Whistles (field registration keypoints): https://arxiv.org/html/2404.08401v5
- KpSFR: https://github.com/ericsujw/KpSFR ; TVCalib: https://arxiv.org/abs/2207.11709
- Trackers: https://github.com/FoundationVision/ByteTrack , https://github.com/NirAharon/BoT-SORT , https://github.com/nwojke/deep_sort
- Kubric MOVi outputs: https://github.com/google-research/kubric (challenges/movi/README.md)
- Unity Perception SOLO schema: https://github.com/Unity-Technologies/com.unity.perception/blob/main/com.unity.perception/Documentation~/Schema/SoloSchema.md
- BEDLAM: https://bedlam.is.tue.mpg.de/
- SoccerSynth-Detection: https://arxiv.org/html/2501.09281
- SoccerNet-Depth (CVPRW 2024, NOT opened; via search summary): https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Leduc_SoccerNet-Depth_a_Scalable_Dataset_for_Monocular_Depth_Estimation_in_Sports_CVPRW_2024_paper.pdf
