# Skeleton Dataset Evaluation

Goal: evaluate the current MediaPipe skeleton before robot control by comparing it against public 3D skeleton datasets offline.

Recommended order:

1. `InterHand2.6M` for hand joints. It has image sequences, 3D hand joint world coordinates in millimeters, and MANO parameters.
2. `MPI-INF-3DHP` for body joints with indoor/outdoor scenes and marker-less motion-capture GT.
3. `H3WB` if whole-body body+hands are needed in one annotation format. It has 133 whole-body keypoints, but image access follows Human3.6M terms.

Evaluation strategy:

1. Run MediaPipe on dataset frames/videos and record `pose_world` / `hands_world` JSONL.
2. Convert dataset GT to the same JSONL schema.
3. Compare positions with MPJPE after similarity alignment. This avoids punishing global coordinate-system differences.
4. Compare joint angles with the same flexion formulas used by `mediapipe_landmarks_to_joint_state.py`.
5. Report `mean`, `median`, `std`, `p95`, and `max` for both position error in mm and angle error in degrees.

Recording current MediaPipe output:

```bash
./record_landmarks_udp.sh --out pred.jsonl
```

Evaluating after converting dataset GT:

```bash
./eval_skeleton_jsonl.py \
  --pred pred.jsonl \
  --gt gt.jsonl \
  --mapping skeleton_eval_mapping_mediapipe_example.json \
  --out eval_result.json
```

Important: MediaPipe `world_landmarks` are not D435i camera-space coordinates. For robot deployment, angle error and angle jitter are more relevant than absolute xyz error.
