import cv2
import numpy as np
from ultralytics import YOLO

pose_model = YOLO("yolo26m-pose.pt")
detection_model = YOLO("yolo26m.pt")

clip_dir = ['clips/clip0.mp4',
            'clips/clip1.mp4'
    ]

for clip in clip_dir:
    cap = cv2.VideoCapture(clip)
    if not cap.isOpened():
        print(f"failed to open {clip.name}")
        continue

    while cap.isOpened():
        ret, frame = cap.read() #while loop reading frame by frame
        if not ret:
            break

        pose_results = pose_model.track(frame, verbose=False, persist=True)
        detection_results = detection_model.track(frame, verbose=False, persist=True)

        r_pose = pose_results[0]
        r_det = detection_results[0]

        annotated = r_pose.plot()

        if r_det.boxes is not None and len(r_det.boxes) > 0:
            names = r_det.names

            for box in r_det.boxes:
                cls = int(box.cls[0])

                if names[cls] != 'sports ball':
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                
                conf = float(box.conf)

                track_id = int(box.id) if box.id is not None else -1

                label = f"ball ID: {track_id} {conf:.2f}"

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    2
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(0, y1 -5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA
                )
            cv2.imshow("Pose + Ball Tracking", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
    cap.release()
cv2.destroyAllWindows()


