import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import pandas as pd
from ultralytics import YOLO


MODEL_NAME = "yolov8n.pt"
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
OUTPUT_DIR = Path(tempfile.gettempdir()) / "vehicle_counting_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


model = YOLO(MODEL_NAME)


def _safe_fps(video_capture: cv2.VideoCapture) -> int:
    fps = int(video_capture.get(cv2.CAP_PROP_FPS))
    return fps if fps > 0 else 30


def _extract_video_path(video_input: Any) -> str | None:
    if isinstance(video_input, str):
        return video_input

    if isinstance(video_input, dict):
        return video_input.get("path") or video_input.get("video")

    path_value = getattr(video_input, "name", None) or getattr(video_input, "path", None)
    if isinstance(path_value, str):
        return path_value

    return None


def count_vehicles(
    video_input: Any,
    confidence: float,
    line_position_ratio: float,
    line_margin: int,
):
    video_path = _extract_video_path(video_input)
    if not video_path:
        raise gr.Error("Silakan upload video terlebih dahulu.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error("Video tidak bisa dibuka. Pastikan file video valid.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = _safe_fps(cap)
    line_y = int(height * line_position_ratio)

    output_path = OUTPUT_DIR / f"vehicle_counting_{Path(video_path).stem}_{uuid.uuid4().hex[:8]}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    counted_ids = set()
    total_count = 0
    per_class_count = {name: 0 for name in sorted(VEHICLE_CLASSES)}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(
                frame,
                persist=True,
                conf=confidence,
                verbose=False,
            )

            annotated_frame = frame.copy()
            cv2.line(
                annotated_frame,
                (0, line_y),
                (width, line_y),
                (0, 255, 255),
                3,
            )

            boxes = results[0].boxes if results and results[0].boxes is not None else None
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    if class_name not in VEHICLE_CLASSES:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    track_id = int(box.id[0]) if box.id is not None else None

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    label = class_name
                    if track_id is not None:
                        label += f" ID:{track_id}"

                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
                    cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)

                    if (
                        track_id is not None
                        and abs(center_y - line_y) <= line_margin
                        and track_id not in counted_ids
                    ):
                        counted_ids.add(track_id)
                        total_count += 1
                        per_class_count[class_name] += 1

            cv2.putText(
                annotated_frame,
                f"Vehicle Count: {total_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3,
            )
            writer.write(annotated_frame)
    finally:
        cap.release()
        writer.release()

    summary_df = pd.DataFrame(
        [{"vehicle_type": name, "count": count} for name, count in per_class_count.items()]
    )
    summary_df = pd.concat(
        [
            summary_df,
            pd.DataFrame([{"vehicle_type": "total", "count": total_count}]),
        ],
        ignore_index=True,
    )

    status = (
        f"Selesai memproses video.\n"
        f"Resolusi: {width}x{height}\n"
        f"FPS: {fps}\n"
        f"Posisi garis: {line_y}px"
    )
    return str(output_path), summary_df, status


with gr.Blocks(title="Vehicle Counting") as demo:
    gr.Markdown(
        """
        # Vehicle Counting App
        Upload video lalu aplikasi akan mendeteksi dan menghitung kendaraan yang melintasi garis horizontal.
        """
    )

    with gr.Row():
        with gr.Column():
            input_video = gr.Video(label="Input Video", sources=["upload"])
            confidence = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.4,
                step=0.05,
                label="Confidence Threshold",
            )
            line_position_ratio = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.6,
                step=0.05,
                label="Posisi Garis Counting",
            )
            line_margin = gr.Slider(
                minimum=5,
                maximum=50,
                value=10,
                step=1,
                label="Margin Deteksi Garis",
            )
            process_button = gr.Button("Proses Video", variant="primary")

        with gr.Column():
            output_video = gr.Video(label="Hasil Video")
            summary_table = gr.Dataframe(label="Ringkasan Counting", interactive=False)
            status_text = gr.Textbox(label="Status", interactive=False)

    process_button.click(
        fn=count_vehicles,
        inputs=[input_video, confidence, line_position_ratio, line_margin],
        outputs=[output_video, summary_table, status_text],
    )

demo.queue()


if __name__ == "__main__":
    demo.launch(show_error=True)
