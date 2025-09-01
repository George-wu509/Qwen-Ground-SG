# qwen_ground_sg/utils.py

import cv2
from PIL import Image
import numpy as np
import supervision as sv

def load_image(media_path: str) -> Image.Image:
    """Loads an image from a file path and converts to RGB."""
    if media_path.lower().endswith(('.mp4', '.avi', '.mov')):
        # If it's a video, load the first frame
        cap = cv2.VideoCapture(media_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise IOError(f"Could not read the first frame of video: {media_path}")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        return Image.open(media_path).convert("RGB")

def load_video_frames(video_path: str) -> list:
    """Loads all frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def visualize_detections(image: Image.Image, boxes: np.ndarray, masks: np.ndarray, labels: list) -> Image.Image:
    """Draws boxes, masks, and labels on an image."""
    detections = sv.Detections(xyxy=boxes, mask=masks)
    
    box_annotator = sv.BoxAnnotator()
    mask_annotator = sv.MaskAnnotator()

    image_np = np.array(image)
    
    annotated_image = mask_annotator.annotate(scene=image_np.copy(), detections=detections)
    annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)
    
    return Image.fromarray(annotated_image)

def save_video_from_frames(frames: list, output_path: str, fps: int = 30):
    """Saves a list of frames as a video file."""
    if not frames:
        return
    
    height, width, layers = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
    video.release()