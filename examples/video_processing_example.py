# examples/video_processing_example.py

from qwen_ground_sg import VisionPipeline

# ... (Use the same config as in Example 1) ...
config = { ... }
pipeline = VisionPipeline(config)

# Process a video
video_path = "path/to/your/video.mp4"
output_video_path = "output_tracked_video.mp4"
text_prompt = "the red car"

print(f"--- Tracking '{text_prompt}' in video '{video_path}' ---")

# Track objects and save the output video
pipeline.track_and_visualize(
    video_path=video_path,
    text_prompt=text_prompt,
    output_path=output_video_path
)

print(f"--- Tracking complete. Output saved to '{output_video_path}' ---")