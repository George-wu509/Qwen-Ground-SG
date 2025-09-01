# qwen_ground_sg/main_pipeline.py

from .vision_language_model import QwenVLWrapper
from .grounding_model import GroundingSAMWrapper
from .scene_graph import SceneGraphGenerator
from .utils import load_image, load_video_frames, visualize_detections, save_video_from_frames
import os
from PIL import Image
from tqdm import tqdm

class VisionPipeline:
    """
    The main orchestrator for multi-modal vision tasks.
    This class integrates the Vision-Language Model, Grounding Model, and
    Scene Graph Generator to provide a unified API.
    """
    def __init__(self, config: dict):
        """
        Initializes the entire pipeline.

        Args:
            config (dict): A dictionary containing model paths and other settings.
                Expected keys: "qwen_model_path", "grounding_dino_config_path",
                "grounding_dino_checkpoint_path", "sam_checkpoint_path".
        """
        print("Initializing Vision Pipeline...")
        self.config = config
        self.vlm = QwenVLWrapper(model_path=config["qwen_model_path"])
        self.grounder = GroundingSAMWrapper(
            dino_config_path=config["grounding_dino_config_path"],
            dino_checkpoint_path=config["grounding_dino_checkpoint_path"],
            sam_checkpoint_path=config["sam_checkpoint_path"]
        )
        self.sgg = SceneGraphGenerator(self.vlm, self.grounder)
        print("Vision Pipeline Initialized Successfully.")

    def get_description(self, media_path: str, use_scene_graph: bool = False) -> str:
        """Generates a description for an image or the first frame of a video."""
        image = load_image(media_path)
        if not use_scene_graph:
            return self.vlm.generate_description(image)
        else:
            scene_graph_result = self.sgg.generate_for_all_objects(image)
            sg_text = self.sgg.format_sg_for_llm(scene_graph_result['graph'])
            return self.vlm.generate_description_with_sg(image, sg_text)

    def get_vqa_answer(self, media_path: str, question: str, use_scene_graph: bool = False) -> dict:
        """Answers a question about an image or the first frame of a video."""
        image = load_image(media_path)
        if not use_scene_graph:
            answer = self.vlm.answer_question(image, question)
            return {"answer": answer}
        else:
            scene_graph_result = self.sgg.generate_for_all_objects(image)
            sg_text = self.sgg.format_sg_for_llm(scene_graph_result['graph'])
            answer = self.vlm.answer_question_with_sg(image, question, sg_text)
            analysis = self.sgg.analyze_graph(scene_graph_result['graph'])
            return {
                "answer": answer,
                "scene_graph_text": sg_text,
                "scene_graph_analysis": analysis
            }

    def ground_objects(self, media_path: str, text_prompt: str) -> dict:
        """Detects and segments objects in an image based on a text prompt."""
        image = load_image(media_path)
        detections = self.grounder.detect_and_segment(image, text_prompt)
        return detections
        
    def visualize_grounding(self, media_path: str, text_prompt: str, output_path: str):
        """Visualizes detected and segmented objects on an image."""
        image = load_image(media_path)
        detections = self.ground_objects(media_path, text_prompt)
        
        # Ensure detections has the required keys
        boxes = detections.get('boxes', [])
        masks = detections.get('masks', [])
        labels = detections.get('labels', [])

        if not boxes:
            print("No objects detected.")
            return

        visualized_image = visualize_detections(image, boxes, masks, labels)
        visualized_image.save(output_path)
        print(f"Visualization saved to {output_path}")

    def track_and_visualize(self, video_path: str, text_prompt: str, output_path: str):
        """Tracks objects in a video and saves the result as a new video."""
        frames = load_video_frames(video_path)
        if not frames:
            print("Could not load video frames.")
            return

        tracked_frames = []
        for frame in tqdm(frames, desc="Tracking objects in video"):
            tracked_frame = self.grounder.track_objects_in_frame(frame, text_prompt)
            tracked_frames.append(tracked_frame)
        
        save_video_from_frames(tracked_frames, output_path, fps=30)
        print(f"Tracked video saved to {output_path}")
