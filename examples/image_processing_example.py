# examples/image_processing_example.py

from qwen_ground_sg import VisionPipeline

# NOTE: You must download the model weights and update these paths accordingly.
config = {
    "qwen_model_path": "Qwen/Qwen2-VL-7B-Instruct",
    "grounding_dino_config_path": "path/to/your/groundingdino_config.py",
    "grounding_dino_checkpoint_path": "path/to/your/groundingdino_checkpoint.pth",
    "sam_checkpoint_path": "path/to/your/sam_checkpoint.pth"
}

# 1. Initialize the Pipeline
pipeline = VisionPipeline(config)

# 2. Process an image
image_path = "path/to/your/image.jpg"
question = "How many people are in the image and what are they doing?"

# 3. Perform standard VQA
print("--- Standard VQA ---")
standard_answer = pipeline.get_vqa_answer(media_path=image_path, question=question)
print(f"Question: {question}")
print(f"Answer: {standard_answer}")

# 4. Perform Scene Graph-Enhanced VQA
print("\n--- Scene Graph-Enhanced VQA ---")
enhanced_answer = pipeline.get_vqa_answer(media_path=image_path, question=question, use_scene_graph=True)
print(f"Question: {question}")
print(f"Answer: {enhanced_answer['answer']}")

# 5. Visualize grounding results and the scene graph
print("\n--- Generating Visualizations ---")
pipeline.visualize_grounding(
    media_path=image_path,
    text_prompt="a man, a woman, a dog",
    output_path="output_detection.jpg"
)

print("\nScene Graph Analysis:")
print(enhanced_answer['scene_graph_analysis'])