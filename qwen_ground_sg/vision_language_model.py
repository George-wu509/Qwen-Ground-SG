# qwen_ground_sg/vision_language_model.py

from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import torch

class QwenVLWrapper:
    """
    A wrapper for the Qwen2-VL model to handle various vision-language tasks.
    """
    def __init__(self, model_path: str):
        """
        Loads the Qwen2-VL model and tokenizer.

        Args:
            model_path (str): Path or Hugging Face identifier for the model.
        """
        print(f"Loading Qwen2-VL model from {model_path}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            device_map=self.device, 
            trust_remote_code=True
        ).eval()
        print("Qwen2-VL model loaded.")

    def _prepare_prompt(self, image: Image.Image, text: str) -> list:
        """Prepares the prompt in the format Qwen-VL expects."""
        # The specific format can vary based on model version. This is a general example.
        query = self.tokenizer.from_list_format([
            {'image': image},
            {'text': text},
        ])
        return query

    def _generate_response(self, query: list) -> str:
        """Generates a response from the model."""
        with torch.no_grad():
            response, _ = self.model.chat(self.tokenizer, query=query, history=None)
        return response

    def generate_description(self, image: Image.Image) -> str:
        """Generates a detailed description for the given image."""
        prompt = "Describe this image in detail."
        query = self._prepare_prompt(image, prompt)
        return self._generate_response(query)

    def answer_question(self, image: Image.Image, question: str) -> str:
        """Answers a question based on the image content."""
        query = self._prepare_prompt(image, question)
        return self._generate_response(query)

    def generate_description_with_sg(self, image: Image.Image, scene_graph_text: str) -> str:
        """Generates a description using the scene graph as additional context."""
        prompt = (f"Based on the image and the following scene graph, provide a detailed and accurate description.\n"
                  f"Scene Graph:\n{scene_graph_text}\n\nDescription:")
        query = self._prepare_prompt(image, prompt)
        return self._generate_response(query)
        
    def answer_question_with_sg(self, image: Image.Image, question: str, scene_graph_text: str) -> str:
        """Answers a question using the scene graph as additional context."""
        prompt = (f"Use the image and the provided scene graph to answer the following question.\n"
                  f"Scene Graph:\n{scene_graph_text}\n\n"
                  f"Question: {question}\nAnswer:")
        query = self._prepare_prompt(image, prompt)
        return self._generate_response(query)
