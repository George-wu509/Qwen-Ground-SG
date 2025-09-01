# qwen_ground_sg/scene_graph.py

from PIL import Image
import networkx as nx
from itertools import combinations

class SceneGraphGenerator:
    """
    Handles the generation and analysis of Scene Graphs.
    """
    def __init__(self, vlm, grounder):
        """
        Initializes the generator with VLM and Grounding models.
        """
        self.vlm = vlm
        self.grounder = grounder

    def generate_for_all_objects(self, image: Image.Image) -> dict:
        """
        Generates a scene graph for all detected objects in an image.
        """
        print("Generating scene graph for all objects...")
        # 1. Use VLM to get a list of prominent objects
        object_prompt = "List the most prominent objects in this image, separated by commas."
        object_list_str = self.vlm.answer_question(image, object_prompt)
        objects = [obj.strip() for obj in object_list_str.split(',')]
        
        if not objects or len(objects) < 2:
            return {"graph": nx.Graph(), "detections": {}}

        # 2. Use grounder to find these objects
        text_prompt = ", ".join(objects)
        detections = self.grounder.detect_and_segment(image, text_prompt)
        
        # 3. Build the graph
        G = nx.Graph()
        detected_labels = detections.get('labels', [])
        for label in detected_labels:
            G.add_node(label)
        
        # 4. Use VLM to find relationships between pairs of objects
        for obj1, obj2 in combinations(detected_labels, 2):
            relation_prompt = f"What is the relationship between the '{obj1}' and the '{obj2}' in the image?"
            relationship = self.vlm.answer_question(image, relation_prompt)
            # A simple filter to avoid generic answers
            if "no clear relationship" not in relationship.lower() and len(relationship) < 50:
                 G.add_edge(obj1, obj2, label=relationship)
        
        print("Scene graph generated.")
        return {"graph": G, "detections": detections}
    
    def format_sg_for_llm(self, graph: nx.Graph) -> str:
        """
        Converts a NetworkX graph into a text format suitable for LLM input.
        """
        if not graph.nodes:
            return "No scene graph could be generated."
        
        triplets = []
        for u, v, data in graph.edges(data=True):
            relation = data.get('label', 'is near')
            triplets.append(f"({u})-[{relation}]->({v})")
            
        return "\n".join(triplets) if triplets else "Objects detected, but no clear relationships found."

    def analyze_graph(self, graph: nx.Graph) -> dict:
        """
        Performs basic analysis on the generated scene graph.
        """
        if not graph.nodes:
            return {"error": "Graph is empty."}

        analysis = {
            "num_objects": graph.number_of_nodes(),
            "num_relationships": graph.number_of_edges(),
            "objects": list(graph.nodes()),
            "density": nx.density(graph),
        }
        
        if graph.number_of_nodes() > 0:
            degrees = dict(graph.degree())
            analysis["most_connected_object"] = max(degrees, key=degrees.get) if degrees else None

        return analysis