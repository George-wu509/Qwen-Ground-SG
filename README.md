# Qwen-Ground-SG: A Multi-Modal Library for Enhanced Visual Understanding

Qwen-Ground-SG is a state-of-the-art multi-modal Python library that integrates the powerful vision-language understanding of `Qwen2-VL` with the precise visual grounding capabilities of `Grounded SAM`. This project provides a unified framework for complex image and video analysis tasks, ranging from basic VQA to advanced Scene Graph-enhanced reasoning.

![Architecture Diagram](https://placehold.co/800x400/F0F0F0/333333?text=Architecture%20Flowchart)
*<p align="center">Figure: High-level architecture of the Qwen-Ground-SG pipeline.</p>*

---

## ✨ Key Features

- **Fundamental Multi-modal Tasks**:
  - **Image/Video Captioning**: Generate rich, descriptive text for visual content.
  - **Visual Question Answering (VQA)**: Answer questions based on a given image or video.
  - **Multi-modal Reasoning**: Perform complex reasoning that requires a combination of visual and linguistic information.
  - **Visual Grounding**: Localize objects in images or videos based on textual descriptions.

- **Advanced Object-Level Processing**:
  - **Text-Driven Object Manipulation**: **Detect**, **segment**, and **track** multiple objects in images or videos based on user-provided text prompts.

- **Scene Graph Generation (SGG)**:
  - **Targeted SGG**: Generate a scene graph detailing the relationships between specific objects mentioned in a text prompt.
  - **Holistic SGG**: Automatically detect all major objects in a scene and construct a graph of their relationships.

- **Scene Graph-Enhanced Understanding**:
  - Leverage the generated scene graph as additional context to significantly **improve the accuracy and depth** of captioning, VQA, and multi-modal reasoning.

- **Extensible Analysis**:
  - Provides tools to analyze the generated scene graphs, enabling the discovery of deeper semantic relationships between objects.

---

## 🔧 Installation

We strongly recommend using [Conda](https://docs.conda.io/en/latest/) to manage the project environment, ensuring compatibility across all dependencies.

### 1. Create Conda Environment

First, clone this repository. Then, create the Conda environment using the provided `environment.yaml` file.

```bash
git clone [https://github.com/George-wu509/Qwen-Ground-SG.git](https://github.com/George-wu509/Qwen-Ground-SG.git)
cd Qwen-Ground-SG
conda env create -f environment.yaml