# 🚀 YOLO Computer Vision Project
### 🔍 Object Detection · 🔥 Fire & Smoke Detection · 📊 Object Counting · 👁️ VisionEye · 🧠 Custom Model Training

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-00FFFF?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Roboflow](https://img.shields.io/badge/Roboflow-6706CE?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black)

A hands-on **Computer Vision project** exploring the capabilities of YOLO (You Only Look Once) for real-world object detection, video analysis, object tracking, object counting, spatial visualization, and custom model training.

This project consists of four practical subtasks, each focusing on a different application of modern computer vision techniques. It covers the complete workflow, from preparing datasets and running pretrained models to training custom object detection models, processing videos, and evaluating predictions.

---

## 📑 Table of Contents

- [📌 Project Overview](#-project-overview)
- [🎯 Project Objectives](#-project-objectives)
- [🛠️ Tasks and Implementations](#️-tasks-and-implementations)
  - [🔥 Task 1: Fire and Smoke Detection](#-task-1-fire-and-smoke-detection)
  - [📊 Task 2: Object Counting](#-task-2-object-counting)
  - [👁️ Task 3: VisionEye Object Mapping](#️-task-3-visioneye-object-mapping)
  - [🧠 Task 4: Neural Ocean – Custom YOLO Model Training](#-task-4-neural-ocean--custom-yolo-model-training)
- [💻 Technologies and Tools](#-technologies-and-tools)
- [📂 Project Structure](#-project-structure)
- [⚙️ Installation and Setup](#️-installation-and-setup)
- [▶️ How to Run](#️-how-to-run)
- [📈 Results and Deliverables](#-results-and-deliverables)
- [⚠️ Challenges and Considerations](#️-challenges-and-considerations)
- [🔮 Future Improvements](#-future-improvements)
- [🙏 Acknowledgments](#-acknowledgments)

---

## 📌 Project Overview

Object detection is one of the fundamental tasks in Computer Vision. It enables machines to identify, locate, and analyze objects within images and videos.

In this project, YOLO is used to explore different computer vision applications, moving beyond basic object detection into more advanced tasks involving video processing, object tracking, spatial relationships, and custom model development.

The project demonstrates practical experience with:

- 🔍 Applying YOLO models to image and video data.
- 🗂️ Preparing and downloading custom datasets using Roboflow.
- 🧠 Training object detection models on custom datasets.
- 🎯 Detecting multiple object classes.
- 🔄 Tracking objects across video frames.
- 🔢 Counting objects as they cross a predefined line.
- 👁️ Visualizing detected objects from a selected viewpoint using VisionEye.
- 🎬 Processing and exporting annotated videos.
- 📊 Generating, saving, and analyzing model predictions.
- 💾 Managing trained model weights and training outputs.

The implementation is organized into four independent tasks, each documented in its own Jupyter Notebook.

## 🎯 Project Objectives

The main objectives of this project are:

1. Understand and implement YOLO-based object detection.
2. Explore real-world applications of object detection using video streams.
3. Work with custom datasets and different dataset formats.
4. Apply object tracking and line-based counting techniques.
5. Understand spatial visualization through VisionEye.
6. Train custom YOLO models and save their trained weights.
7. Analyze model predictions and training outputs.
8. Gain practical experience with the computer vision development workflow.

---
## 🎥 Video Demonstrations

All input and output videos are available in the project's [GitHub Releases](https://github.com/SomayaTamer/YOLO-Computer-Vision-Project/releases/tag/v1.0.0).

### 🚗 Task 2: Object Counting

| Video | Link |
|---|---|
| Input Video | [Watch / Download](https://github.com/SomayaTamer/YOLO-Computer-Vision-Project/releases/download/v1.0.0/car.detection.mp4) |
| Output Video | [Watch / Download](https://github.com/SomayaTamer/YOLO-Computer-Vision-Project/releases/download/v1.0.0/object_counting_output.mp4) |

### 👁️ Task 3: VisionEye Object Mapping

| Video | Link |
|---|---|
| Input Video | [Watch / Download](https://github.com/SomayaTamer/YOLO-Computer-Vision-Project/releases/download/v1.0.0/task.3.mp4) |
| Output Video | [Watch / Download](https://github.com/SomayaTamer/YOLO-Computer-Vision-Project/releases/download/v1.0.0/visioneye_output.mp4) |
# 🛠️ Tasks and Implementations

## 🔥 Task 1: Fire and Smoke Detection

### 📌 Overview

The first task focuses on developing a fire and smoke detection system using YOLO.

The objective is to detect fire and smoke in visual data and apply the trained detection model to video input.

This task explores how custom object detection models can be used in safety-related applications, where identifying potentially dangerous situations is important.

### 🗂️ Dataset

The dataset was obtained from Roboflow Universe.

- **Workspace:** `gfo-fc1de`
- **Project:** `fire-and-smoke-detector-yykya`
- **Dataset Version:** 14
- **Export Format:** YOLO

**Dataset distribution:**

| Dataset Split | Number of Images | Percentage |
|---|---:|---:|
| 🏋️ Training | 3,940 | 70% |
| 🔍 Validation | 1,017 | 18% |
| 🧪 Testing | 639 | 12% |
| **Total** | **5,596** | **100%** |

### ⚙️ Dataset Preprocessing

The selected dataset version includes the following preprocessing:

- Image resizing to 640 × 640 pixels.
- Stretch resizing.
- Automatic image orientation.

### 🎯 Detection Classes

The model is designed to recognize two classes:

- 🔥 Fire
- 💨 Smoke

### 🔬 Implementation Workflow

1. Prepare the Python environment and install the required libraries.
2. Access and download the custom dataset from Roboflow.
3. Extract the dataset in YOLO format.
4. Configure the dataset YAML file.
5. Load the YOLO model.
6. Configure and execute model training.
7. Monitor training progress and generated training outputs.
8. Save the trained model weights.
9. Load the trained model for inference.
10. Test the model on video input.
11. Generate and inspect annotated predictions.

### 📦 Expected Outputs

- Dataset summary and configuration.
- Training notebook.
- Training results and visualizations.
- Trained model weights.
- Video predictions showing detected fire and smoke.

**💡 Application:** Automated fire and smoke detection in visual data.

---

## 📊 Task 2: Object Counting

### 📌 Overview

The second task explores object counting in videos using YOLO and object tracking.

Unlike simple object detection, which identifies objects in individual frames, object counting requires tracking objects as they move through a video.

The objective is to count objects when they cross a predefined line.

### 🔍 Main Concepts

**1. 🎯 Object Detection**

YOLO is used to identify objects and generate bounding boxes around detected instances.

**2. 🔄 Object Tracking**

Detected objects are tracked across consecutive video frames, allowing the system to maintain object identities over time.

**3. 📏 Line-Based Object Counting**

A predefined counting line is placed in the video. When a tracked object crosses this line, the counting system updates the corresponding count.

### ⚙️ Implementation Workflow

1. Import the required libraries, including Ultralytics and OpenCV.
2. Load the YOLO detection model.
3. Prepare and upload the input video.
4. Initialize the object counting solution.
5. Define the counting region or line.
6. Process video frames.
7. Detect and track objects.
8. Identify objects crossing the counting line.
9. Update the object counts.
10. Generate and save the annotated output video.

### 🤖 Roboflow Integration

Roboflow-generated outputs were also incorporated into the task.

These include:

- 🎬 A processed video containing the counting line visualization.
- 📄 An associated JSON output containing the generated data.

The Roboflow output is compared with the results generated through the implemented code.

### 📦 Expected Outputs

- Input video.
- Roboflow-generated video.
- Roboflow JSON output.
- Code-generated annotated video.
- Object counting results.

**💡 Application:** Traffic monitoring, vehicle counting, pedestrian monitoring, and automated surveillance analytics.

---

## 👁️ Task 3: VisionEye Object Mapping

### 📌 Overview

The third task explores VisionEye, an object visualization technique available through Ultralytics.

VisionEye provides a way to visualize detected objects in relation to a selected viewpoint.

Instead of displaying only bounding boxes, the visualization connects detected objects to a reference point, making their spatial relationship easier to understand.

### 🔍 Main Concepts

- 🎯 YOLO object detection.
- 📦 Bounding box visualization.
- 📍 Object center-point identification.
- 👁️ Viewpoint-based object mapping.
- 🎬 Video frame processing.
- 🖼️ Annotated video generation.

### ⚙️ Implementation Workflow

1. Prepare the environment and import the required libraries.
2. Load the YOLO model.
3. Upload and read the input video using OpenCV.
4. Initialize the VisionEye visualization solution.
5. Define the reference viewpoint.
6. Detect objects in video frames.
7. Visualize the relationship between the selected viewpoint and detected objects.
8. Process the video frame by frame.
9. Write the annotated frames into an output video.
10. Save and inspect the final visualization.

### 📦 Expected Outputs

- Input video.
- VisionEye implementation notebook.
- Annotated output video showing the object mapping visualization.

**💡 Application:** Spatial object visualization, scene understanding, and viewpoint-based object analysis.

---

## 🧠 Task 4: Neural Ocean – Custom YOLO Model Training

### 📌 Overview

The fourth task focuses on downloading a custom dataset from Roboflow, training a YOLO object detection model, and testing the trained model on new images.

This task demonstrates the custom model training workflow, from dataset preparation to model deployment and inference.

### ⚙️ Implementation Workflow

**1. 🛠️ Environment Preparation**

- Install the required libraries.
- Import the necessary Python packages.
- Prepare the training environment.

**2. 🗂️ Dataset Preparation**

- Access the selected Roboflow dataset.
- Download the dataset in the required YOLO format.
- Extract and inspect the dataset.
- Review the dataset configuration and class information.

**3. 🏋️ Model Training**

- Load the selected YOLO architecture.
- Configure training parameters.
- Train the model on the downloaded dataset.
- Monitor the training epochs.
- Save training results and model checkpoints.

**4. 📈 Training Results**

Training outputs are used to monitor model performance and understand how the model learns throughout the training process.

Relevant outputs include training batches, validation results, and performance visualizations.

**5. 💾 Model Weights**

The trained model produces checkpoint files:

- `best.pt`: The checkpoint corresponding to the best validation performance during training.
- `last.pt`: The checkpoint saved at the final training epoch.

The best checkpoint is generally preferred for inference and deployment when it provides the strongest validation performance.

**6. 🧪 Model Inference**

After training:

- Load the trained model.
- Select new test images.
- Run YOLO predictions.
- Visualize detected objects and bounding boxes.
- Save and inspect prediction results.

### 📦 Expected Outputs

- Downloaded dataset summary.
- Training notebook.
- Training logs and visualizations.
- Saved model checkpoints.
- `best.pt` and `last.pt`.
- Predictions on multiple test images.
- Documentation explaining the training and inference workflow.

**💡 Application:** Developing custom object detection models for domain-specific visual recognition.

**🚧 Progress:** Training and final evaluation outputs are being completed. Final performance metrics and deployment results will be added after training finishes.

---

## 💻 Technologies and Tools

The project uses the following technologies and development tools:

| Technology | Purpose |
|---|---|
| 🐍 Python | Main programming language |
| 🎯 YOLO / Ultralytics | Object detection, tracking, and custom model training |
| 👁️ OpenCV | Video reading, frame processing, resizing, and output generation |
| 🤖 Roboflow | Dataset sourcing, preprocessing, and export |
| 🔥 PyTorch | Deep learning framework underlying model training |
| ☁️ Google Colab | Cloud-based notebook execution |
| 📓 Jupyter Notebook | Implementation and documentation |
| 🔢 NumPy | Numerical and array operations |
| 📊 Matplotlib | Visualization of training results and predictions |

### 🧩 Key Computer Vision Concepts

- Object Detection
- Custom Object Detection
- Bounding Boxes
- Object Tracking
- Object Counting
- Line Crossing Detection
- Video Frame Processing
- Spatial Visualization
- Model Training and Inference
- Dataset Preprocessing
- Model Evaluation

---

## 📂 Project Structure

The repository is organized into four main task directories.

```text
🚀 YOLO-Computer-Vision-Project/
│
├── 📄 README.md
│
├── 📂 Task_1_Fire_and_Smoke_Detection/
│   ├── 📓 notebook.ipynb
│   ├── 📂 input_videos/
│   └── 📂 outputs/
│
├── 📂 Task_2_Object_Counting/
│   ├── 📓 notebook.ipynb
│   ├── 📂 input_videos/
│   ├── 📂 roboflow_output/
│   │   ├── 🎬 processed_video.mp4
│   │   └── 📄 output.json
│   └── 📂 code_output/
│
├── 📂 Task_3_VisionEye/
│   ├── 📓 notebook.ipynb
│   ├── 📂 input_videos/
│   └── 📂 output_videos/
│
├── 📂 Task_4_Neural_Ocean/
│   ├── 📓 notebook.ipynb
│   ├── 📄 dataset_summary.md
│   ├── 📂 training_results/
│   ├── 📂 predictions/
│   └── 📂 weights/
│       ├── 💾 best.pt
│       └── 💾 last.pt
│
├── 📄 requirements.txt
└── 📄 .gitignore
```

*Note: Large video files, datasets, and model weights may be stored externally when they exceed GitHub's file-size limits. The repository structure describes the intended organization of the complete project.*

---

## ⚙️ Installation and Setup

### 📋 Prerequisites

- Python 3.9 or later (depending on the selected library versions).
- Google Colab or a local Python environment.
- A Google account for accessing Google Colab.
- Internet connection for downloading datasets and model weights.

### 📦 Install Required Libraries

```bash
pip install ultralytics opencv-python roboflow numpy matplotlib
```

### 📥 Import Main Libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

from ultralytics import YOLO
```

Additional imports and installation requirements are provided in the individual notebooks.

---

## ▶️ How to Run

Each task is implemented independently in its own Jupyter Notebook.

1. 📥 Clone or download this repository.
2. ☁️ Open Google Colab or Jupyter Notebook.
3. 📂 Navigate to the desired task folder.
4. 📓 Open the corresponding `.ipynb` notebook.
5. 📦 Install the required dependencies.
6. ▶️ Follow the notebook instructions sequentially.
7. 📤 Upload or download the required input data.
8. ⚡ Execute the cells to reproduce the implementation.
9. 📊 Inspect the generated predictions, visualizations, and outputs.

**⚠️ Important:** Some tasks require access to external datasets or input videos. These files may need to be downloaded or uploaded separately if they are not included in the repository.

---

## 📈 Results and Deliverables

The project produces different outputs depending on the task.

| Task | Main Deliverables |
|---|---|
| 🔥 Task 1 | Fire and smoke detection model, training outputs, and video predictions |
| 📊 Task 2 | Object counting implementation, line-based counting visualization, Roboflow output, JSON, and processed video |
| 👁️ Task 3 | VisionEye visualization and annotated video |
| 🧠 Task 4 | Custom-trained YOLO model, training results, model weights, and test-image predictions |

The notebooks provide the implementation details and execution steps for each task.

Quantitative performance metrics, including precision, recall, mAP, and other relevant evaluation measures, should be documented alongside the corresponding model's final training results.

---

## ⚠️ Challenges and Considerations

Working with computer vision models and video data introduces several practical challenges.

### 🗂️ 1. Dataset Preparation

Custom object detection requires datasets in the correct format, with properly organized images, annotations, and configuration files.

### 💻 2. Computational Resources

Model training and video processing can be computationally expensive, particularly when processing high-resolution videos or training over multiple epochs.

Google Colab GPU resources were used to support computationally intensive operations.

### ⏳ 3. Video Processing Time

Processing videos frame by frame can take considerable time depending on video duration, resolution, model complexity, and available hardware.

### 💾 4. File Storage and Management

Video outputs, datasets, and training checkpoints can occupy significant storage space. Appropriate file organization and storage management are therefore important.

### 📊 5. Model Evaluation

Training a model is only one part of the development process. Evaluating predictions on validation data and testing on previously unseen images or videos are essential for understanding real-world performance.

---

## 🔮 Future Improvements

Potential improvements and extensions include:

- 🧠 Experimenting with different YOLO model sizes and architectures.
- 📈 Improving detection accuracy through dataset augmentation and preprocessing.
- 📊 Comparing model performance using precision, recall, and mAP.
- ⚡ Optimizing inference speed for real-time applications.
- 🔄 Improving tracking consistency in crowded scenes.
- 📏 Extending object counting to multiple counting lines and directions.
- 👁️ Testing VisionEye with different viewpoints and scene configurations.
- 🧪 Evaluating custom-trained models on more diverse unseen data.
- 📷 Exploring deployment using real-time camera streams.
- 🖥️ Building a unified interface for running all four computer vision applications.

---

## 🙏 Acknowledgments

Special thanks to the platforms and open-source communities that made this project possible:

- **[Ultralytics](https://www.ultralytics.com/)** – For providing YOLO models, documentation, and computer vision solutions.
- **[Roboflow](https://roboflow.com/)** – For dataset hosting, preprocessing, and dataset export tools.
- **[Google Colab](https://colab.research.google.com/)** – For providing a cloud-based development and GPU environment.
- The open-source Computer Vision and Machine Learning community for the tools and resources used throughout this project.

---

## 👩‍💻 Author

Developed as a practical Computer Vision project exploring multiple applications of YOLO and deep learning.

**Focus Areas:** Artificial Intelligence · Machine Learning · Computer Vision · Deep Learning

⭐ If you find this project interesting, feel free to explore the notebooks and implementations!
