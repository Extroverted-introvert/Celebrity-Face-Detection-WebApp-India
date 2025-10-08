# Face Detection and Recognition of Celebrity Faces from Video with a Flask Web App
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white)


This project demonstrates a complete pipeline for face detection and recognition, starting from a raw video file and culminating in an interactive web application. The system uses a video of an interview with Indian Olympic boxer Mary Kom to create a database of "faceprints" for her and the interviewer. This database is then used to recognize these individuals in new images uploaded via a Flask web application.

The project is broken down into several Jupyter notebooks that walk through the process step-by-step, from foundational Python concepts to model deployment.

![alt text](image.png) ![alt text](image-processed.png)

## Project Overview

The core objective is to build an end-to-end computer vision application that can:
1.  Process a video to extract individual frames.
2.  Use a pre-trained **Multi-task Cascaded Convolutional Network (MTCNN)** to detect faces, bounding boxes, and facial landmarks in the frames.
3.  Generate a unique 512-dimension "faceprint" (embedding) for each detected face using a pre-trained **Inception-ResNet V1** model.
4.  Create an average faceprint for known individuals (Mary Kom and the interviewer) and save them as a reference database.
5.  Build a **Flask** web application that allows a user to upload an image.
6.  Recognize faces in the uploaded image by comparing their embeddings to the reference database and display the results.

![alt text](image2.png) ![alt text](image2-processed.png)

## Key Features

-   **Video Processing**: Downloads, trims, and extracts frames from a YouTube video.
-   **Face Detection**: Utilizes MTCNN to accurately locate faces and their bounding boxes in an image.
-   **Facial Landmark Detection**: Identifies key facial landmarks like eyes, nose, and mouth.
-   **Face Embedding**: Creates high-dimensional vector representations (faceprints) of faces using Inception-ResNet V1.
-   **Face Recognition**: Compares the embedding of a new face to a database of known embeddings using Euclidean distance to find the closest match.
-   **Interactive Web Application**: A user-friendly web interface built with Flask for uploading images and viewing recognition results.

## Technology Stack

-   **Programming Language**: Python 3
-   **Core Libraries**:
    -   `PyTorch` & `torchvision`: For deep learning model handling and tensor operations.
    -   `facenet-pytorch`: A package providing pre-trained MTCNN and Inception-ResNet models.
    -   `OpenCV` (`opencv-python`): For video capture and frame manipulation.
    -   `Pillow` (PIL): For image processing.
    -   `matplotlib`: For visualizing images and results.
-   **Web Framework**:
    -   `Flask`: For building the web application.
    -   `Gunicorn`: As a WSGI server to run the Flask app.
-   **Video Handling**:
    -   `pytubefix`: For downloading YouTube videos.
    -   `ffmpeg`: A command-line tool for video manipulation (used via `subprocess`).
-   **Utilities**: `pathlib`, `numpy`.

## Project Structure

```
.
├── app.py                      # Main Flask application file
├── face_recognition.py         # Core logic for face detection and recognition
├── embeddings.pt               # Saved face embeddings for known individuals
├── templates/
│   └── upload.html             # HTML template for the web interface
├── notebooks/
│   ├── 1_Fix_My_Code.ipynb     # Introduction to fault-tolerant Python
│   ├── 2_Data_Preparation.ipynb # Video download, trimming, and frame extraction
│   ├── 3_Face_Detection.ipynb  # Using MTCNN for face and landmark detection
│   ├── 4_Face_Embedding_and_Recognition.ipynb # Creating and using faceprints
│   └── 5_Application_Development.ipynb # Refactoring code and building the Flask app
├── project4/
│   └── data/                   # Directory for video, frames, and images (created by notebooks)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Setup and Installation

1.  **Clone the Repository**
    ```bash
    git clone <your-repository-url>
    cd <repository-name>
    ```

2.  **Install `ffmpeg`**
    This project requires `ffmpeg` for video processing. Install it using your system's package manager.
    -   On Debian/Ubuntu: `sudo apt-get install ffmpeg`
    -   On macOS (with Homebrew): `brew install ffmpeg`

3.  **Create a Virtual Environment**
    It is highly recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

4.  **Install Python Dependencies**
    Install all the required Python libraries from `requirements.txt`.
    ```bash
    pip install -r requirements.txt
    ```
    *(If `requirements.txt` is not provided, you can create one from the imported libraries: `torch`, `torchvision`, `facenet-pytorch`, `opencv-python`, `matplotlib`, `pytubefix`, `Flask`, `gunicorn`, `Pillow`)*

## Usage and Workflow

The project is designed to be run in two main stages: data preparation and model generation via the notebooks, followed by running the web application.

### Stage 1: Generate Data and Face Embeddings (Jupyter Notebooks)

You must run the Jupyter notebooks in sequential order (`1` through `4`) to prepare the data and generate the face embeddings file (`embeddings.pt`) required by the application.

1.  **`notebooks/1_Fix_My_Code.ipynb`**: An introductory notebook on writing robust Python code using `try-except` blocks and tuple unpacking.
2.  **`notebooks/2_Data_Preparation.ipynb`**: This notebook will download the Mary Kom interview video, trim it to a manageable length, and extract individual frames into the `project4/data/extracted_frames/` directory.
3.  **`notebooks/3_Face_Detection.ipynb`**: Here, you will use MTCNN to detect faces in the extracted frames and prepare a curated dataset of images for Mary Kom and the interviewer, saving them into `project4/data/images/`.
4.  **`notebooks/4_Face_Embedding_and_Recognition.ipynb`**: This is the core machine learning step. It generates face embeddings for the curated images and calculates an average "faceprint" for each person. The final embeddings are saved to `embeddings.pt`.

After running these notebooks, you will have the `embeddings.pt` file in your root directory, which serves as the database for the face recognition app.

### Stage 2: Run the Flask Web Application

Once `embeddings.pt` is generated, you can launch the interactive web application.

1.  **Start the Gunicorn Server**
    From your terminal, run the following command in the project's root directory:
    ```bash
    gunicorn --bind 0.0.0.0:8000 app:app
    ```
    This will start the web server.

2.  **Access the Application**
    Open your web browser and navigate to `http://0.0.0.0:8000`.

3.  **Recognize Faces**
    -   Click "Choose File" to select an image (`.jpg`, `.png`) from your local machine.
    -   Click "Upload and Analyze".
    -   The application will process the image, detect any faces, and draw bounding boxes around them. If a face is recognized as Mary Kom or the interviewer, it will be labeled with their name and the confidence score (distance). Unrecognized faces will be labeled accordingly.

## License

This project is licensed under the [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) license.

## Acknowledgments

This project was developed as part of the **AI Lab: Deep Learning for Computer Vision** course by [WorldQuant University](https://www.wqu.edu/).