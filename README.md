# 🌸 Flower Classifier (CNN + Streamlit)

A deep learning web app that identifies the type of a flower from an image. A Convolutional Neural Network (CNN) built with TensorFlow/Keras is served through a simple Streamlit interface.

**Live demo:** [Open the Flower Classifier app](https://flower-classifier-cnn-app-jvhagtlkxbrfktogaqq9ba.streamlit.app/)

## Overview

Upload a flower photo and the model predicts one of five classes:

- 🌼 Daisy
- 🌿 Dandelion
- 🌹 Roses
- 🌻 Sunflowers
- 🌷 Tulips

The app shows the predicted flower, the confidence score, and a bar chart with the probability of every class.

## Dataset

[TensorFlow Flowers dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers) (`flower_photos`), around 3,670 images across 5 classes. The data is split 80% for training and 20% for testing.

## Model Architecture

| Layer | Details |
|-------|---------|
| Input | 150 × 150 × 3 image, pixel values scaled to 0–1 |
| Conv2D | 40 filters, 4×4, ReLU |
| MaxPooling2D | 4×4 |
| Conv2D | 50 filters, 4×4, ReLU |
| MaxPooling2D | 5×5 |
| Flatten | |
| Dense | 100 units, ReLU |
| Dense | 100 units, ReLU |
| Output Dense | 5 units, Softmax |

- Loss: sparse categorical crossentropy
- Optimizer: Adam
- Epochs: 10

## Project Structure

```
├── app.py                    # Streamlit web app
├── train_model.py            # Trains the CNN and saves the model
├── flower_Cnn_model.ipynb    # Original notebook (experimentation)
├── flower_cnn_model.keras    # Trained model
├── class_names.json          # Class order used by the model
├── requirements.txt          # Python dependencies
└── README.md
```

## Run Locally

1. Clone the repository
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app
   ```bash
   streamlit run app.py
   ```

## Train the Model Yourself

1. Download the dataset and place the `flower_photos/` folder in the project root.
2. Run:
   ```bash
   python train_model.py
   ```
3. This creates `flower_cnn_model.keras` and `class_names.json`.

## Tech Stack

Python, TensorFlow/Keras, Streamlit, NumPy, Pillow


_Your name_ · _Your GitHub / LinkedIn link_
