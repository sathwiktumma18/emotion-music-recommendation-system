# 🎵 Emotion-Based Music Recommendation System

A real-time facial expression analysis and personalized music recommendation system built with **OpenCV**, **TensorFlow/Keras**, and **Streamlit**.

---

## 🌟 Overview

This application captures facial expressions via webcam, detects the user's emotion using a deep convolutional neural network, and recommends tailored music tracks based on the detected mood. Users can authenticate, manage playback, explore multilingual tracks (English, Hindi, Telugu, Punjabi, Spanish), and discover songs matching their emotional state.

---

## ✨ Features

- **Real-Time Facial Emotion Detection**: Uses OpenCV Haar Cascades for real-time face detection and deep learning CNN for emotion classification.
- **Personalized Music Recommendations**: Curates track playlists matching moods like Happy, Sad, Angry, Neutral, Surprise, and Fear.
- **Multilingual Support**: Supports multilingual music collections including Hindi, Telugu, Punjabi, English, and Spanish.
- **YouTube Music Integration**: Search and stream matching songs directly using the YouTube Data API.
- **Interactive Web Interface**: Streamlit UI featuring dark theme, emotion logs, and audio player controls.

---

## 🛠️ Technology Stack

- **Computer Vision**: OpenCV (`haarcascade_frontalface_default.xml`)
- **Deep Learning**: TensorFlow / Keras (Pre-trained emotion classification CNN)
- **Web Interface**: Streamlit
- **Data & Processing**: Pandas, NumPy
- **External APIs**: YouTube Data API v3 (optional for dynamic streaming)

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.9+ installed on your system.

### 1. Clone the Repository

```bash
git clone https://github.com/sathwiktumma18/emotion-music-recommendation-system.git
cd emotion-music-recommendation-system
```

### 2. Set Up a Virtual Environment

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r Emotion-based-music-recommendation-system-main/requirements.txt
```

### 4. Run the Application

```bash
cd Emotion-based-music-recommendation-system-main
streamlit run app.py
```

---

## 📁 Project Structure

```
emotion-music-recommendation-system/
├── Emotion-based-music-recommendation-system-main/
│   ├── app.py                               # Main Streamlit web application
│   ├── multilingual_songs.py                # Multilingual song catalog
│   ├── model.h5                             # Pre-trained emotion CNN model weights
│   ├── haarcascade_frontalface_default.xml  # OpenCV face detection Haar Cascade
│   ├── muse_v3.csv                          # Musical emotion feature dataset
│   └── requirements.txt                     # Project dependencies
├── .gitignore                               # Git ignore configuration
└── README.md                                # Project documentation
```

---

## 🔒 Security & Privacy Notice

- **No User Data Stored Remotely**: Local user sessions and databases (`users.db`) are strictly kept locally and never uploaded to public version control.
- **API Keys**: Users may optionally provide their own YouTube Data API key in the UI for streaming search queries. Keys are stored in the local session only.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
