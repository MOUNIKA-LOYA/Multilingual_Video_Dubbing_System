#  AI-Powered Multilingual Video Dubbing System with Multi-Language Support and Lip Synchronization

An AI-powered application that automatically translates and dubs videos into multiple languages while preserving the speaker's voice characteristics. The system uses state-of-the-art speech recognition, machine translation, text-to-speech synthesis, and optional lip synchronization to generate natural multilingual videos.

---

##  Features

-  Speech-to-Text using Faster Whisper
-  Multilingual Translation using NLLB
-  High-quality Voice Cloning using Coqui XTTS
-  Optional Lip Synchronization using Wav2Lip
-  User-friendly Gradio Web Interface
-  Standalone Pipeline Execution
-  Automatic Audio-Video Merging with FFmpeg

---

##  Tech Stack

- Python 3.10
- PyTorch
- Faster Whisper
- Hugging Face Transformers
- Coqui XTTS
- Wav2Lip
- OpenCV
- FFmpeg
- Gradio

---

# 📂 Project Structure

```
Multilingual_Video_Dubbing_System/
│
├── app.py                 # Gradio web application
├── pipeline.py            # Standalone pipeline
├── requirements.txt
├── README.md
│
├── models/
│
├── data/
│   ├── temp/
│   ├── voices/
│   ├── outputs/
│
└── Wav2Lip/
```

---

# ⚙️ System Requirements

## Hardware

- Minimum 8 GB RAM
- 16 GB RAM Recommended
- Intel i5 Processor or higher
- NVIDIA GPU (Optional but Recommended)

## Software

- Windows 10/11
- Python 3.10.9
- FFmpeg (Added to System PATH)

---

# 📦 Required Libraries

Install all dependencies using:

```bash
pip install -r requirements.txt
```

Major libraries include:

- torch
- faster-whisper
- transformers
- gradio
- soundfile
- TTS (Coqui XTTS)
- opencv-python
- tqdm

---

#  Installation

## 1. Clone Repository

```bash
git clone https://github.com/MOUNIKA-LOYA/Multilingual_Video_Dubbing_System.git
cd Multilingual_Video_Dubbing_System
```

## 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it:

### Windows

```bash
venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Install FFmpeg

Download FFmpeg:

https://ffmpeg.org/download.html

Add the FFmpeg **bin** folder to your system PATH.

---

# ▶️ Running the Gradio Application

Start the application:

```bash
python app.py
```

Open your browser and navigate to:

```
http://localhost:7860
```

### Steps

1. Upload a video
2. Select the target language
3. Click **Run Dubbing**
4. Download the dubbed video after processing

---

# ▶️ Running the Pipeline Script

1. Place the input video in:

```
data/input_videos/
```

2. Update the input video path inside `pipeline.py`.

3. Execute:

```bash
python pipeline.py
```

4. Choose whether to enable lip synchronization (`y/n`).

5. The processed video will be saved in:

```
data/outputs/
```

---

# 🔄 Workflow

```
Input Video
      │
      ▼
Extract Audio (FFmpeg)
      │
      ▼
Speech Recognition (Faster Whisper)
      │
      ▼
Machine Translation (NLLB)
      │
      ▼
Speech Synthesis (Coqui XTTS)
      │
      ▼
Optional Lip Synchronization (Wav2Lip)
      │
      ▼
Merge Audio and Video (FFmpeg)
      │
      ▼
Dubbed Output Video
```

---



# 📈 Future Enhancements

- Real-time video dubbing
- Support for additional languages
- Speaker diarization
- Batch video processing
- Cloud deployment
- Subtitle generation
- Emotion-aware voice synthesis

---

# 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch
3. Commit your changes
4. Open a Pull Request

---

# 📄 License

This project is intended for educational and research purposes.

---

# 👩‍💻 Author

**Mounika Loya**

- GitHub: https://github.com/MOUNIKA-LOYA


---
