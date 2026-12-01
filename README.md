<div align="center">

# 👁️ VISION AI ASSISTANT
### Real-Time Multimodal Vision Assistant

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)



**Vision AI** is not just a camera script; it's an intelligent observer.  
Powered by **Google Gemini**, it perceives the world in real-time, understands context, and interacts via natural voice.

</div>

---

## ⚡ Key Features

* **🧠 Multimodal Intelligence:** Processes **Visual** and **Auditory** data simultaneously using Gemini.
* **🗣️ Voice Interaction:** Talk to your camera! Ask *"What am I holding?"* or *"Describe the room"* and get instant audio responses.
* **🛡️ Clean Vision Logic:** Uses a sophisticated "Split-Frame" architecture. It displays UI overlays to the user but sends **raw, clean footage** to the AI for maximum accuracy.
* **👤 Face Tracking:** Real-time face detection with OpenCV integration.
* **🤖 Auto-Observer Mode:** When idle, the system automatically scans and describes the environment every 20 seconds.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Core Logic** | `Python 3.11` | Main programming language |
| **Brain (LLM)** | `Google Gemini 3.6 Flash` | High-speed multimodal AI model |
| **Eyes (Vision)** | `OpenCV` | Image processing & face detection |
| **Ears (Input)** | `SpeechRecognition` | Google Speech-to-Text API |
| **Voice (Output)** | `gTTS` + `Pygame` | Natural sounding Text-to-Speech |

---

## 🧩 How It Works

```
 Camera ──► frame ──┬──► UI copy  ──► face boxes + status bar ──► window
                    │
                    └──► clean copy ──► Gemini (+ voice question) ──► answer
                                                                      │
 Microphone ──► SpeechRecognition ──► question                       gTTS ──► speaker
```

* A background thread listens to the microphone and turns speech into text.
* When a question arrives (or every 20 s when idle), the **clean** frame is sent to Gemini in another thread, so the video never freezes.
* The answer is spoken back with gTTS and played via Pygame, without writing audio files to disk.

---

## 🚀 Setup

**1. Clone and install**

```bash
git clone https://github.com/Mert4449/Smart-Vision-AI.git
cd Smart-Vision-AI
python -m venv venv
venv\Scripts\activate          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

> On Linux, PyAudio needs `portaudio` first (`sudo apt install portaudio19-dev`). On macOS: `brew install portaudio`.

**2. Get a Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey) and set it as an environment variable — never paste it into the code:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="your-key"

# macOS / Linux
export GEMINI_API_KEY="your-key"
```

Optional: choose another model with `GEMINI_MODEL` (default: `gemini-3.6-flash`).

**3. Run**

```bash
python main.py
```

Stay quiet for a second while the microphone calibrates, then ask something like *"What am I holding?"*. Press **`q`** in the video window to quit.

---

## 📁 Project Structure

```
Smart-Vision-AI/
├── main.py            # Camera loop, voice thread, Gemini calls, TTS
├── requirements.txt
└── README.md
```

---

## 🗺️ Roadmap

- [ ] Turkish voice mode (speech recognition + TTS in `tr`)
- [ ] Wake word so the assistant only reacts when called
- [ ] Configurable auto-scan interval

---

<div align="center">

Made by **[Mert Sezer](https://github.com/Mert4449)** · Özyeğin University

</div>
