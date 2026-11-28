# Speech-emotion-Analyser
# Speech Emotion Analyzer

An AI/ML system developed at **L. J. Polytechnic (Dept. of Artificial Intelligence & Machine Learning)** and showcased at **LJ Innovation Village** to detect human emotional states (*joy, sadness, anger, fear*) from spoken language.

## Overview
Emotions play a pivotal role in human communication and human-computer interaction. This project bridges speech signals and emotion recognition by combining automatic speech recognition (**OpenAI Whisper**) with transformer-based NLP emotion classification (**XLM-RoBERTa / RoBERTa**) wrapped in an interactive **Gradio** web interface.

## Architecture & Tech Stack
* **Speech-to-Text (ASR):** OpenAI Whisper (`whisper-base`)
* **Emotion Classification (NLP):** Transformer Sequence Classification (`XLM-RoBERTa` / `RoBERTa`)
* **Frontend UI:** Gradio (`gr.Audio` microphone & file input, real-time transcription & confidence scores)
* **Language & Libraries:** Python, PyTorch, Hugging Face `transformers`, Gradio

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
