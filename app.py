import gradio as gr
from transformers import pipeline

# Load OpenAI Whisper for Speech-to-Text and XLM-RoBERTa for Emotion Classification
transcriber = pipeline("automatic-speech-recognition", model="openai/whisper-base")
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

def analyze_speech_emotion(audio_path):
    if audio_path is None:
        return "Please record or upload an audio clip.", {}
    
    # Step 1: Transcribe speech to text via OpenAI Whisper
    transcription = transcriber(audio_path)["text"]
    
    # Step 2: Classify emotion (joy, sadness, anger, fear, etc.)
    results = emotion_classifier(transcription)[0]
    emotion_scores = {item["label"]: round(item["score"], 4) for item in results}
    
    return transcription, emotion_scores

# Gradio Interface matching Section 3.2 & 4.5 of the Project Report
demo = gr.Interface(
    fn=analyze_speech_emotion,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or Upload Speech"),
    outputs=[
        gr.Textbox(label="Transcription (OpenAI Whisper)"),
        gr.Label(num_top_classes=4, label="Detected Emotion (RoBERTa)")
    ],
    title="Emotion Detection from Speech",
    description="Detection of anger, sadness, joy, and fear in speech using OpenAI Whisper and RoBERTa/XLM-RoBERTa."
)

if __name__ == "__main__":
    demo.launch()
