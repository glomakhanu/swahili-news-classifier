
import gradio as gr
from transformers import pipeline
from huggingface_hub import hf_hub_download

# Load the model
classifier = pipeline(
    "text-classification",
    model="gloriah/swahili-news-classifier"
)

# Label mapping
label_names = {
    "LABEL_0": "uchumi (Economy)",
    "LABEL_1": "kitaifa (National News)",
    "LABEL_2": "michezo (Sports)",
    "LABEL_3": "kimataifa (International News)",
    "LABEL_4": "burudani (Entertainment)",
    "LABEL_5": "afya (Health)"
}

def classify_news(text):
    result = classifier(text)
    label = result[0]["label"]
    confidence = result[0]["score"] * 100
    category = label_names[label]
    return f"Category: {category}\nConfidence: {confidence:.1f}%"

# Build the interface
demo = gr.Interface(
    fn=classify_news,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Andika habari yako ya Kiswahili hapa...",
        label="Swahili News Article"
    ),
    outputs=gr.Textbox(label="Prediction"),
    title="Swahili News Classifier",
    description="Ingiza makala ya habari ya Kiswahili na mfumo utabainisha kategoria yake."
)

demo.launch()
