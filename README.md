Fine-Tuned DistilBERT SMS Spam Classifier

IEEE LGU Student Branch — AI/ML Domain Final Capstone Project

1. Project Introduction & Problem Statement

This project implements a Natural Language Processing (NLP) text classification application that automatically identifies whether an SMS or text message is Spam or Legitimate (Ham) using a fine-tuned pretrained transformer model (DistilBERT).

2. Dataset Information

• Dataset: UCI SMS Spam Collection (sms_spam via Hugging Face Datasets).
• Size & Classes: ~5,574 labeled English SMS messages categorized into two classes: Legitimate (Ham) (0) and Spam (1).
• Data Cleaning & Preprocessing: Checked and removed missing (NaN) and duplicate entries, standardized column names to text and label, and performed an 80/20 train-test split (seed=42).

3. Model & Fine-Tuning Process

• Base Model: distilbert-base-uncased (Hugging Face Transformers)
• Tokenization: AutoTokenizer with padding (max_length=128) and truncation.
• Training Configuration:
	• Environment: Google Colab (T4 GPU)
	• Framework: PyTorch & Hugging Face Trainer API
	• Epochs: 3
	• Batch Size: 16 (train & eval)
	• Learning Rate: 2e-5
	• Weight Decay: 0.01
• Reproducing & Loading the Model: Because fine-tuned DistilBERT weights (~260 MB) exceed GitHub's 100 MB file limit, running DistilBERT_Spam_Classifier.ipynb in Google Colab fine-tunes the model, saves it locally to ./fine_tuned_distilbert_spam, and loads the fine-tuned model and tokenizer directly into the Hugging Face pipeline for Gradio inference.

4. Evaluation Results

Evaluated on the held-out 20% test split using scikit-learn:

Metric	Score
Accuracy
	XX.XX%
Precision
	XX.XX%
Recall
	XX.XX%
F1-Score
	XX.XX%

4. Evaluation ResultsExport to Sheets

5. Installation & Execution Steps


Option A: Run in Google Colab (Recommended)

1. Download DistilBERT_Spam_Classifier.ipynb from this repository and upload it to Google Colab (colab.research.google.com).
2. Enable GPU acceleration via Runtime > Change runtime type > T4 GPU > Save.
3. Run all cells sequentially (Runtime > Run all) to install dependencies, load and clean the dataset, fine-tune DistilBERT, view evaluation metrics, and launch the Gradio web interface.
4. Enter any message in the Gradio text box and click Submit to view the predicted category and confidence score.

Option B: Local Setup

bash
git clone https://github.com/<your-username>/distilbert-sms-spam-classifier.git
cd distilbert-sms-spam-classifier
pip install -r requirements.txt
jupyter notebook DistilBERT_Spam_Classifier.ipynb
Use code with caution.

6. Gradio Interface Implementation

python
import gradio as gr
from transformers import pipeline

classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

def predict_spam(text):
    if not text.strip():
        return "Please enter text.", 0.0
    result = classifier(text)[0]
    return result["label"], round(result["score"] * 100, 2)

interface = gr.Interface(
    fn=predict_spam,
    inputs=gr.Textbox(lines=3, placeholder="Enter an SMS or message here..."),
    outputs=[
        gr.Textbox(label="Predicted Category"),
        gr.Number(label="Confidence Score (%)")
    ],
    title="DistilBERT SMS Spam Classifier",
    description="Enter a message to classify whether it is Spam or Legitimate (Ham)."
)

interface.launch(share=True)
Use code with caution.

7. Project Screenshots
<img width="1666" height="627" alt="eval_metrics" src="https://github.com/user-attachments/assets/c83464d4-bec9-440f-b2a4-eb785cbf0aac" />
Training & Evaluation Metrics
<img width="1707" height="631" alt="gradio_spam_demo" src="https://github.com/user-attachments/assets/284ab610-04d9-4247-a10c-ef6833516d7d" />
<img width="1446" height="710" alt="training_logs" src="https://github.com/user-attachments/assets/79a2f000-80f0-45c9-8ccc-36c11602ba25" />
Gradio Application Demo
<img width="1672" height="632" alt="gradio_ham_demo" src="https://github.com/user-attachments/assets/1ff6519a-9ff7-4e34-9b7f-6c99b5f996eb" />
