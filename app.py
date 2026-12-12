from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import cast
import os


app = FastAPI(title="Text Summarizer", description="A simple text summarization API using T5 model.", version="1.0")

# load our model and tokenizer
model_path=os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "saved_model"
)

model= T5ForConditionalGeneration.from_pretrained(model_path)
tokenizer = T5Tokenizer.from_pretrained(model_path)

#device
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)



templates = Jinja2Templates(directory=".")

# Input schema for dialogue
class DialogueInput(BaseModel):
    dialogue:str

def clean_data(text):
    text=re.sub(r"\r\n", " ",text) #remove next lines
    text=re.sub(r"\s+"," ", text) # remove spaces
    text= re.sub(r"<.*?>", " " , text) # remove html tags
    text=text.strip().lower()
    return text


def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) # clean

    # tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # generate the summary => token ids
    
    # generate the summary => token ids
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )

     # decoded our output
    summary = tokenizer.decode(targets[0], skip_special_tokens=True) 
    return summary

# API endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )