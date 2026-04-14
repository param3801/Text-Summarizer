from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
#initilize app
app = FastAPI(title="Text Summarization", description="Text Summarization using T5 Transformer", version="1.0")

#load model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model/")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model/")

# select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

#templating
template = Jinja2Templates(directory="templates")
# template = Jinja2Templates(directory=".")


class DialogueInputs(BaseModel):
    dialogue:str

#clean_data
#DATA PREPROCESSING
import re
def clean_data(text):
    text = re.sub(r"\r\n", " ", text) # remove line
    text = re.sub(r"\s+"," ", text) # remove space
    text = re.sub(r"<.*?>", "", text) # remove html tag
    text = text.lower()

    return text


#summarization_dialogue
def summerizatoin_text(dialogue):
    #clean data
    dialogue = clean_data(dialogue)

    # tokenize the dialogue
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length= 512,
        truncation= True,
        return_tensors="pt"
    ).to(device)
    

    #convert into tokens id  (generate summary => token ids
    model.to(device)
    targets = model.generate(
        input_ids = inputs["input_ids"],
        attention_mask = inputs["attention_mask"],
        max_length = 150,
        num_beams = 4,
        early_stopping = True,
        
    )
    #convert tokens to text (decode)
    summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    return summary

#API endpoints

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return template.TemplateResponse({"request":request},"index2.html")



@app.post("/summarize")
async def summarize(dialogue_input:DialogueInputs):
    summary = summerizatoin_text(dialogue_input.dialogue)
    return {"summary":summary}