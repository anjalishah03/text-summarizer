# Text Summarizer

A simple web app that summarizes text using **T5-small** fine-tuned on the **SAMSum** dialogue dataset, built with [Hugging Face Transformers](https://huggingface.co/docs/transformers). It has a **FastAPI** backend that serves the model and a minimal HTML/JavaScript frontend where you paste text and get a short summary back.

## Demo

![Text Summarizer screenshot]screenshot\image.png

Paste a conversation, click **Summarize**, and the generated summary appears below the button.

## Features

- Summarize any pasted text or dialogue in one click
- Fine-tuned T5 model loaded locally from the `saved_model/` folder
- REST API endpoint (`POST /summarize/`) you can call from other apps
- Automatic interactive API docs via Swagger UI (`/docs`)
- Runs on GPU (CUDA) if available, otherwise falls back to CPU

## Tech Stack

| Layer     | Technology                                  |
|-----------|---------------------------------------------|
| Backend   | FastAPI, Uvicorn                            |
| Model     | T5-small (`T5ForConditionalGeneration`), PyTorch |
| NLP       | Hugging Face Transformers                   |
| Frontend  | HTML, CSS, vanilla JavaScript (Jinja2-served) |

## Project Structure

```
.
├── app.py             # FastAPI app: loads model, defines API + serves the page
├── index.html         # Frontend UI (served at "/")
├── requirements.txt   # Python dependencies
├── LICENSE            # MIT License
├── screenshots/       # UI screenshots used in this README
├── saved_model/       # Fine-tuned T5 model + tokenizer files (not included, see below)
└── README.md
```

## How It Works

1. The user enters text in the browser and clicks **Summarize**.
2. `index.html` sends the text as JSON to `POST /summarize/`.
3. The backend cleans the text (removes extra whitespace, newlines and HTML tags, and lowercases it).
4. The text is tokenized (max 512 tokens, truncated if longer) and passed to the T5 model.
5. The model generates a summary using **beam search** (`num_beams=4`, `max_length=150`).
6. The decoded summary is returned as JSON and shown on the page.

## Model & Training

| Item          | Details |
|---------------|---------|
| Base model    | [`t5-small`](https://huggingface.co/google-t5/t5-small) (~60M parameters) |
| Task          | Abstractive summarization |
| Dataset       | [SAMSum](https://huggingface.co/datasets/Samsung/samsum), roughly 16k messenger-style English conversations, each with a human-written summary |
| Input length  | 512 tokens |
| Output length | up to 150 tokens |

T5-small was chosen because it is lightweight and fast enough to run on a CPU, which makes the app easy to run locally. Because SAMSum consists of chat conversations, the model works best on **dialogues and informal chat-style text** (e.g. `Anna: Are we meeting today? Tom: Yes, at 5pm.`), and may be less accurate on long articles or formal documents.

If you want to add your training notebook or script to the repo, link it here.

## Getting Started

### Prerequisites

- Python 3.9+
- A trained/fine-tuned T5 model saved in a `saved_model/` folder next to `app.py` (it must contain the model weights and tokenizer files, e.g. saved with `model.save_pretrained("saved_model")` and `tokenizer.save_pretrained("saved_model")`)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/anjalishah03/text-summarizer.git
cd text-summarizer

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
pip install jinja2 sentencepiece
```

> `jinja2` is required for serving the HTML page and `sentencepiece` is required by the T5 tokenizer. If they are not already in your `requirements.txt`, consider adding them.

### Add the model

Place your fine-tuned model files inside a `saved_model/` directory in the project root:

```
saved_model/
├── config.json
├── model.safetensors      # or pytorch_model.bin
├── tokenizer_config.json
├── spiece.model
└── ...
```

### Run the app

```bash
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

## API Usage

### `POST /summarize/`

**Request body**

```json
{
  "dialogue": "Your long text goes here..."
}
```

**Response**

```json
{
  "summary": "A short summary of the text."
}
```

**Example with curl**

```bash
curl -X POST http://127.0.0.1:8000/summarize/ \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Your long text goes here..."}'
```

Interactive docs are available at **http://127.0.0.1:8000/docs**.

## Configuration

You can tweak generation behavior in `app.py` inside `summarize_dialogue()`:

| Parameter    | Current value | Effect                                   |
|--------------|---------------|------------------------------------------|
| `max_length` | 150           | Maximum length of the generated summary  |
| `num_beams`  | 4             | Beam search width (higher = slower, often better) |
| Input limit  | 512 tokens    | Longer inputs are truncated              |

## Limitations

- Inputs longer than 512 tokens are truncated, so only the beginning of very long texts is summarized.
- Input text is lowercased during preprocessing, so the summary will typically be lowercase too.
- The model was fine-tuned on SAMSum (short chat dialogues), so it performs best on conversational text and may be less accurate on news articles or formal documents.
- T5-small is a small model, so summaries can occasionally miss details or be slightly inaccurate.

## Future Improvements

- Handle long documents by chunking the input
- Add adjustable summary length in the UI
- Docker support for easy deployment
- Support for file uploads (PDF/TXT)

## Contributing

Contributions, issues and feature requests are welcome. Feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
