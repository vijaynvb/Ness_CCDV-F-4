# MultiPDF Chat App

---

## Introduction

The MultiPDF Chat App is a Python application that allows you to chat with multiple PDF documents. You can ask questions about the PDFs using natural language, and the application will provide relevant responses based on the content of the documents. This app uses Claude (through the Anthropic SDK) to generate accurate answers to your queries, and Voyage AI embeddings to find the relevant passages. Please note that the app will only respond to questions related to the loaded PDFs.

---

## How It Works

The application follows these steps to provide responses to your questions:

1. PDF Loading: The app reads multiple PDF documents and extracts their text content.

2. Text Chunking: The extracted text is divided into smaller chunks that can be processed effectively.

3. Embeddings: The chunks are converted into vector representations (embeddings) with a Voyage AI model and kept in an in-memory index.

4. Similarity Matching: When you ask a question, the app embeds it and finds the most semantically similar chunks by cosine similarity.

5. Response Generation: The selected chunks, plus the last few turns of the conversation, are passed to Claude, which generates a response based on the relevant content of the PDFs.

---

## Dependencies and Installation

To install the MultiPDF Chat App, please follow these steps:

**1.** Clone the repository to your local machine.

**2.** Install the required dependencies by running the following command:

```
pip install -r requirements.txt
```

**3.** Create a `.env` file in this folder with your API keys:

```
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=pa-...
```

Get an Anthropic key at [console.anthropic.com](https://console.anthropic.com) and a Voyage AI key at [voyageai.com](https://www.voyageai.com).

Optional settings (environment variables or `.env`):

- `CLAUDE_MODEL`: the Claude model that answers questions (default `claude-sonnet-5-5`).
- `VOYAGE_MODEL`: the Voyage embedding model (default `voyage-3.5`).

---

## Usage

To use the MultiPDF Chat App, follow these steps:

**1.** Ensure that you have installed the required dependencies and that `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY` are set.

**2.** From this folder, run the `streamlit.py` file using the Streamlit CLI:

```commandline
streamlit run streamlit.py
```

Use the `streamlit` command rather than `python -m streamlit`. Because this folder contains a file named `streamlit.py`, `python -m streamlit` would load that file instead of the Streamlit package.

**3.** The application will launch in your default web browser, displaying the user interface.

**4.** Load multiple PDF documents into the app by following the provided instructions.

**5.** Ask questions in natural language about the loaded PDFs using the chat interface.