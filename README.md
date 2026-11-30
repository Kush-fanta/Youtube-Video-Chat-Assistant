# YouTube Video Chat Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to chat with YouTube videos using natural language. The application extracts video transcripts, creates embeddings, and uses AI to answer questions based on the video content.

## Overview

This application uses LangChain, LangGraph, and models served through [OpenRouter](https://openrouter.ai) (Baidu ERNIE 5.5 Flash for chat, NVIDIA Nemotron for embeddings) to create an intelligent chat interface for YouTube videos. It processes video transcripts, creates vector embeddings for efficient retrieval, and generates contextual responses to user queries.

## Features

- **YouTube Transcript Extraction**: Automatically fetches and processes video transcripts
- **Vector Embeddings**: Creates FAISS vector store for efficient semantic search
- **RAG Pipeline**: Implements Retrieval-Augmented Generation for accurate responses
- **Chat Interface**: ChatGPT-like conversational interface built with Streamlit
- **Session Management**: Maintains conversation history and video context
- **Dynamic Video Loading**: Load new videos and automatically create fresh embeddings (each video is embedded once; chat messages only run retrieval + answer)
- **Context-Aware Responses**: Answers based strictly on video content

## Technology Stack

- **Frontend**: Streamlit
- **Model gateway**: OpenRouter (via `langchain-openai`)
- **LLM**: Baidu ERNIE 5.5 Flash (`baidu/ernie-5.5-flash-preview:free`)
- **Embeddings**: NVIDIA Nemotron 3.5 Embed 8B (`nvidia/nemotron-3.5-embed-8b:free`)
- **Vector Store**: FAISS
- **Workflow**: LangGraph
- **Framework**: LangChain

## Architecture

The application uses two LangGraph workflows.

**Ingestion** (runs once, when you click "Load Video"; the retriever is kept in the Streamlit session):

1. **fetch_youtube_video_id**: Extracts video ID from YouTube URL
2. **fetch_youtube_transcript**: Retrieves video transcript using YouTube Transcript API
3. **split_transcript**: Splits transcript into chunks (500 characters with 200 overlap)
4. **create_embeddings**: Generates vector embeddings with the Nemotron embedding model (OpenRouter) into an in-memory FAISS index
5. **retriever**: Sets up similarity search retriever (k=4)

**Answering** (runs for every chat message):

6. **augmentation**: Retrieves the relevant chunks and generates the answer with ERNIE 5.5 Flash (OpenRouter)

## Installation

### Prerequisites

- Python 3.11 or higher
- OpenRouter API key ([openrouter.ai/keys](https://openrouter.ai/keys)); the default models are free

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Kush-fanta/Youtube-Video-Chat-Assistant
cd Youtube-Video-Chat-Assistant
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Add your OpenRouter API key (see [Secrets](#secrets)).

## Secrets

The app reads these keys:

| Key | Used for |
| --- | --- |
| `OPENROUTER_API_KEY` | LLM and embeddings |
| `OPENROUTER_MODEL` *(optional)* | Override the chat model (default `baidu/ernie-5.5-flash-preview:free`) |
| `OPENROUTER_EMBED_MODEL` *(optional)* | Override the embedding model (default `nvidia/nemotron-3.5-embed-8b:free`) |

- **Locally:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your key (git-ignored). Alternatively copy `.env.example` to `.env` (also git-ignored); the app loads it with `python-dotenv`.
- **Streamlit Community Cloud:** paste the same `KEY = "value"` lines into *App settings → Secrets*.
- If no key is configured, the app asks for it in the sidebar.

## Usage

### Running Locally

```bash
streamlit run app.py
```

### Using the Application

1. **Load a Video**:
   - Paste a YouTube URL in the sidebar
   - Click "Load Video" button
   - Wait for transcript extraction and embedding generation (done once per video)

2. **Ask Questions**:
   - Type your question in the chat input
   - Receive AI-generated responses based on video content
   - Continue the conversation with follow-up questions

3. **Load New Video**:
   - Paste a different YouTube URL
   - New embeddings are created for the new video and replace the previous ones in your session

4. **Clear History**:
   - Use "Clear Chat History" button to reset conversation



## Project Structure

```
youtube-video-chat-assistant/
├── app.py                     # Main application file
├── requirements.txt           # Python dependencies
├── .streamlit/secrets.toml.example  # Template for .streamlit/secrets.toml (not committed)
├── .env.example               # Template for .env (not committed)
├── .gitignore                 # Git ignore file
└── README.md                  # Project documentation
```

## Configuration

### Model Configuration

- **LLM Model**: `baidu/ernie-5.5-flash-preview:free` via OpenRouter
- **Temperature**: 0.2 (for consistent responses)
- **Embedding Model**: `nvidia/nemotron-3.5-embed-8b:free` via OpenRouter
- **Chunk Size**: 500 characters
- **Chunk Overlap**: 200 characters
- **Retrieval**: Top 4 similar chunks

### Environment Variables

See [Secrets](#secrets): only `OPENROUTER_API_KEY` is required.

## How It Works

### Transcript Processing

1. User provides YouTube URL
2. Application extracts video ID
3. Fetches English transcript using YouTube Transcript API
4. Splits transcript into manageable chunks

### Embedding Generation

1. Uses the Nemotron embedding model through OpenRouter
2. Creates vector embeddings for each chunk
3. Stores embeddings in an in-memory FAISS vector store
4. Keeps the retriever in the Streamlit session, so follow-up questions don't re-embed the transcript

### Query Processing

1. User asks a question
2. Question is converted to embedding
3. Retrieves 4 most similar transcript chunks
4. Sends chunks and question to ERNIE 5.5 Flash (OpenRouter)
5. AI generates response based only on provided context
6. Response displayed in chat interface

## Limitations

- Only works with videos that have English captions/transcripts
- Requires active internet connection
- Limited by YouTube Transcript API availability
- Responses based solely on transcript content (no visual information)
- FAISS index lives in memory for the browser session (recreated when the session ends)

## Error Handling

The application includes error handling for:
- Missing video transcripts
- Invalid YouTube URLs
- API failures
- Embedding generation errors

## Security

- API keys stored in Streamlit secrets (or environment / `.env`)
- No API keys in source code
- `.gitignore` prevents secret files from being committed
- Environment variables properly sanitized

## Performance Considerations

- Initial video load may take 30-60 seconds
- Embedding generation depends on transcript length
- FAISS provides fast similarity search
- Subsequent queries on the same video reuse the stored index (only retrieval + one LLM call)
