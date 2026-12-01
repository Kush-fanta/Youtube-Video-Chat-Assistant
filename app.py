# standard libs
import os
import re
import warnings
warnings.filterwarnings("ignore")
from typing import Dict, Any, List
from urllib.parse import urlparse, parse_qs
# Streamlit & dotenv
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# YouTube transcript
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    RequestBlocked,
    CouldNotRetrieveTranscript,
)

# LangGraph
from langgraph.graph import StateGraph, START, END

# LangChain 1.x integrations
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "baidu/ernie-5.5-flash-preview:free"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b:free"


def get_secret(name):
    """Read a value from Streamlit secrets, falling back to environment variables (.env is loaded above)."""
    try:
        value = st.secrets.get(name)
    except Exception:  # st.secrets raises when no secrets.toml exists
        value = None
    return value or os.getenv(name)


def describe_api_error(exc: Exception) -> str | None:
    """Plain-language message for common OpenRouter/API failures, or None if it's something else.

    Also checks the exception's direct cause/context, in case the API error was wrapped (e.g. by LangGraph).
    """
    for err in (exc, exc.__cause__, exc.__context__):
        if err is None:
            continue
        status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
        name = type(err).__name__
        if status == 429 or "RateLimit" in name:
            return ("The AI service is busy right now: the shared free quota has been used up. "
                    "Please try again in a few minutes, or paste your own OpenRouter API key in the sidebar.")
        if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
            return "The OpenRouter API key was rejected. Check the key in the sidebar or the app's secrets."
        if status == 402 or "InsufficientCredits" in name:
            return "The OpenRouter account is out of credits for this model. Try again later or use your own key."
        if status in (502, 503) or "APIConnection" in name or "APITimeout" in name or "InternalServer" in name:
            return "The AI service didn't respond. Please try again in a moment."
    return None


def extract_video_id(url):
    """Return the 11-character video ID from any common YouTube link (or a bare ID), else ""."""
    url = (url or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    parsed = urlparse(url if "://" in url else "https://" + url)
    host = parsed.netloc.lower().split(":")[0]
    for prefix in ("www.", "m.", "music."):
        host = host.removeprefix(prefix)
    video_id = ""
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "youtube-nocookie.com"):
        video_id = (parse_qs(parsed.query).get("v") or [""])[0]
        if not video_id:  # /shorts/<id>, /live/<id>, /embed/<id>, /v/<id>
            parts = parsed.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in ("shorts", "live", "embed", "v"):
                video_id = parts[1]
    return video_id if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) else ""


def pick_transcript(transcript_list):
    """Prefer English captions; otherwise use whatever language exists (manual captions before auto-generated)."""
    try:
        return transcript_list.find_transcript(["en", "en-US", "en-GB", "en-IN"])
    except NoTranscriptFound:
        for transcript in transcript_list:
            return transcript
        raise


LLM_MODEL = get_secret("OPENROUTER_MODEL") or DEFAULT_LLM_MODEL
EMBED_MODEL = get_secret("OPENROUTER_EMBED_MODEL") or DEFAULT_EMBED_MODEL
openrouter_api_key = get_secret("OPENROUTER_API_KEY")  # sidebar input below is the fallback


@st.cache_resource
def get_llm(api_key, model):
    return ChatOpenAI(model=model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0.2)


@st.cache_resource
def get_embeddings(api_key, model):
    # check_embedding_ctx_length=False sends raw strings; otherwise tiktoken token IDs
    # are sent, which non-OpenAI embedding models reject.
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},  # plain float vectors; widest OpenRouter provider support
    )


class YoutubeStateGraph(Dict):
    url:str
    video_id:str
    transcript:str
    chunks:List[str]
    vector_store:Any
    retriever:Any
    user_query:str
    llm_response:str

def fetch_youtube_video_id(graph:YoutubeStateGraph)->YoutubeStateGraph:
    video_id = extract_video_id(graph["url"])
    if not video_id:
        raise ValueError(
            "Couldn't find a YouTube video in that link. Paste a video URL such as "
            "https://www.youtube.com/watch?v=..., https://youtu.be/... or a Shorts link."
        )
    return {"video_id":video_id}

def fetch_youtube_transcript(graph:YoutubeStateGraph)->YoutubeStateGraph:
    video_id = graph["video_id"]
    try:
        # youtube-transcript-api 1.x: list the available captions, prefer English, else any language
        transcript_list = YouTubeTranscriptApi().list(video_id)
        transcript_data = pick_transcript(transcript_list).fetch()
    except TranscriptsDisabled:
        raise ValueError("Captions are turned off for this video, so it can't be loaded. Try another video.")
    except NoTranscriptFound:
        raise ValueError("This video has no captions in any language, so it can't be loaded. Try another video.")
    except VideoUnavailable:
        raise ValueError("This video is unavailable (private, deleted or region-locked).")
    except RequestBlocked:
        raise ValueError("YouTube is temporarily blocking transcript requests from this server. Please try again later.")
    except CouldNotRetrieveTranscript as e:
        raise ValueError(f"Couldn't fetch this video's captions: {type(e).__name__}.")

    # FetchedTranscript yields FetchedTranscriptSnippet objects with a .text attribute
    transcript = " ".join(snippet.text for snippet in transcript_data).strip()
    if not transcript:
        raise ValueError("This video's captions are empty, so there is nothing to chat about.")
    return {"transcript":transcript}

def spit_transcript(graph:YoutubeStateGraph)->YoutubeStateGraph:
    try:
        if graph["transcript"]=="":
            st.warning("Empty transcript, skipping chunking")
            return {"chunks":[]}
        
        transcript = graph["transcript"]
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=200
        )
        chunks = splitter.split_text(transcript)
        return {"chunks":chunks}
    except Exception as e:
        # API errors (rate limit, bad key, ...) are shown as a friendly warning by the caller
        if describe_api_error(e) is None:
            st.error(f"Error in spit_transcript: {str(e)}")
            import traceback
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
        raise

def create_embeddings(graph:YoutubeStateGraph)->YoutubeStateGraph:
    try:
        
        chunks = graph["chunks"]
        
        # Check if chunks is empty
        if not chunks or len(chunks) == 0:
            st.error("No chunks to create embeddings from. Cannot proceed.")
            raise ValueError("Empty chunks list - cannot create embeddings")
        
        embeddings_model = get_embeddings(openrouter_api_key, EMBED_MODEL)
        vector_store = FAISS.from_texts(chunks, embeddings_model)

        return {"vector_store": vector_store}
    except Exception as e:
        # API errors (rate limit, bad key, ...) are shown as a friendly warning by the caller
        if describe_api_error(e) is None:
            st.error(f"Error in create_embeddings: {str(e)}")
            import traceback
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
        raise

def retriever(graph:YoutubeStateGraph)->YoutubeStateGraph:
    try:
        retriever = graph["vector_store"].as_retriever(search_type="similarity", search_kwargs={"k":4})
        return {"retriever":retriever}
    except Exception as e:
        st.error(f"Error in retriever: {str(e)}")
        raise

def augmentation(graph:YoutubeStateGraph)->YoutubeStateGraph:
    try:
        
        llm = get_llm(openrouter_api_key, LLM_MODEL)
        
        context = graph["retriever"].invoke(graph["user_query"])
        
        template_string = """
        You are an AI assistant helping to answer user queries based on the context provided from a Youtube video transcript.
        Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Do not use your own knowledge or prior beliefs, only the context below.
        Context:
        {context}
        Question: {question}
        """
        
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template_string
        )
        chain = prompt|llm
        response = chain.invoke({
            "context":context,
            "question":graph["user_query"]
        })
        
        response = response.content.strip()
        return {"llm_response":response}
    except Exception as e:
        # API errors (rate limit, bad key, ...) are shown as a friendly warning by the caller
        if describe_api_error(e) is None:
            st.error(f"Error in augmentation: {str(e)}")
            import traceback
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
        raise

# Ingestion workflow: runs once per video ("Load Video"); the retriever is kept in session state
ingest_workflow = StateGraph(YoutubeStateGraph)
ingest_workflow.add_node("fetch_youtube_video_id", fetch_youtube_video_id)
ingest_workflow.add_node("fetch_youtube_transcript", fetch_youtube_transcript)
ingest_workflow.add_node("spit_transcript", spit_transcript)
ingest_workflow.add_node("create_embeddings", create_embeddings)
ingest_workflow.add_node("retriever", retriever)
ingest_workflow.add_edge(START, "fetch_youtube_video_id")
ingest_workflow.add_edge("fetch_youtube_video_id", "fetch_youtube_transcript")
ingest_workflow.add_edge("fetch_youtube_transcript", "spit_transcript")
ingest_workflow.add_edge("spit_transcript", "create_embeddings")
ingest_workflow.add_edge("create_embeddings", "retriever")
ingest_workflow.add_edge("retriever", END)
ingest_app = ingest_workflow.compile()

# Answer workflow: runs per chat message (retrieve + answer only)
answer_workflow = StateGraph(YoutubeStateGraph)
answer_workflow.add_node("augmentation", augmentation)
answer_workflow.add_edge(START, "augmentation")
answer_workflow.add_edge("augmentation", END)
answer_app = answer_workflow.compile()

# Streamlit App
st.set_page_config(page_title="YouTube RAG Chat", page_icon="🎥", layout="wide")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_url" not in st.session_state:
    st.session_state.current_url = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# Sidebar for YouTube URL input
with st.sidebar:
    st.title("🎥 YouTube Video")
    st.markdown("---")

    # The app's own key (secrets / env) is the default; a key typed here overrides it.
    default_api_key = openrouter_api_key
    user_api_key = st.text_input(
        "OpenRouter API Key (optional)" if default_api_key else "OpenRouter API Key",
        type="password",
        help="Optional: use your own key. Leave empty to use the app's built-in key." if default_api_key
        else "Or set OPENROUTER_API_KEY in Streamlit secrets / the environment",
    ).strip()
    openrouter_api_key = user_api_key or default_api_key
    if user_api_key:
        st.caption("Using your OpenRouter API key.")
    elif default_api_key:
        st.caption("Using the app's built-in OpenRouter key.")
    
    youtube_url = st.text_input(
        "Enter YouTube URL:",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Paste a YouTube video URL to analyze"
    )
    
    if st.button("Load Video", type="primary", use_container_width=True):
        if not openrouter_api_key:
            st.warning("Please enter your OpenRouter API key")
        elif youtube_url:
            # Check if URL is different from current
            if youtube_url != st.session_state.current_url:
                with st.spinner("Loading video transcript and creating embeddings..."):
                    try:
                        # Fetch transcript, chunk, embed and build the retriever (once per video)
                        ingest_state = ingest_app.invoke({"url": youtube_url})

                        # Store in session
                        st.session_state.current_url = youtube_url
                        st.session_state.retriever = ingest_state["retriever"]
                        st.session_state.messages = []  # Clear chat history
                        
                        st.success("✅ Video loaded successfully!")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        api_msg = describe_api_error(e)
                        if api_msg:
                            st.warning(api_msg)
                        else:
                            st.error(f"Error loading video: {str(e)}")
                            import traceback
                            with st.expander("Technical details"):
                                st.code(traceback.format_exc())
            else:
                st.info("This video is already loaded!")
        else:
            st.warning("Please enter a YouTube URL")
    
    if st.session_state.current_url:
        st.markdown("---")
        st.markdown("**Current Video:**")
        st.code(st.session_state.current_url, language=None)
        
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# Main chat interface
st.title("💬 YouTube Video Chat Assistant")
st.markdown("Ask questions about the YouTube video content!")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the video..."):
    if not st.session_state.current_url:
        st.warning("⚠️ Please load a YouTube video first using the sidebar!")
    elif not openrouter_api_key:
        st.warning("⚠️ Please enter your OpenRouter API key in the sidebar!")
    else:
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Retrieve from the already-built index and answer
                    final_state = answer_app.invoke({
                        "retriever": st.session_state.retriever,
                        "user_query": prompt
                    })
                    response = final_state["llm_response"]
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    api_msg = describe_api_error(e)
                    if api_msg:
                        # Temporary problem: show it, but don't keep it in the chat history
                        st.warning(api_msg)
                    else:
                        error_msg = f"Error generating response: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Show initial message if no video loaded
if not st.session_state.current_url:
    st.info("👈 Start by loading a YouTube video from the sidebar!")

