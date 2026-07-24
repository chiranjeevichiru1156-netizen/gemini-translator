import io
import os
import csv
from PyPDF2 import PdfReader
import streamlit as st
from gtts import gTTS
from google import genai

# -----------------------------------------------------------------------------
# 1. Streamlit Web Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Gemini Translator & TTS",
    page_icon="🌐",
    layout="wide"
)

# Supported target languages: Display Name -> ISO Code for gTTS
LANGUAGES = {
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Hindi": "hi",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-cn",
    "Russian": "ru",
    "Arabic": "ar",
    "Dutch": "nl"
}

# -----------------------------------------------------------------------------
# 2. File Reading & AI Helper Functions
# -----------------------------------------------------------------------------

def extract_text_from_file(uploaded_file) -> str:
    """Extracts plain text from TXT, PDF, or CSV files."""
    file_type = uploaded_file.name.split('.')[-1].lower()
    text = ""
    
    try:
        if file_type == "txt":
            text = str(uploaded_file.read(), "utf-8")
        elif file_type == "pdf":
            pdf_reader = PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        elif file_type == "csv":
            content = uploaded_file.read().decode('utf-8')
            csv_reader = csv.reader(io.StringIO(content))
            text = "\n".join([", ".join(row) for row in csv_reader])
        else:
            st.error("Unsupported file format. Please upload TXT, PDF, or CSV.")
    except Exception as e:
        st.error(f"Error reading file: {e}")
        
    return text


def translate_text(api_key: str, text: str, target_language: str) -> str:
    """Translates text using Gemini models (targeting 2.5/3.5+ series)."""
    client = genai.Client(api_key=api_key)
    
    prompt = (
        f"You are a professional translator. Translate the following text into {target_language}. "
        f"Provide ONLY the translated text without commentary or intro text.\n\nText:\n{text}"
    )
    
    # Updated preferred models targeting 2.5 and 3.5+ series
    candidate_models = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash"
    ]
    
    # Fetch dynamically supported models for this specific API key
    try:
        raw_models = [m.name for m in client.models.list()]
        available_models = [m.replace("models/", "") for m in raw_models]
    except Exception:
        available_models = []

    # Prioritize candidate models that exist in available_models
    models_to_try = [m for m in candidate_models if m in available_models]
    
    # Fallback to candidates directly or any flash model if list API failed
    if not models_to_try:
        models_to_try = candidate_models + [m for m in available_models if "flash" in m.lower()]

    last_exception = None
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            return response.text.strip()
        except Exception as e:
            last_exception = e
            continue

    raise last_exception or Exception("Could not connect to any active Gemini model.")


def text_to_speech(text: str, lang_code: str) -> io.BytesIO:
    """Converts text to speech in-memory using gTTS."""
    tts = gTTS(text=text, lang=lang_code, slow=False)
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp

# -----------------------------------------------------------------------------
# 3. User Interface & Main Logic
# -----------------------------------------------------------------------------

st.title("🌐 AI Multilingual Translator & Audio Synthesizer")
st.write("Translate text or uploaded files using **Google Gemini** and generate MP3 audio with **gTTS**.")

# Sidebar setup
with st.sidebar:
    st.header("🔑 API Setup")
    api_key_input = st.text_input(
        "Enter Gemini API Key:",
        type="password",
        help="Get your key from Google AI Studio (aistudio.google.com)"
    )
    api_key = api_key_input or os.environ.get("GEMINI_API_KEY", "")

# Input selection tabs
tab1, tab2 = st.tabs(["✍️ Direct Text Input", "📁 Upload File"])
input_text = ""

with tab1:
    user_text = st.text_area("Enter text to translate:", height=180, placeholder="Type or paste text here...")
    if user_text:
        input_text = user_text

with tab2:
    uploaded_file = st.file_uploader("Upload document", type=["txt", "pdf", "csv"])
    if uploaded_file is not None:
        file_text = extract_text_from_file(uploaded_file)
        if file_text:
            st.success(f"Successfully loaded {uploaded_file.name}")
            input_text = file_text

# Target language selector
selected_lang_name = st.selectbox("Select Target Language:", list(LANGUAGES.keys()))
lang_code = LANGUAGES[selected_lang_name]

# Action Button Execution
if st.button("🚀 Translate & Generate Audio", type="primary"):
    if not api_key:
        st.error("Please provide a valid Gemini API Key in the sidebar.")
    elif not input_text.strip():
        st.warning("Please enter text or upload a file first.")
    else:
        with st.spinner("Translating text..."):
            try:
                translated_text = translate_text(api_key, input_text, selected_lang_name)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original Text:**")
                    st.info(input_text[:1000] + ("..." if len(input_text) > 1000 else ""))
                with col2:
                    st.markdown(f"**Translation ({selected_lang_name}):**")
                    st.success(translated_text)

                with st.spinner("Generating speech audio..."):
                    audio_fp = text_to_speech(translated_text, lang_code)
                    
                    st.markdown("---")
                    st.subheader("🔊 Audio Playback & Download")
                    st.audio(audio_fp, format="audio/mp3")
                    st.download_button(
                        label="📥 Download Audio (MP3)",
                        data=audio_fp,
                        file_name=f"translation_{lang_code}.mp3",
                        mime="audio/mp3"
                    )
            except Exception as e:
                st.error(f"Error: {e}")