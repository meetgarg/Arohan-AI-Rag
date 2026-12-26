
import os
import json
import tempfile
import numpy as np
import librosa
import soundfile as sf
import joblib
import faiss
import torch
import streamlit as st

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Arohan AI",
    page_icon="🫀",
    layout="wide"
)

# Portable project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAG_PATH = BASE_DIR

RESP_MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "Respiratory"
)

PCG_MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "PCG"
)

VECTOR_PATH = os.path.join(
    BASE_DIR, "Vector_Store"
)

KNOWLEDGE_PATH = os.path.join(
    BASE_DIR, "Knowledge_Base"
)

SAMPLE_RATE = 22050


# =====================================================
# 2. LOAD MACHINE LEARNING MODELS
# =====================================================

@st.cache_resource
def load_audio_models():

    resp_rf = joblib.load(
        os.path.join(RESP_MODEL_PATH, "respiratory_random_forest.pkl")
    )

    resp_svm = joblib.load(
        os.path.join(RESP_MODEL_PATH, "respiratory_svm.pkl")
    )

    pcg_rf = joblib.load(
        os.path.join(PCG_MODEL_PATH, "pcg_random_forest.pkl")
    )

    pcg_svm = joblib.load(
        os.path.join(PCG_MODEL_PATH, "pcg_svm.pkl")
    )

    pcg_encoder = joblib.load(
        os.path.join(PCG_MODEL_PATH, "pcg_label_encoder.pkl")
    )

    return resp_rf, resp_svm, pcg_rf, pcg_svm, pcg_encoder


# =====================================================
# 3. LOAD RAG COMPONENTS
# =====================================================

@st.cache_resource
def load_rag_components():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    index = faiss.read_index(
        os.path.join(VECTOR_PATH, "arohan_faiss.index")
    )

    with open(
        os.path.join(VECTOR_PATH, "chunk_metadata.json"),
        "r"
    ) as f:
        chunks = json.load(f)

    return embedding_model, index, chunks


# =====================================================
# 4. LOAD QWEN LLM
# =====================================================

@st.cache_resource
def load_llm():

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=(
            torch.float16
            if torch.cuda.is_available()
            else torch.float32
        ),
        device_map="auto"
    )

    return tokenizer, model


# =====================================================
# 5. RESPIRATORY AUDIO PREPROCESSING
# =====================================================

def preprocess_respiratory_audio(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    segment_length = SAMPLE_RATE * 5
    hop_length = int(SAMPLE_RATE * 2.5)

    segments = []

    for start in range(
        0,
        len(audio) - segment_length + 1,
        hop_length
    ):

        segments.append(
            audio[start:start + segment_length]
        )

    if not segments:
        raise ValueError(
            "Audio must be at least 5 seconds long."
        )

    return segments


# =====================================================
# 6. RESPIRATORY FEATURE EXTRACTION
# =====================================================

def extract_respiratory_features(segment):

    features = []

    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=13
    )

    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=SAMPLE_RATE,
        n_mels=40
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))

    centroid = librosa.feature.spectral_centroid(
        y=segment,
        sr=SAMPLE_RATE
    )

    features.extend([
        np.mean(centroid),
        np.std(centroid)
    ])

    rms = librosa.feature.rms(y=segment)

    features.extend([
        np.mean(rms),
        np.std(rms)
    ])

    zcr = librosa.feature.zero_crossing_rate(
        y=segment
    )

    features.extend([
        np.mean(zcr),
        np.std(zcr)
    ])

    return np.array(features, dtype=np.float32)


# =====================================================
# 7. RESPIRATORY PREDICTION
# =====================================================

def predict_respiratory(
    file_path,
    model,
    algorithm
):

    segments = preprocess_respiratory_audio(file_path)

    features = np.array([
        extract_respiratory_features(segment)
        for segment in segments
    ])

    if features.shape[1] != 112:
        raise ValueError(
            f"Expected 112 features, got {features.shape[1]}"
        )

    predictions = model.predict(features)

    classes, counts = np.unique(
        predictions,
        return_counts=True
    )

    distribution = {
        str(label): int(count)
        for label, count in zip(classes, counts)
    }

    return {
        "predictions": predictions.tolist(),
        "distribution": distribution,
        "segments": len(segments),
        "algorithm": algorithm
    }


# =====================================================
# 8. PCG FEATURE EXTRACTION
# =====================================================

def extract_pcg_features(file_path):

    audio, sr = sf.read(file_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    audio = audio.astype(np.float32)

    features = []

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=13
    )

    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=SAMPLE_RATE
    )

    features.extend([
        np.mean(centroid),
        np.std(centroid)
    ])

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=SAMPLE_RATE
    )

    features.extend([
        np.mean(bandwidth),
        np.std(bandwidth)
    ])

    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=SAMPLE_RATE
    )

    features.extend([
        np.mean(rolloff),
        np.std(rolloff)
    ])

    rms = librosa.feature.rms(y=audio)

    features.extend([
        np.mean(rms),
        np.std(rms)
    ])

    zcr = librosa.feature.zero_crossing_rate(y=audio)

    features.extend([
        np.mean(zcr),
        np.std(zcr)
    ])

    return np.array(features, dtype=np.float32)


# =====================================================
# 9. PCG PATIENT-LEVEL PREDICTION
# =====================================================

def predict_pcg(
    file_paths,
    model,
    encoder,
    algorithm
):

    if not file_paths:
        raise ValueError("Upload at least one PCG recording.")

    recording_features = []

    for file_path in file_paths:

        features = extract_pcg_features(file_path)

        if len(features) != 36:
            raise ValueError("Expected 36 PCG features.")

        recording_features.append(features)

    patient_features = np.mean(
        np.array(recording_features),
        axis=0
    ).reshape(1, -1)

    prediction = model.predict(patient_features)

    outcome = encoder.inverse_transform(
        prediction.astype(int)
    )[0]

    return {
        "prediction": str(outcome),
        "algorithm": algorithm,
        "recordings_used": len(file_paths),
        "feature_count": 36
    }


# =====================================================
# 10. RAG DOCUMENT RETRIEVAL
# =====================================================

def retrieve_documents(
    query,
    embedding_model,
    index,
    chunks,
    top_k=3
):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding.astype("float32"),
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "score": float(score),
            "source": chunks[idx]["source"],
            "content": chunks[idx]["content"]
        })

    return results


# =====================================================
# 11. RAG ANSWER GENERATION
# =====================================================

def generate_rag_answer(
    query,
    embedding_model,
    index,
    chunks,
    tokenizer,
    model
):

    docs = retrieve_documents(
        query,
        embedding_model,
        index,
        chunks
    )

    if not docs:
        return "No relevant information found.", []

    context = "\n\n".join(
        doc["content"] for doc in docs
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are Arohan AI, a healthcare audio research "
                "assistant. Answer using the supplied context. "
                "Do not invent facts or diagnose diseases. "
                "If the context is insufficient, say so."
            )
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\nQuestion: {query}"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True
    )

    sources = list(dict.fromkeys(
        doc["source"] for doc in docs
    ))

    return answer.strip(), sources


# =====================================================
# 12. LOAD ALL COMPONENTS
# =====================================================

with st.spinner("Loading Arohan AI models..."):

    (
        resp_rf,
        resp_svm,
        pcg_rf,
        pcg_svm,
        pcg_encoder
    ) = load_audio_models()

    embedding_model, index, chunks = load_rag_components()

    tokenizer, llm = load_llm()


# =====================================================
# 13. MAIN INTERFACE
# =====================================================

st.title("🫀 Arohan AI")

st.caption(
    "AI-Powered Healthcare Audio Intelligence Platform"
)

# st.warning(
#     "Research prototype only. Predictions are not medical "
#     "diagnoses and must not replace professional assessment."
# )

tab_chat, tab_resp, tab_pcg = st.tabs([
    "AI Knowledge Assistant",
    "Respiratory Analysis",
    "PCG Heart Sound Analysis"
])


# =====================================================
# 14. RAG CHATBOT TAB
# =====================================================

with tab_chat:

    st.subheader("Arohan AI Knowledge Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("Retrieved Sources"):

                    for source in message["sources"]:
                        st.write(source)

    query = st.chat_input(
        "Ask Arohan AI a question...",
        key="rag_chat"
    )

    if query:

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Generating answer..."):

                answer, sources = generate_rag_answer(
                    query,
                    embedding_model,
                    index,
                    chunks,
                    tokenizer,
                    llm
                )

            st.markdown(answer)

            with st.expander("Retrieved Sources"):

                for source in sources:
                    st.write(source)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })


# =====================================================
# 15. RESPIRATORY ANALYSIS TAB
# =====================================================

with tab_resp:

    st.subheader("Respiratory Sound Classification")

    st.write(
        "Upload a respiratory audio recording in WAV format."
    )

    resp_file = st.file_uploader(
        "Upload respiratory audio",
        type=["wav"],
        key="resp_upload"
    )

    resp_algorithm = st.selectbox(
        "Select classifier",
        ["Random Forest", "SVM"],
        key="resp_algorithm"
    )

    if st.button(
        "Analyze Respiratory Audio",
        key="resp_analyze"
    ):

        if resp_file is None:

            st.error("Please upload an audio recording.")

        else:

            model = (
                resp_rf
                if resp_algorithm == "Random Forest"
                else resp_svm
            )

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    delete=False
                ) as tmp:

                    tmp.write(resp_file.getvalue())
                    temp_path = tmp.name

                with st.spinner("Analyzing respiratory audio..."):

                    result = predict_respiratory(
                        temp_path,
                        model,
                        resp_algorithm
                    )

                st.success("Analysis completed.")

                st.write("Audio segments:", result["segments"])

                st.write("Segment class distribution")

                st.subheader("Segment Class Distribution")

                for label, count in result["distribution"].items():
                    st.write(f"**{label}:** {count} segments")

                st.subheader("Individual Segment Predictions")

                for i, prediction in enumerate(result["predictions"], start=1):
                  st.write(f"Segment {i}: {prediction}")

                st.info(
                    "These are segment-level sound classifications, "
                    "not a patient diagnosis."
                )

            except Exception as e:

                st.error(f"Analysis failed: {e}")

            finally:

                if "temp_path" in locals() and os.path.exists(temp_path):
                    os.remove(temp_path)


# =====================================================
# 16. PCG ANALYSIS TAB
# =====================================================

with tab_pcg:

    st.subheader("PCG Heart Sound Classification")

    st.write(
        "Upload multiple WAV recordings belonging to the same patient."
    )

    pcg_files = st.file_uploader(
        "Upload PCG recordings",
        type=["wav"],
        accept_multiple_files=True,
        key="pcg_upload"
    )

    pcg_algorithm = st.selectbox(
        "Select classifier",
        ["Random Forest", "SVM"],
        key="pcg_algorithm"
    )

    if st.button(
        "Analyze PCG Recordings",
        key="pcg_analyze"
    ):

        if not pcg_files:

            st.error("Please upload PCG recordings.")

        else:

            temp_paths = []

            try:

                for uploaded_file in pcg_files:

                    with tempfile.NamedTemporaryFile(
                        suffix=".wav",
                        delete=False
                    ) as tmp:

                        tmp.write(uploaded_file.getvalue())
                        temp_paths.append(tmp.name)

                model = (
                    pcg_rf
                    if pcg_algorithm == "Random Forest"
                    else pcg_svm
                )

                with st.spinner("Analyzing PCG recordings..."):

                    result = predict_pcg(
                        temp_paths,
                        model,
                        pcg_encoder,
                        pcg_algorithm
                    )

                st.success("PCG analysis completed.")
                st.subheader("PCG Prediction Result")

                st.write(
                    "**Predicted outcome:**",
                    result["prediction"]
                )

                st.write(
                    "**Classifier:**",
                    result["algorithm"]
                )

                st.write(
                    "**Recordings used:**",
                    result["recordings_used"]
                )

                st.write(
                    "**Features generated:**",
                    result["feature_count"]
                )

                st.write("Classifier:", result["algorithm"])

                st.write(
                    "Recordings used:",
                    result["recordings_used"]
                )

                st.info(
                    "This model predicts the Normal/Abnormal "
                    "clinical outcome learned from its training "
                    "dataset. It does not diagnose cardiovascular "
                    "disease. Use recordings from the same patient."
                )

            except Exception as e:

                st.error(f"PCG analysis failed: {e}")

            finally:

                for path in temp_paths:

                    if os.path.exists(path):
                        os.remove(path)


# =====================================================
# 17. FOOTER
# =====================================================

st.divider()

st.caption(
    "Arohan AI | Research Prototype | "
    "Respiratory Audio + PCG Audio + RAG"
)
