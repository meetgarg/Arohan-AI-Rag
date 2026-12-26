# Arohan AI

An AI-assisted healthcare research prototype combining respiratory sound
classification, phonocardiogram (PCG) classification, and a Retrieval-Augmented
Generation (RAG) knowledge assistant.

## Features

- Respiratory sound classification using Random Forest and SVM.
- PCG heart sound classification using Random Forest and SVM.
- RAG-based medical and model-documentation question answering.
- FAISS vector search with Sentence Transformers.
- Streamlit interface.

## Project Structure

```text
Arohan_AI_RAG/
├── app.py
├── requirements.txt
├── Knowledge_Base/
│   ├── Respiratory/
│   ├── PCG_Heart_Sounds/
│   ├── Cardiovascular/
│   └── Model_Documentation/
├── Models/
│   ├── Respiratory/
│   └── PCG/
├── Vector_Store/
│   ├── arohan_faiss.index
│   └── chunk_metadata.json
├── Evaluation/
└── Logs/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/meetgarg/Arohan-AI-Rag.git
cd Arohan-AI-Rag
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

## Models

### Respiratory Sound Model

Classifies five respiratory sound categories:
- Crackles
- Wheezing
- Normal respiratory sounds
- Bronchial breath sounds
- Rhonchi

Algorithms: Random Forest and Support Vector Machine.

### PCG Heart Sound Model

Classifies heart sound recordings into:
- Normal
- Abnormal

Dataset: CirCor DigiScope Phonocardiogram Dataset.

Algorithms: Random Forest and Support Vector Machine.

## RAG Architecture

The knowledge assistant uses:
- Sentence Transformers for text embeddings.
- FAISS for vector similarity search.
- Hugging Face Transformers for language generation.
- A curated knowledge base for retrieval.

## Technology Stack

- Python
- Streamlit
- Scikit-learn
- Librosa
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- FAISS

## Important Limitations

This is a research prototype and is not a clinically validated diagnostic system.

The respiratory and PCG models use different datasets and cohorts.
Their predictions must not be combined into a cardiovascular disease
diagnosis or clinical risk score.

The PCG dataset is derived from a Brazilian cohort and is
not representative of Indian adults.

Model predictions should not replace professional medical assessment.

## License

Add an appropriate project license before public distribution.
