# IntelliRead-AI
AI-powered RAG Book Assistant that allows users to upload PDF books and ask questions using LangChain, HuggingFace Embeddings, ChromaDB, and Google Gemini.
# 📚 RAG Book Assistant

### Your Personal AI Reading Companion | Ask Questions From Your PDF

An AI-powered PDF Question Answering application built using **Retrieval-Augmented Generation (RAG)**. Upload your PDF books, ask questions, and get intelligent, context-aware answers using Google Gemini.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-Framework-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-purple)
![Gemini](https://img.shields.io/badge/Google-Gemini-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Embeddings-yellow)

---

## 📌 Overview

**RAG Book Assistant** is an AI-powered application that allows users to interact with their PDF books and documents through natural language conversations.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded PDF documents and generate answers using Google Gemini.

Instead of answering only from the LLM's pretrained knowledge, the application retrieves relevant document content and provides it as context to the language model.

This helps users understand books, find specific information, and ask questions without manually searching through hundreds of pages.

## ✨ Features

- 📄 **PDF Upload:** Upload PDF books and documents.
- ✂️ **Text Extraction & Chunking:** Extract text and divide it into smaller chunks.
- 🧠 **HuggingFace Embeddings:** Convert text into numerical vector representations.
- 🗄️ **ChromaDB Integration:** Store and retrieve document embeddings.
- 🔍 **Semantic Search:** Find relevant document content using MMR retrieval.
- 🤖 **Google Gemini Integration:** Generate intelligent answers using retrieved context.
- 📚 **Source References:** View retrieved passages with their PDF page numbers.
- 💬 **Chat Interface:** Ask multiple questions about your uploaded document.
- 🕘 **Chat History:** View previous questions and answers during the current session.
- 🌙 **Dark UI:** Clean and interactive Streamlit interface.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | RAG application framework |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |
| HuggingFace Embeddings | Text vectorization |
| ChromaDB | Vector database |
| Google Gemini | Large Language Model |
| Python-dotenv | Environment variable management |

## 🏗️ RAG Architecture

The application follows a Retrieval-Augmented Generation pipeline.

```text
       PDF Upload
           |
           v
    PDF Text Extraction
           |
           v
      Text Splitting
           |
           v
  HuggingFace Embeddings
           |
           v
      ChromaDB Storage
           |
           v
      User Question
           |
           v
     MMR Retrieval
           |
           v
   Relevant Document Chunks
           |
           v
     Context + Question
           |
           v
      Google Gemini
           |
           v
     Generated Answer
           |
           v
   Answer + Source References
```

## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-Book-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd RAG-Book-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**For macOS / Linux:**

```bash
source venv/bin/activate
```

**For Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Key

Create a `.env` file in the root directory.

Add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

Get your API key from:

https://aistudio.google.com/apikey

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📂 Project Structure

```text
RAG-Book-Assistant/
│
├── app.py                 # Streamlit web application
├── main.py                # Terminal-based RAG chatbot
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
├── .gitignore             # Files excluded from Git
│
└── screenshots/
    └── app-preview.png    # Application screenshot
```

## 🖥️ Application Preview

![RAG Book Assistant Screenshot](screenshots/app-preview.png)

## 🔍 How It Works

**1. Document Loading**

Users upload a PDF document, which is processed using LangChain's PyPDFLoader.

**2. Text Splitting**

The extracted text is divided into smaller chunks using RecursiveCharacterTextSplitter.

Current configuration:
- Chunk Size: 1000
- Chunk Overlap: 200

**3. Embedding Generation**

HuggingFace Embeddings convert document chunks into vector representations.

**4. Vector Storage**

ChromaDB stores the generated embeddings for efficient similarity-based retrieval.

**5. Information Retrieval**

The application uses Maximum Marginal Relevance (MMR) to retrieve relevant document chunks.

Retrieval configuration:
- k = 4
- fetch_k = 10
- lambda_mult = 0.5

**6. Answer Generation**

The retrieved document content and user question are passed to Google Gemini through a LangChain prompt template.

**7. Source References**

The application displays retrieved passages along with their PDF page numbers.

## 🎯 Learning Outcomes

Building this project helped me explore and implement:

- Retrieval-Augmented Generation (RAG).
- Large Language Model integration.
- Text embeddings and vector representations.
- Semantic search and MMR retrieval.
- Vector database management using ChromaDB.
- Document processing with LangChain.
- Prompt engineering.
- Building AI applications using Streamlit.

## 🚀 Future Improvements

Some planned improvements for the next version:

- Support multiple PDF documents.
- Hybrid Search (Keyword + Semantic Search).
- Reranking for improved retrieval accuracy.
- Persistent conversation history.
- AI-powered document summarization.
- Automatic quiz and question generation.
- FastAPI backend integration.
- RAG evaluation using RAGAS.
- Docker containerization.
- Cloud deployment.

## 👨‍💻 Author

**Piyush Raj Singh**

Aspiring AI Engineer | Python | Machine Learning | Generative AI | LLM Applications

---

### ⭐ Support

If you find this project interesting or useful, consider giving it a ⭐ on GitHub!

**Built with ❤️ by Piyush Raj Singh**
