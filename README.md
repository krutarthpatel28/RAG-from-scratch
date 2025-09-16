# RAG from Scratch

A comprehensive implementation of Retrieval-Augmented Generation (RAG) system built from scratch using LangChain, Google's Gemini AI, and ChromaDB for document-based question answering.

## 🎯 Overview

This project demonstrates how to build a RAG system that can:
- Load and process PDF documents
- Create vector embeddings for efficient document retrieval
- Answer questions based on document content using Google's Gemini AI
- Provide context-aware responses with source attribution

## 🛠️ Tech Stack

- **LangChain**: Framework for developing applications with LLMs
- **Google Gemini (gemini-1.5-flash)**: Large Language Model for generation
- **ChromaDB**: Vector database for document storage and retrieval
- **HuggingFace Embeddings**: Sentence transformers for text embeddings
- **PyPDF**: PDF document processing
- **Tiktoken**: Token counting and text splitting

## 📋 Prerequisites

- Python 3.7+
- Google API Key for Gemini AI
- Required Python packages (see installation section)

## 🚀 Installation

1. Clone the repository:
```bash
git clone <your-repository-url>
cd rag-from-scratch
```

2. Install required packages:
```bash
pip install langchain_community tiktoken langchain_google_genai langchain chromadb langchainhub langchain_core pypdf
```

3. Set up your Google API Key:
```python
import os
os.environ["GOOGLE_API_KEY"] = "your-api-key-here"
```

## 📖 Usage

### 1. Data Indexing

The system processes PDF documents through several stages:

```python
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load PDF document
doc_path = "path/to/your/document.pdf"
loader = PyPDFLoader(doc_path)
pages = loader.load()

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000, 
    chunk_overlap=200
)
chunks = text_splitter.split_documents(pages)

# Create embeddings and vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Create retriever
retriever = vectordb.as_retriever(search_kwargs={"k": 5})
```

### 2. Question Answering

```python
from langchain.prompts import ChatPromptTemplate

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

# Create prompt template
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# Create chain
chain = prompt | llm

# Ask questions
question = "Your question here"
docs = retriever.get_relevant_documents(question)
context_text = "\n\n".join([d.page_content for d in docs])
response = chain.invoke({"context": context_text, "question": question})

print(response.content)
```

## 🏗️ System Architecture

The RAG system follows this workflow:

1. **Document Processing**: PDF documents are loaded and split into manageable chunks
2. **Embedding Creation**: Text chunks are converted to vector embeddings using HuggingFace transformers
3. **Vector Storage**: Embeddings are stored in ChromaDB for efficient retrieval
4. **Query Processing**: User questions are embedded and matched against stored documents
5. **Context Retrieval**: Most relevant document chunks are retrieved based on similarity
6. **Answer Generation**: Gemini AI generates answers based on retrieved context

## 📊 Features

- **Intelligent Chunking**: Uses tiktoken-based text splitting for optimal chunk sizes
- **Semantic Search**: HuggingFace embeddings enable semantic document retrieval
- **Configurable Retrieval**: Adjustable number of retrieved documents (k=5 by default)
- **Context-Aware Responses**: Answers are generated only from provided document context
- **Persistent Storage**: ChromaDB enables persistent vector storage

## 🔧 Configuration Options

- **Chunk Size**: Adjust `chunk_size` parameter for different document types
- **Chunk Overlap**: Control `chunk_overlap` to maintain context continuity
- **Retrieval Count**: Modify `k` parameter to retrieve more/fewer relevant chunks
- **Temperature**: Adjust LLM `temperature` for response creativity vs consistency

## 📝 Example Output

```
=== Question ===
What is Chain-of-Thought (CoT) prompting and why is it important for reasoning in LLMs?

=== Answer from Gemini ===
This document does not explain Chain-of-Thought (CoT) prompting. While it mentions the "least-to-most prompting method" used in sub-question planning, it does not define or describe CoT prompting.
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- LangChain community for the excellent framework
- Google for providing Gemini AI API
- HuggingFace for transformer models
- ChromaDB team for the vector database solution

## 📞 Support

If you encounter any issues or have questions, please open an issue in the GitHub repository.

---

**Note**: Remember to keep your Google API key secure and never commit it to version control. Consider using environment variables or config files that are gitignored.
