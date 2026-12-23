# RTI Citizen Assistant – Hybrid RAG

## Live Demo

[Launch RTI Citizen Assistant](https://rti-citizen-assistant-hybrid-rag-kxkzcz4swvz9w8xuemoh6g.streamlit.app/)

## Project Overview

RTI Citizen Assistant is an AI-powered chatbot that helps users understand the Right to Information (RTI) Act, 2005 and RTI Rules, 2012.

It uses Hybrid RAG to retrieve relevant information from PDF documents and generate answers using a Large Language Model.

## Features

- RTI chatbot
- PDF document processing
- Dense and sparse embeddings
- Hybrid search using Qdrant
- AI-generated answers using Groq
- Source documents and page references
- Interactive Streamlit interface

## Technologies Used

- Python
- Streamlit
- LangChain
- Hugging Face Embeddings
- BM25
- Qdrant
- Groq API
- Hybrid RAG

## Project Workflow

PDF Documents → Text Extraction → Text Splitting → Dense and Sparse Embeddings → Qdrant Vector Database → Hybrid Retrieval → Groq LLM → Final Answer

## Sample Questions

- What is the RTI Act 2005?
- What is the RTI application fee?
- Who can file an RTI application?
- How can I file an RTI appeal?

## Future Enhancements

- Support multiple languages
- Add more official RTI documents
- Improve retrieval accuracy
- Support scanned PDF documents

## Developer

**Nidigallu Sandeep**

## Disclaimer

This project is developed for educational purposes and does not provide legal advice.
