# RAG System from Scratch

A Retrieval-Augmented Generation (RAG) system built from scratch using Python, Sentence Transformers, ChromaDB, and Hugging Face Transformers - without relying on frameworks such as LangChain.

The project demonstrates how to build a complete document-based question-answering pipeline, from PDF ingestion and text processing to semantic retrieval and LLM-powered response generation.

It is designed to run on hardware with less then 2GB of RAM available.
This is also one of the main reasons behind the selection of the LLM model used (Qwen/Qwen2.5-0.5B-Instruct).

### Why use a RAG?
Large Language Models (LLMs) have an important limitation: they do not automatically know the contents of private, domain-specific, or newly updated documents.

Retrieval-Augmented Generation (RAG) addresses this limitation by combining information retrieval with language generation.

Instead of relying exclusively on the knowledge encoded in an LLM, a RAG system retrieves relevant information from an external knowledge base and provides it to the model as contextual information.

This project implements that process step by step, making each component explicit and independently understandable.

For these reasons, this project can also be used for educational purposes with the following main objectives:
- Understand the internal architecture of a RAG system.
- Implement document ingestion and text preprocessing.
- Generate semantic embeddings from document chunks.
- Store and retrieve vector representations using a vector database.
- Build context-aware prompts for an LLM.
- Generate answers grounded in retrieved documents.
- Understand the interaction between retrieval quality and generation quality.

### Current state and minimum hardware required
Have a look at the [current state of the project](#current-state).

Check the guaranteed minimum [hardware specifications](#hardware-spec) needed before to run it.

## Architecture
The system architecture is built using two pipelines: **Document Ingestion** and **Question Answering**.

### 1. Document Ingestion Pipeline (Indexing)
The ingestion pipeline transforms raw PDF documents into searchable vector representations.

1. **Document Loading:** extracts text from PDF files while preserving document names and page numbers.
2. **Text Splitting:** divides extracted text into smaller chunks, using configurable chunk sizes and overlap.
3. **Embedding Generation:** converts each text chunk into a numerical vector using a Sentence Transformer model.
4. **Vector Storage:** stores text chunks, metadata, and embeddings in ChromaDB.

### 2. Question Answering Pipeline (Retrieval and Generation)
When a user submits a question, the system retrieves relevant document fragments and uses them to generate an answer.

1. **Query Embedding:** converts the user's question into a vector using the same embedding model.
2. **Semantic Retrieval:** searches ChromaDB for the most similar document chunks.
3. **Context Construction:** combines the retrieved chunks and their metadata into a structured prompt.
4. **LLM Generation:** sends the prompt to the language model and prepares the answer.
5. **Response:** returns the generated answer and the associated retrieved document sources.

## Technology Stack
- **Programming Language**: Python
- **PDF processing and text extraction**: PyMuPDF
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (semantic vector generation)
- **Vector Database**: ChromaDB (persistent storage and similarity search)
- **LLM Framework**: Hugging Face Transformers (model loading and text generation)
- **Generative Model**: `Qwen/Qwen2.5-0.5B-Instruct` (answer generation)
- **Deep Learning Framework**: PyTorch (model inference)

> [!NOTE] 
> The project deliberately avoids high-level RAG frameworks such as LangChain. The objective is to implement and understand the underlying components directly.


## Project structure
### Files explanation:
- ```config.py```:	Configuration and model parameters
- ```document_loader.py```:	Reads PDF and extracts text and metadata
- ```text_splitter.py```:	Splits documents into chunks
- ```embeddings.py```:	Generates vectors for document and query embeddings
- ```vector_store.py```:	Interaction with ChromaDB
- ```retriever.py```:	Retrieves the most relevant chunks for a query
- ```prompt.py```:	Builds the prompt using retrieved context
- ```llm.py```:	Loads the language model and generates responses
- ```rag_pipeline.py```:	Orchestrates the complete question-answering process
- ```ingest.py```:	Executes the document ingestion pipeline (indexing)
- ```main.py```:	Command-line interface for questions

- ```check_hardware.py``` and ```check_memory.py```: Retrieves info on hardware and memory

- All the files starting with ```test_``` are used to test the correspondent action.
For example: ```test_embeddings.py``` tests ```embeddings.py```.

### data/documents
The documents currently present in the folder are light testing material. Upload your own in the folder.

> [!NOTE]
When uploading your own documents, remember that all the files and functions related to test have been built using ground-truth annotation.
This means that they will have to be updated in accordance with the newly uploaded documents or they will generally be useless.

> [!NOTE] 
> Heavy volume of documents has not been tested and may affect the performance.

> [!WARNING]
> The model used is sensible to the language. For this reason remember only documents in English will provide good results.



## Installation
### 1. Clone the repository
```bash
git clone <YOUR_REPOSITORY_URL>
cd rag-from-scratch
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

Activate it:
**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure the Hugging Face model
The project uses a model hosted on Hugging Face.

Authenticate if required (usually not needed):

```bash
hf auth login
```

The configured model must be accessible from your Hugging Face account.

## Usage
### Step 1 — Add documents

Place your PDF files inside:

```text
data/documents/
```

The ingestion pipeline processes all PDF files in this directory.

### Step 2 — Build the knowledge base

Run:
```bash
python ingest.py
```

This command:

- Loads the PDF documents.
- Extracts their text and metadata.
- Splits the text into chunks.
- Generates embeddings.
- Stores the resulting data in ChromaDB.

The vector database is persisted in the `chroma_db/` directory.

### Step 3 — Run the RAG application
Start the interactive question-answering interface:
```bash
python main.py
```

You can now ask questions about the indexed documents.

Example:

```text
Question: How many hours has a standard working week?

Answer:
The standard working week is 40 hours,
distributed from Monday to Friday.

Retrieved sources:
- company_handbook.pdf (Page 1)
```

To terminate the application:

```text
exit
```

## Configuration
The main parameters can be adjusted in `src/config.py`.

- `EMBEDDING_MODEL`: Sentence Transformer used for vector generation
- `LLM_MODEL`: Hugging Face language model
- `CHUNK_SIZE`; Maximum target chunk size
- `CHUNK_OVERLAP`: Overlap between consecutive chunks
- `TOP_K`: Number of chunks retrieved for each query.

Other constant you can find in `/config.py`:
- `DO_DEBUG`: Turn on/off addictional prints and info. It does not affect the process or parameters in any way.

> [!WARNING] 
> If you update the project in any way, remember to include a .gitignore file in the project.


<a name="hardware-spec"></a>

## Hardware specification (the reason behind the LLM selection):
The hardware device used to test the code has the following specifications:
- MacBook Air
- Processors: arm64
- Chip: Apple M2
- Total Number of Cores: 8 (4 performance and 4 efficiency)
- 8GB RAM, available ~2GB during tests

You can run ```check_hardware.py``` and ```check_memory.py``` in order to get more info about your hardware and memory.


<a name="current-state"></a>

## Current state of the project:
The current implementation includes:

- PDF document ingestion.
- Page-level metadata preservation.
- Configurable text chunking.
- Semantic embeddings.
- Persistent vector storage.
- Cosine similarity-based retrieval.
- Context construction and prompt engineering.
- Local LLM inference.
- Interactive question answering.

### Limits of the model
The model (Qwen/Qwen2.5-0.5B-Instruct) still miss some answer.

It is important to notice that, in the tested examples, the chunks always contains the correct answer, leaving (unless further testing reveals otherwise) all the respinsibility on the model itself or its promt used in the process to generate the answer; [(see the examples below)](#wrong-answer).

The main cause for this is that the model itself is a small one and it is a partially forced choice due to the hardware limitations. Nevertheless, future versions will aim to improve it and hopefully solve this aspect.

Here follow some examples of question tested (that you can test yourself).

<a name="wrong-answer"></a>

Example of questions with WRONG answer:
- Each full-time employee accrues how many working days of annual leave per calendar year? 

ANSWER: "ONES"; CORRECT answer is 25 working days, reference: "Each full-time employee accrues 25 working days of annual leave per calendar year".
> [!NOTE]
> The correct answer is in chunk 1 with ```Distance: 0.3910 and Similarity: 0.6090```: "[...] Each full-time employee accrues 25 working days of annual leave per calendar year[...]"

- How long are retained monthly backups? 

ANSWER: "one month"; CORRECT answer is 12 months, reference: "Daily backups are retained for 30 days; one monthly backup is retained for 12 months".
> [!NOTE]
> The correct answer is in chunk 1 with ```Distance: 0.3805 and Similarity: 0.6195``` "[...]Daily backups are retained for 30 days; one monthly backup is retained for 12 months.[...]"

Example of questions with CORRECT answer:
- How many hours has a standard working week?
- The company provides an annual budget of EUR 600 per employee for courses, technical books, and role-related certifications Which is the annual budget per employee for courses, etc..?
- Which are regular working hours?
- What is included in reimbursable expenses?

### Example RAG response:
- QUESTION: ```What is included in reimbursable expenses?```

- example of RELEVANT CHUNK: 
```
--- CHUNK 3 ---
Document: company_handbook.pdf
Page: 2
Chunk index: 0
Distance: 0.5252
Similarity: 0.4748

TEXT:
Employee Handbook – Nordwave Solutions
Page 2
EMPLOYEE HANDBOOK – CONTINUED
Demonstration company: Nordwave Solutions Ltd.
5. Expense Reimbursement and Business Travel
Business trips must be approved by the manager before any booking is made. Reimbursable expenses include
standard-class transportation, accommodation up to EUR 140 per night, and meals up to EUR 35 per day, unless a
```

- ANSWER: ```Reimbursable expenses: standard-class transportation, accommodation up to EUR 140 per night, and meals up to EUR 35 per day```

> [!WARNING]
> This model is extremely sensible to the language used in the prompt, documents and question from the user.
> English is the only language that provides succesful answers.

## To improve:
1. **Chunking, text splitter:** improving chunk boundaries to avoid splitting words. Right now ```text_splitter.py``` calculates the next chunk position using ```next_start = end - CHUNK_OVERLAP```, leading to unpleasant truncations..
2. **Source attribution:** distinguishing retrieved documents from sources actually used to support an answer. Right now ```rag_pipeline.py``` collects all the chunk's pages, regardless of whether they are actually used in the response or not.
3. **Response experience**: having a cleaner response output.

## Next steps:
Possible improvements:
- **Retrieval quality:** evaluating the number and relevance of retrieved chunks using metrics (like Precision@K, Recall@K, etc...).
- **Hybrid Search:** combining semantic search and lexical search (Best Matching 25).
- **Advanced Chunking:** structure-aware splitting of document headings, paragraphs, and layout.
- **Context Management:** limiting and organizing the context sent to the model.
- **Evaluation:** measuring faithfulness, answer relevancy, and source quality.
- **API:** exposing the system via FastAPI.
- **Monitoring:** tracking latency, errors, retrieval, and generation.
- **Automated testing** of individual pipeline components.
- Support for **additional document formats**.