# Tool Augmented RAG Agent using LangChain

A TypeScript AI agent that combines **Retrieval-Augmented Generation (RAG)**, **hybrid search**, and **long-term memory** to answer questions using both external documents and tool calls. Built with LangChain, ChromaDB, HuggingFace embeddings, and OpenRouter.

---

## What It Does

The agent accepts a question from the command line and intelligently decides which tools to use to answer it. It can:

- **Search your documents** — loads every file placed in the `data/` folder and queries them using hybrid retrieval (vector similarity + BM25 keyword search combined via Reciprocal Rank Fusion)
- **Remember past conversations** — saves every Q&A exchange to a separate ChromaDB memory collection and retrieves relevant history in future sessions
- **Look up flight information** — returns flight duration and cost between two cities
- **Look up hotel costs** — returns accommodation cost for a city and number of nights
- **Convert currencies** — converts amounts between USD, NGN, KES, EUR, and GBP

The agent runs a tool-calling loop: it calls whatever tools it needs, feeds the results back to the LLM, and repeats until it has enough information to give a final answer. The full conversation history and final answer are printed to standard output.

---

## How to Run

### Prerequisites

- Node.js v18+
- A running ChromaDB server (`npx chromadb@latest run` in a separate terminal)
- An OpenRouter API key — get one at [openrouter.ai](https://openrouter.ai/keys)
- A HuggingFace API key — get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/Access Tokens)

### Setup

```bash
# 1. Install dependencies
npm install

# 2. Create your .env file
cp .env-example .env
# Open .env and fill in your OPENROUTER_API_KEY and HF_API_KEY

# 3. Add documents to the data/ folder (optional)
echo "Your document content here" > data/my-doc.txt

# 4. Start ChromaDB in a separate terminal
npx chromadb@latest run
```

### Running the Agent

```bash
npx tsx main.ts "Your question here"
```

### Example Prompts

```bash
# Uses flight + hotel tools
npx tsx main.ts "I'm flying round trip from Lagos to Nairobi and staying 3 nights. What is the total cost?"

# Uses currency conversion tool
npx tsx main.ts "Convert 1200 USD to NGN"

# Queries documents in data/ folder
npx tsx main.ts "What is LangChain used for?"

# Recalls past conversations from memory
npx tsx main.ts "What did I ask you earlier about travel?"

# Combines all tools
npx tsx main.ts "What is the total cost of a round trip from Lagos to Nairobi for 3 nights, in NGN?"
```

### Expected Output

```
════════════════════════════════════════════════════
  TOOL-AUGMENTED RAG AGENT
════════════════════════════════════════════════════

📂 Loading documents from data/ folder...
🗄️  Initializing vector stores...

  TOOLS CALLED DURING REASONING
[Tool] get_flight_schedule
  Input:  { "origin": "Lagos", "destination": "Nairobi", "tripType": "round-trip" }
  Output: { "totalCostUSD": 840, ... }

════════════════════════════════════════════════════
  CONVERSATION HISTORY
════════════════════════════════════════════════════

[Turn 1] 👤 User:
I'm flying round trip from Lagos to Nairobi...

[Turn 1] 🤖 Agent:
The total cost is $1,200 USD...

════════════════════════════════════════════════════
  FINAL ANSWER
════════════════════════════════════════════════════

The total cost is $1,200 USD...
```

---

## Project Structure

```
tool-augmented-rag/
├── main.ts              # Main application entry point
├── data/                # Drop your documents here (txt, pdf, csv, docx, pptx)
│   └── sample.txt       # Example document
├── chroma/              # Auto-created by ChromaDB — stores vector embeddings
├── package.json         # Project dependencies and scripts
├── .env                 # Your secret API keys (never commit this)
├── .env-example         # Template showing required environment variables
├── .npmrc               # Sets legacy-peer-deps=true to resolve dependency conflicts
└── .gitignore           # Excludes node_modules and .env from git
```

---

## File Roles

### `main.ts`
The entire application lives here. It is organized into these sections:

| Section | What it does |
|---|---|
| Environment & Constants | Loads `.env` values and sets defaults for all config |
| OpenAI Client | Initializes the OpenRouter connection using the OpenAI SDK |
| Embeddings | Sets up HuggingFace `all-MiniLM-L6-v2` for converting text to vectors |
| Document Loader | Reads all files from `data/`, splits them into 500-character chunks |
| Reciprocal Rank Fusion | Merges vector search and BM25 results into a single ranked list |
| Vector Stores | Creates two ChromaDB collections — one for documents, one for memory |
| Memory Functions | Saves and retrieves past conversations from the memory collection |
| Tool Definitions | Declares the 5 tools in OpenAI function-calling format |
| Tool Implementations | The actual logic for each tool call |
| Tool Dispatcher | Routes tool call requests to the correct implementation |
| Agent Loop | The `while` loop that keeps calling tools until the LLM has a final answer |
| Main Runner | Reads the CLI argument, orchestrates everything, prints results |

### `data/`
Place any documents you want the agent to know about here. Supported formats: `.txt`, `.md`, `.pdf`, `.csv`, `.docx`, `.pptx`. Every file in this folder is automatically loaded and indexed into ChromaDB on each run.

### `chroma/`
Auto-generated folder where ChromaDB persists vector embeddings to disk. Contains two collections — `rag-collection` (your documents) and `memory-collection` (conversation history). Do not edit manually.

### `package.json`
Lists all dependencies. Key packages: `openai` for the LLM client, `@langchain/community` for ChromaDB and BM25, `@langchain/textsplitters` for chunking, `@huggingface/inference` for embeddings, `chromadb` for the vector store client.

### `.env` / `.env-example`
`.env` holds your real secret keys and is excluded from git. `.env-example` is a safe template you can commit showing what variables are needed.

### `.npmrc`
Sets `legacy-peer-deps=true` globally for the project. This is required because `@langchain/community v1.x` has a peer dependency conflict with `openai v6.x` that would otherwise block `npm install`.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes | — | Your OpenRouter API key |
| `HF_API_KEY` | Yes | — | Your HuggingFace API key |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | OpenRouter base URL |
| `REASONING_MODEL` | No | `nvidia/nemotron-3-nano-30b-a3b:free` | LLM model to use |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `DATA_FOLDER` | No | `./data` | Folder to load documents from |