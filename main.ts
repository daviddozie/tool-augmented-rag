import * as fs from "fs";
import * as path from "path";
import { config } from "dotenv";

config();

import OpenAI from "openai";
import { HuggingFaceInferenceEmbeddings } from "@langchain/community/embeddings/hf";
import { Chroma } from "@langchain/community/vectorstores/chroma";
import { BM25Retriever } from "@langchain/community/retrievers/bm25";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";

// ENVIRONMENT & CONSTANTS

const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY!;
const HF_API_KEY = process.env.HF_API_KEY!;
const OPENROUTER_BASE_URL = process.env.OPENROUTER_BASE_URL || "https://openrouter.ai/api/v1";
const REASONING_MODEL = process.env.REASONING_MODEL || "nvidia/nemotron-3-nano-30b-a3b:free";
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || "sentence-transformers/all-MiniLM-L6-v2"
const DATA_FOLDER = process.env.DATA_FOLDER || "./data";
const CHROMA_RAG_COLLECTION = "rag-collection";
const CHROMA_MEMORY_COLLECTION = "memory-collection";
const CHUNK_SIZE = 500;
const CHUNK_OVERLAP = 50;

// OPENAI CLIENT (pointing to OpenRouter)

const openai = new OpenAI({
    apiKey: OPENROUTER_API_KEY,
    baseURL: OPENROUTER_BASE_URL,
    defaultHeaders: {
        "HTTP-Referer": "https://localhost",
        "X-Title": "Tool-Augmented-RAG",
    },
});

// EMBEDDINGS

const embeddings = new HuggingFaceInferenceEmbeddings({
    model: EMBEDDING_MODEL,
    apiKey: HF_API_KEY,
});

// DOCUMENT LOADING FROM data/ FOLDER

async function loadAllDocumentsFromFolder(folderPath: string): Promise<Document[]> {
    if (!fs.existsSync(folderPath)) {
        console.warn(`data/ folder not found. Creating it...`);
        fs.mkdirSync(folderPath, { recursive: true });
        return [];
    }

    const files = fs.readdirSync(folderPath);
    if (files.length === 0) {
        console.warn("No files found in data/ folder. RAG tool will have no context.");
        return [];
    }

    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: CHUNK_SIZE,
        chunkOverlap: CHUNK_OVERLAP,
    });

    const allDocs: Document[] = [];

    for (const file of files) {
        const filePath = path.join(folderPath, file);
        const ext = path.extname(file).toLowerCase();

        try {
            if (ext === ".txt" || ext === ".md") {
                const rawText = fs.readFileSync(filePath, "utf-8");
                const chunks = await splitter.createDocuments(
                    [rawText],
                    [{ source: filePath, filename: file }]
                );
                allDocs.push(...chunks);
                console.log(`Loaded ${file}: ${chunks.length} chunks`);

            } else if (ext === ".pdf") {
                const { PDFLoader } = await import("@langchain/community/document_loaders/fs/pdf");
                const loader = new PDFLoader(filePath);
                const docs = await loader.load();
                const chunks = await splitter.splitDocuments(docs);
                allDocs.push(...chunks);
                console.log(`Loaded ${file}: ${chunks.length} chunks`);

            } else if (ext === ".csv") {
                const { CSVLoader } = await import("@langchain/community/document_loaders/fs/csv");
                const loader = new CSVLoader(filePath);
                const docs = await loader.load();
                const chunks = await splitter.splitDocuments(docs);
                allDocs.push(...chunks);
                console.log(`Loaded ${file}: ${chunks.length} chunks`);

            } else if (ext === ".docx") {
                const { DocxLoader } = await import("@langchain/community/document_loaders/fs/docx");
                const loader = new DocxLoader(filePath);
                const docs = await loader.load();
                const chunks = await splitter.splitDocuments(docs);
                allDocs.push(...chunks);
                console.log(`Loaded ${file}: ${chunks.length} chunks`);

            } else if (ext === ".pptx") {
                const { PPTXLoader } = await import("@langchain/community/document_loaders/fs/pptx");
                const loader = new PPTXLoader(filePath);
                const docs = await loader.load();
                const chunks = await splitter.splitDocuments(docs);
                allDocs.push(...chunks);
                console.log(`Loaded ${file}: ${chunks.length} chunks`);

            } else {
                console.warn(`Skipping unsupported file: ${file}`);
            }
        } catch (err: any) {
            console.error(`Error loading ${file}: ${err.message}`);
        }
    }

    console.log(`\n✓ Total chunks indexed: ${allDocs.length}\n`);
    return allDocs;
}

// RECIPROCAL RANK FUSION (RRF)

function reciprocalRankFusion(
    vectorResults: Document[],
    bm25Results: Document[],
    k: number = 60
): Document[] {
    const scores = new Map<string, { doc: Document; score: number }>();

    const rank = (results: Document[], weight: number) => {
        results.forEach((doc, index) => {
            const key = doc.pageContent;
            const rrfScore = weight * (1 / (index + k));
            if (scores.has(key)) {
                scores.get(key)!.score += rrfScore;
            } else {
                scores.set(key, { doc, score: rrfScore });
            }
        });
    };

    rank(vectorResults, 1.0);
    rank(bm25Results, 1.0);

    return Array.from(scores.values())
        .sort((a, b) => b.score - a.score)
        .map((entry) => entry.doc);
}

// VECTOR STORES & BM25

let ragVectorStore: Chroma;
let memoryVectorStore: Chroma;
let bm25Retriever: BM25Retriever | null = null;

async function initializeVectorStores(docs: Document[]): Promise<void> {
    if (docs.length > 0) {
        ragVectorStore = await Chroma.fromDocuments(docs, embeddings, {
            collectionName: CHROMA_RAG_COLLECTION,
        });
        bm25Retriever = BM25Retriever.fromDocuments(docs, { k: 5 });
        console.log(`RAG vector store ready (${CHROMA_RAG_COLLECTION})`);
        console.log(`BM25 retriever ready`);
    } else {
        ragVectorStore = new Chroma(embeddings, {
            collectionName: CHROMA_RAG_COLLECTION,
        });
        console.log("RAG vector store initialized but empty");
    }

    memoryVectorStore = new Chroma(embeddings, {
        collectionName: CHROMA_MEMORY_COLLECTION,
    });
    console.log(`Memory vector store ready (${CHROMA_MEMORY_COLLECTION})\n`);
}

// MEMORY FUNCTIONS

async function saveConversationToMemory(
    userQuery: string,
    agentAnswer: string
): Promise<void> {
    const memoryDoc = new Document({
        pageContent: `User: ${userQuery}\nAgent: ${agentAnswer}`,
        metadata: {
            timestamp: new Date().toISOString(),
            type: "conversation",
        },
    });
    await memoryVectorStore.addDocuments([memoryDoc]);
}

async function retrieveMemory(query: string, k: number = 3): Promise<string> {
    try {
        const results = await memoryVectorStore.similaritySearch(query, k);
        if (results.length === 0) return "No relevant past conversations found.";
        return results.map((doc) => doc.pageContent).join("\n\n---\n\n");
    } catch {
        return "No memory available yet.";
    }
}

// TOOL DEFINITIONS (OpenAI function-calling format)

const toolDefinitions: OpenAI.Chat.Completions.ChatCompletionTool[] = [
    {
        type: "function",
        function: {
            name: "rag_query_tool",
            description: "Query the internal knowledge base using hybrid retrieval (vector + BM25). Use this to answer questions about documents loaded from the data/ folder.",
            parameters: {
                type: "object",
                properties: {
                    query: { type: "string", description: "The search query to look up in the knowledge base" },
                },
                required: ["query"],
            },
        },
    },
    {
        type: "function",
        function: {
            name: "memory_retrieval_tool",
            description: "Retrieve relevant past conversations from long-term memory. Use this when the user references something said earlier or asks what was discussed before.",
            parameters: {
                type: "object",
                properties: {
                    query: { type: "string", description: "The query to search past conversation memory" },
                },
                required: ["query"],
            },
        },
    },
    {
        type: "function",
        function: {
            name: "get_flight_schedule",
            description: "Returns flight schedule details including total flight time and pricing in USD.",
            parameters: {
                type: "object",
                properties: {
                    origin: { type: "string", description: "The departure city or airport" },
                    destination: { type: "string", description: "The arrival city or airport" },
                    tripType: { type: "string", enum: ["one-way", "round-trip"], description: "Whether the trip is one-way or round-trip" },
                },
                required: ["origin", "destination", "tripType"],
            },
        },
    },
    {
        type: "function",
        function: {
            name: "get_hotel_booking",
            description: "Returns hotel accommodation costs per night and total cost for a stay.",
            parameters: {
                type: "object",
                properties: {
                    city: { type: "string", description: "The city where the hotel is located" },
                    nights: { type: "number", description: "The number of nights to stay" },
                },
                required: ["city", "nights"],
            },
        },
    },
    {
        type: "function",
        function: {
            name: "convert_currency",
            description: "Converts a monetary amount from one currency to another.",
            parameters: {
                type: "object",
                properties: {
                    amount: { type: "number", description: "The amount of money to convert" },
                    from: { type: "string", description: "Source currency code e.g. USD, NGN, EUR, KES, GBP" },
                    to: { type: "string", description: "Target currency code e.g. NGN, KES, GBP, USD" },
                },
                required: ["amount", "from", "to"],
            },
        },
    },
];

// TOOL IMPLEMENTATIONS

async function ragQueryTool(query: string): Promise<string> {
    try {
        const vectorResults = await ragVectorStore.similaritySearch(query, 5);
        const bm25Results = bm25Retriever ? await bm25Retriever.invoke(query) : [];
        const merged = reciprocalRankFusion(vectorResults, bm25Results);
        const top = merged.slice(0, 5);

        if (top.length === 0) return "No relevant information found in the knowledge base.";

        return top.map((doc, i) => `[Chunk ${i + 1}]:\n${doc.pageContent}`).join("\n\n");
    } catch (err: any) {
        return `RAG query failed: ${err.message}`;
    }
}

async function memoryRetrievalTool(query: string): Promise<string> {
    return await retrieveMemory(query);
}

function getFlightSchedule(origin: string, destination: string, tripType: string): string {
    const oneWayDurationHours = 5.5;
    const oneWayCostUSD = 420;

    return JSON.stringify({
        origin,
        destination,
        tripType,
        totalFlightTimeHours: tripType === "round-trip" ? oneWayDurationHours * 2 : oneWayDurationHours,
        totalCostUSD: tripType === "round-trip" ? oneWayCostUSD * 2 : oneWayCostUSD,
    }, null, 2);
}

function getHotelBooking(city: string, nights: number): string {
    const costPerNightUSD = 120;

    return JSON.stringify({
        city,
        nights,
        costPerNightUSD,
        totalHotelCostUSD: costPerNightUSD * nights,
    }, null, 2);
}

function convertCurrency(amount: number, from: string, to: string): string {
    const rates: Record<string, number> = {
        USD_NGN: 1600, NGN_USD: 1 / 1600,
        USD_KES: 130, KES_USD: 1 / 130,
        USD_EUR: 0.92, EUR_USD: 1 / 0.92,
        USD_GBP: 0.78, GBP_USD: 1 / 0.78,
        USD_USD: 1,
        NGN_KES: 130 / 1600, KES_NGN: 1600 / 130,
    };

    const key = `${from.toUpperCase()}_${to.toUpperCase()}`;
    const rate = rates[key] ?? 1.0;

    return JSON.stringify({
        from: from.toUpperCase(),
        to: to.toUpperCase(),
        originalAmount: amount,
        exchangeRate: rate,
        convertedAmount: parseFloat((amount * rate).toFixed(2)),
    }, null, 2);
}

// TOOL DISPATCHER

async function executeTool(name: string, args: Record<string, any>): Promise<string> {
    switch (name) {
        case "rag_query_tool":
            return await ragQueryTool(args.query);

        case "memory_retrieval_tool":
            return await memoryRetrievalTool(args.query);

        case "get_flight_schedule":
            return getFlightSchedule(args.origin, args.destination, args.tripType);

        case "get_hotel_booking":
            return getHotelBooking(args.city, args.nights);

        case "convert_currency":
            return convertCurrency(args.amount, args.from, args.to);

        default:
            return `Unknown tool: ${name}`;
    }
}

// OUTPUT PRINTERS

function printConversationHistory(
    history: Array<{ role: string; content: string }>
) {
    console.log("\n" + "═".repeat(60));
    console.log("  CONVERSATION HISTORY");
    console.log("═".repeat(60) + "\n");

    history.forEach((entry, index) => {
        const label = entry.role === "user" ? "👤 User" : "🤖 Agent";
        const turn = Math.ceil((index + 1) / 2);
        console.log(`[Turn ${turn}] ${label}:`);
        console.log(entry.content);
        console.log();
    });

    console.log("═".repeat(60) + "\n");
}

// MAIN RUNNER

const SYSTEM_PROMPT = `You are a helpful AI assistant with access to the following tools:

1. rag_query_tool          — Search internal documents loaded from the data/ folder
2. memory_retrieval_tool   — Recall relevant past conversations from long-term memory
3. get_flight_schedule     — Get flight duration and costs between two cities
4. get_hotel_booking       — Get hotel accommodation costs for a city and number of nights
5. convert_currency        — Convert a monetary amount between currencies

Always think step by step. Use the most appropriate tool(s) to answer the user's question.
If multiple tools are needed, call them in logical order.
Synthesize a clear, helpful final answer after gathering all information.`;

async function main() {
    const userPrompt = process.argv[2];

    if (!userPrompt || userPrompt.trim() === "") {
        console.error(
            "\n✗ No prompt provided.\n\n" +
            "Usage:\n" +
            '  npx tsx main.ts "Your question here"\n'
        );
        process.exit(1);
    }

    console.log("\n" + "═".repeat(60));
    console.log("  TOOL-AUGMENTED RAG AGENT");
    console.log("═".repeat(60));

    // Load documents
    console.log("\n Loading documents from data/ folder...\n");
    const docs = await loadAllDocumentsFromFolder(DATA_FOLDER);

    // Initialize vector stores
    console.log("Initializing vector stores...\n");
    await initializeVectorStores(docs);

    console.log(`Prompt: "${userPrompt}"\n`);

    // Conversation history tracker (for display)
    const conversationHistory: Array<{ role: string; content: string }> = [];
    conversationHistory.push({ role: "user", content: userPrompt });

    // Messages array for LLM — same pattern as your original code
    const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userPrompt },
    ];

    let finalAnswer = "";

    try {
        // First LLM call
        let response = await openai.chat.completions.create({
            model: REASONING_MODEL,
            messages,
            tools: toolDefinitions,
            tool_choice: "auto",
        });

        let responseMessage = response.choices[0].message;
        messages.push(responseMessage);

        // Agent loop — keep calling tools until LLM stops requesting them
        while (responseMessage.tool_calls && responseMessage.tool_calls.length > 0) {
            console.log("  TOOLS CALLED DURING REASONING");

            for (const call of responseMessage.tool_calls) {
                if (call.type !== "function" || !call.function) continue;

                const args = JSON.parse(call.function.arguments);
                console.log(`\n[Tool] ${call.function.name}`);
                console.log(`  Input:  ${JSON.stringify(args, null, 2)}`);

                const result = await executeTool(call.function.name, args);

                const preview = result.length > 400
                    ? result.slice(0, 400) + "\n  ...[truncated]"
                    : result;
                console.log(`  Output: ${preview}`);

                // Feed tool result back into messages
                messages.push({
                    role: "tool",
                    tool_call_id: call.id,
                    content: result,
                });
            }

            // Next LLM reasoning pass
            response = await openai.chat.completions.create({
                model: REASONING_MODEL,
                messages,
                tools: toolDefinitions,
                tool_choice: "auto",
            });

            responseMessage = response.choices[0].message;
            messages.push(responseMessage);
        }

        finalAnswer = responseMessage.content ?? "No answer generated.";
        conversationHistory.push({ role: "agent", content: finalAnswer });

        // Save conversation to long-term memory
        await saveConversationToMemory(userPrompt, finalAnswer);
        console.log("Conversation saved to memory store.\n");

    } catch (err: any) {
        finalAnswer = `Agent encountered an error: ${err.message}`;
        conversationHistory.push({ role: "agent", content: finalAnswer });
        console.error(`\n✗ Agent error: ${err.message}\n`);
    }

    // Print full conversation history
    printConversationHistory(conversationHistory);

    // Print final answer
    console.log("═".repeat(60));
    console.log("  FINAL ANSWER");
    console.log("═".repeat(60) + "\n");
    console.log(finalAnswer);
    console.log("\n" + "═".repeat(60) + "\n");
}

main().catch((err) => {
    console.error("\nFatal error:", err.message);
    process.exit(1);
});