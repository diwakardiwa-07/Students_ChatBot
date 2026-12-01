# Campus Buddy: Project Flow

## 1. General flow (with embeddings)

```
═══════════ ⏮️ IN ADVANCE (done once) ═══════════

📕 Handbook
      │
      ▼
✂️ Split into chunks
      │
      ▼
🔢 EMBEDDING MODEL         → turns text into numbers   ← 1st place
      │
      ▼
🗄️ Chroma (vector DB)      → save


═══════════ ▶️ WHEN THE USER ASKS A QUESTION ═══════════

🙋 User question
      │
      ▼
🌐 API
      │
      ▼
🤖 AGENT
      │
      ├─ 💾 Load memory
      │
      ▼
   🧠 LLM thinks ◄─────────────────────────────┐
      │                                        │
   Need a tool?                                │
      │          │                             │
     YES         NO                            │
      │          │                             │
      ▼          ▼                             │
   🔧 Tool    💬 Final answer                   │
      │          │                             │
      │          ▼                             │
      │       💾 Save memory → 🌐 API → 🙋 ✅   │
      │                                        │
      ├─ calculator → math → "66.67" ──────────┤
      │                                        │
      └─ search_handbook                       │
            │                                  │
            ▼                                  │
         🔢 EMBEDDING MODEL  ← 2nd place        │
            turns the question into numbers    │
            │                                  │
            ▼                                  │
         🗄️ Find the closest chunks in Chroma   │
            │                                  │
            ▼                                  │
         📄 chunk TEXT ────────────────────────┘
```

---

## 2. Ingestion flow (code level)

```
run_ingestion()                                         [pipeline.py]
   │
   ├─ 1. LOAD                                           [loaders.py]
   │     └─ Reads handbook.pdf
   │        → Document(page 12: "Accommodation charges: ₹50,000 per year...")
   │
   ├─ 2. SPLIT
   │     └─ Cuts each big page into small chunks
   │        → chunk_45: "Accommodation charges: ₹50,000 per year. Mess fee..."
   │
   ├─ 3. EMBED
   │     └─ Turns each chunk into a list of numbers that represents its meaning
   │        → chunk_45 → [0.21, 0.88, -0.13, ...]
   │
   └─ 4. STORE                                          [vectorstore.py]
         └─ Saves to Chroma → chroma_db/ folder
```

---

## 3. Question flow (code level)

```
Frontend: POST /chat {"question": "How much are the hostel fees?", "user_id": "ravi"}
   │
   ├─ main.py: chat()
   │     └─ ask(agent, "How much are the hostel fees?", "chat1", "ravi")   [agent.py]
   │
   ├─ 🤖 The AI thinks:
   │     "I don't know ABC College's hostel fees. I need to check the handbook."
   │     └─ calls search_handbook("hostel fees")
   │
   ├─ 🔍 The search_handbook tool runs                       [handbook.py]
   │     └─ retriever.invoke("hostel fees")
   │           │
   │           ├─ "hostel fees" → numbers [0.20, 0.85, -0.10, ...]
   │           ├─ Searches Chroma for the closest numbers
   │           │     chunk_45 [0.21, 0.88, -0.13] ← very close! ✅
   │           │     (the words differ, "hostel" ≠ "accommodation", but the meaning matches)
   │           └─ returns the text of chunk_45
   │
   │     → "Accommodation charges: ₹50,000 per year. Mess fee is paid separately."
   │
   ├─ 🤖 The AI reads this text and writes the answer
   │     └─ "Hostel fees are ₹50,000 per year. The mess fee is paid separately."
   │
   ├─ ask() records:
   │     ├─ steps  = [search_handbook("hostel fees") → "Accommodation charges..."]
   │     └─ answer = "Hostel fees are ₹50,000 per year..."
   │
   └─ return 200 {
         "answer": "Hostel fees are ₹50,000 per year. The mess fee is paid separately.",
         "steps": [{"tool": "search_handbook", ...}]
      }
```

---

## 4. Big picture

```
📕 handbook.pdf
     │  (Part 1: once)
     ▼
🗄️ Chroma  ◄──────────────────────────┐
                                       │ search
🙋 Ravi: "How much are hostel fees?"   │
     ▼                                 │
🤖 AI: "I don't know, need to look" ──► 🔍 search_handbook tool
     ▲                                 │
     └──── "₹50,000 per year" ◄────────┘
     ▼
💬 "Hostel fees are ₹50,000 per year"
```
