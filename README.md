# 🧠 eugen-api  

A small but mighty API powering the **EUGEN** project — built to be useful, not mysterious.  
Straightforward, a little opinionated, and occasionally mildly amusing.  

---

## ⚡ Quickstart — The 4-Step Ritual

> If you can read, you can run it.  
> If you can’t, just copy the commands and hope for the best.

### 1. Pull the latest wisdom
```bash
git pull
```

### 2. Install the project tooling
```bash
mise install
```

### 3. Summon all Python dependencies
```bash
mise run install
```

### 4. Populate the Milvus database with your glorious product data
```bash
mise run ingest
```
*(This step ingests all notebook/product data from `data/notebooks.json` into Milvus.  
Without it, EUGEN will stare into the void and find nothing.)*

### 5. Awaken the local development beast
```bash
mise run dev
```

Then visit http://localhost:8000/docs
and witness your EUGEN API come to life.
---

## 🧩 What You’ll Get

- A **FastAPI** backend that doesn’t pretend to be complicated  
- A local **Milvus Lite** vector database, running quietly in the corner  
- Simple, honest endpoints like `/api/v1/notebooks`  
- `.env` configuration that actually works (most of the time)  

---

## ☕ Troubleshooting

- **“Something broke”** — Did you forget step 4? Don’t lie.  
- **Milvus errors** — Delete your `milvus.db` and try again.  
- **Import errors** — Run `mise run setup` again and pray.  

---

## 💬 Philosophy

EUGEN believes in **clarity over cleverness**.  
APIs should *just work*, like your favorite coffee machine —  
except this one won’t spill hot Java on your lap.

---

## 🧑‍💻 Contributing

1. Fork.  
2. Do something awesome.  
3. Open a PR and explain it like you would to your past self after two espressos.  

---

## 📜 License

MIT — because freedom is beautiful.

---

> “The best code is the one that makes you forget it’s code.”  
> — *Someone, probably in your commit history*
