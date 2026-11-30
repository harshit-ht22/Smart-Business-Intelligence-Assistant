# Cloud Deployment Guide — SmartBI

This guide documents the production deployment of the **Smart Business Intelligence Assistant** using a 100% free, zero-cost cloud architecture:
- **Frontend**: Next.js 14 + TypeScript + Tailwind CSS + Recharts deployed to **Vercel Hobby** (`$0/month`).
- **Backend API**: FastAPI + Docker deployed to **Hugging Face Spaces (CPU Basic)** with 16 GB RAM, 2 vCPU, and 50 GB storage (`$0/month`).

---

## 1. System Architecture Overview

```mermaid
graph LR
    User["Faculty / User Browser"] -->|"HTTPS"| Vercel["Vercel Frontend (Next.js)"]
    Vercel -->|"REST API (JSON)"| HF["Hugging Face Space (FastAPI Docker)"]
    HF -->|"Read-Only Query"| DB[("SQLite Database (?mode=ro)")]
    HF -->|"LSTM Inference"| LSTM["Keras LSTM Forecasting"]
    HF -->|"Reconstruction"| CNN["Keras 1D-CNN Anomaly Detector"]
    HF -->|"Semantic Search"| RAG["ChromaDB + all-MiniLM-L6-v2"]
    HF -->|"Grounded Reasoning"| Gemini["Google Gemini API (Key Redacted)"]
```

---

## 2. Step 1: Deploy Backend to Hugging Face Spaces

1. Log in to [Hugging Face](https://huggingface.co/).
2. Click **New Space** ([huggingface.co/new-space](https://huggingface.co/new-space)).
3. Configure the Space:
   - **Space Name**: `smartbi-backend`
   - **License**: `mit` or `openrail`
   - **Space SDK**: **Docker** -> **Blank**
   - **Hardware**: **CPU Basic · 2 vCPU · 16 GB RAM** (Free `$0/mo`)
   - **Visibility**: **Public**
4. Clone your new Space repository locally or push the `backend/` directory:
   ```bash
   git clone https://huggingface.co/spaces/<your-username>/smartbi-backend
   ```
5. In your Space repository, ensure the Dockerfile and backend files are present.
6. In **Settings -> Variables and secrets**:
   - `GEMINI_API_KEY`: Your Google Gemini API Key (optional; deterministic fallback works without it).
   - `ALLOWED_ORIGINS`: `https://<your-vercel-app>.vercel.app` (or `*` during initial testing).
7. Once built, note your live Space URL (e.g., `https://<your-username>-smartbi-backend.hf.space`).

---

## 3. Step 2: Deploy Frontend to Vercel

1. Log in to [Vercel](https://vercel.com/) with GitHub.
2. Click **Add New...** -> **Project**.
3. Select your GitHub repository: `harshit-ht22/Smart-Business-Intelligence-Assistant`.
4. In the Project Configuration:
   - **Framework Preset**: `Next.js`
   - **Root Directory**: Click *Edit* and select **`frontend`**.
   - **Build Command**: `next build` (default).
   - **Output Directory**: `.next` (default).
5. Add Environment Variables:
   - `NEXT_PUBLIC_API_BASE_URL`: `https://<your-username>-smartbi-backend.hf.space` (your live Hugging Face Space URL).
6. Click **Deploy**.
7. In ~60 seconds, Vercel will provide your public HTTPS link (e.g., `https://smart-business-intelligence-assistant.vercel.app`).

---

## 4. Cold-Start & Inactivity Management

- **Hugging Face Spaces Free Tier**: Automatically pauses after 48 hours of inactivity.
- **Frontend Cold-Start Banner**: When an initial request takes ~20–45 seconds for container wake-up, the frontend displays an informative banner with an automatic retry mechanism without crashing or displaying fake numbers.
- **Daily Gemini Quota Protection**: A server-side token bucket limits free-tier Gemini API calls to prevent unintended rate limits or quota burnout.
