# FREE_RULES.md

All code, workflows, and integrations in `social-automation` MUST strictly follow these rules:

1. **Zero Cost ($0)**
   - The entire system must cost $0. No paid APIs, no paid servers, and no paid subscriptions.
   - Runs 100% on GitHub Actions in a public repository.

2. **LLM (Script & Metadata Generation)**
   - **Primary:** Google Gemini free tier (`GEMINI_API_KEY`).
   - **Fallback:** Groq free tier (`GROQ_API_KEY`).

3. **Voiceover & Captions**
   - Use `edge-tts` (Python) for text-to-speech.
   - Use `edge-tts` word-level timestamps to generate synchronized captions.

4. **Images**
   - **Primary:** Pollinations.ai (no API key required).
   - **Fallback:** Hugging Face free inference.
   - **Forbidden:** No Pexels. Never generate real people's faces or likenesses.

5. **Video & Music**
   - Video rendering using `ffmpeg` and `MoviePy` only.
   - Background music must be CC0 (public domain) tracks stored locally in `/assets/music/`.

6. **Video Hosting for Buffer**
   - Host rendered video files as GitHub Release assets.
   - Automatically delete GitHub Releases (and their assets) older than 7 days to keep storage clean.

7. **Buffer Free Plan Limits & Quota Guard**
   - Buffer Free plan limits: max **10 queued posts per channel** and ~**3,000 API requests per month**.
   - Always check the channel's queue size before posting and **skip** if the queue is full (>= 10).
   - Hard stop at **2,500 API requests per month** tracked in `/state/`.

8. **Reliability, Caching & Fallbacks**
   - Implement caching to avoid redundant API calls.
   - Handle rate limits gracefully and use retries with exponential backoff.
   - If any free service fails, fall back to the designated free alternative and log the fallback event.

9. **Secrets & Security**
   - Secrets must ONLY be loaded from GitHub Secrets (`BUFFER_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`) or a local `.env` file.
   - `.env` MUST be listed in `.gitignore`.
   - Never hardcode or commit API keys or tokens anywhere in the codebase.

10. **Channel Scope**
    - Build and enable ONLY `youtube_news` (AI news Shorts from RSS feeds) and `facebook_reels` (Reels from a topic list).
    - Keep `tiktok_cartoon` as a disabled placeholder (`enabled: false`) in `config/channels.yaml` for future expansion.
