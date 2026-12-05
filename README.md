# social-automation

$0 automated video creation and posting to social channels via Buffer's Free API, running on GitHub Actions. See [FREE_RULES.md](FREE_RULES.md) for the strict zero-cost architecture rules.

---

## 1. How to Get Each Free Key

Add these as **GitHub Repository Secrets** (**Settings -> Secrets and variables -> Actions -> New repository secret**) or in a local `.env` file (copied from `.env.example`, never committed):

1. **`GEMINI_API_KEY` (Primary LLM, Free Tier)**
   - Go to Google AI Studio (`https://aistudio.google.com/apikey`), sign in with Google, and click **Create API key**.
2. **`GROQ_API_KEY` (Fallback LLM, Free Tier)**
   - Go to Groq Console (`https://console.groq.com/keys`), sign in, and click **Create API Key**.
3. **`BUFFER_TOKEN` (Social Scheduling, Free Plan)**
   - Sign up for a free Buffer account (`https://buffer.com`), connect your YouTube and Facebook channels (Buffer Free allows up to 3 channels and 10 queued posts per channel), then create an app / access token in Buffer's developer settings.
4. **`HF_TOKEN` (Optional Image Fallback, Free)**
   - Go to Hugging Face (`https://huggingface.co/settings/tokens`) and create a read-only token if you want authenticated fallback when Pollinations.ai is busy.
5. **`GITHUB_TOKEN`**
   - Automatically provided by GitHub Actions with `contents: write` permission (used to upload temporary Release video assets and commit `state/`).

---

## 2. Where to Find Each Buffer Channel ID

Once your YouTube and Facebook channels are connected in Buffer:

- **Option A (Browser URL):** Open Buffer (`https://publish.buffer.com`), click a connected channel in the left sidebar, and copy the alphanumeric ID in the URL (for example, `https://publish.buffer.com/channels/<PROFILE_ID>/...`).
- **Option B (Python one-liner):** With `BUFFER_TOKEN` in your `.env`, run:
  ```bash
  python -c "from core.buffer_client import BufferClient; print([(c['service'], c['id'], c.get('formatted_username')) for c in BufferClient().list_channels()])"
  ```
- Save the IDs as GitHub Secrets:
  - `BUFFER_YOUTUBE_PROFILE_ID`
  - `BUFFER_FACEBOOK_PROFILE_ID`

---

## 3. How to Switch `dry_run` Off

By default, both workflows run in **`dry_run: true`** mode so your first runs build videos without posting to Buffer.

- **For a single manual run:** Open the **Actions** tab -> select **YouTube News Shorts** or **Facebook Reels** -> click **Run workflow** -> uncheck **dry_run**.
- **For scheduled (cron) runs:** Go to **Settings -> Secrets and variables -> Actions -> Variables** tab -> click **New repository variable** -> set Name = `DRY_RUN` and Value = `false`.

---

## 4. How to Read the GitHub Actions Logs

1. Open your repository on GitHub and click the **Actions** tab.
2. Select **YouTube News Shorts** or **Facebook Reels** in the left sidebar, then click the latest workflow run.
3. Click the job (**run-youtube-news** or **run-facebook-reels**) to expand each step:
   - **`Run ... pipeline`**: Shows newly detected RSS items or topics, any LLM/image fallbacks, generated video paths, or `"No new RSS items found."` / `"No new topics found"` when exiting early.
   - **`Commit updated state`**: Confirms whether `state/` was updated and pushed, or skipped when nothing changed.
4. If a story matched the safety blocklist, check `state/review_queue.json` in the repository.

---

## Channels

### YouTube News Shorts (`channels/youtube_news`)
Polls established English RSS feeds in `config/news_sources.yaml` (Reuters, AP, BBC, Al Jazeera English, DW, France 24, CNN, NPR, The Guardian, Dawn, Geo News), requires **at least 2 independent outlets** to confirm a story before posting, routes graphic/sensitive stories or post-publish updates to `state/review_queue.json`, and builds 30–45s `1080x1920` Shorts with flat illustrative/map visuals and YouTube's synthetic-content disclosure.

- **Best posting hours (UTC) for US / UK / Gulf audiences** (configured in `config/channels.yaml` under `best_posting_hours_utc`):
  - `07:00 UTC` (Gulf late morning / UK morning)
  - `12:00 UTC` (UK midday / US East morning)
  - `15:00 UTC` (Gulf evening / US East late morning)
  - `18:00 UTC` (UK evening / US East afternoon)
  - `21:00 UTC` (US East evening / US West afternoon)
- Add more established English RSS feeds by editing `config/news_sources.yaml`.
- Local dry run:
  ```bash
  python -m channels.youtube_news.run --dry-run
  ```

### Facebook Reels (`channels/facebook_reels`)
Reads one topic per line from `inputs/facebook_topics.txt`, tracks processed topics in `state/facebook_reels.json`, and builds `1080x1920` Reels with a 3-second hook, one clear idea, a call to action, and a conversational caption.

- Add topics to `inputs/facebook_topics.txt` (lines starting with `#` are ignored).
- Local dry run:
  ```bash
  python -m channels.facebook_reels.run --dry-run
  ```
