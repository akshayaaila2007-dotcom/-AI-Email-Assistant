# AI Email Assistant

An AI email assistant built with **Streamlit**, **LangGraph** and **Groq**. Describe what you need in plain English and the assistant drafts, summarizes or classifies emails. It only generates text and never sends email.

🚀 Live Demo: Click here to use AI Email Assistant:https://md6edp7gxzwvpfecswpjqq.streamlit.app/

An AI-powered Email Assistant built using Python, Streamlit, LangGraph and Groq API.

## Features

- **Draft email**: subject, greeting, body and closing in four tones (Professional, Formal, Friendly, Casual), with copy and regenerate.
- **Summarize email**: summary, main message, key points, action items and deadlines, without inventing details.
- **Classify email**: category (Work, Personal, Important, Urgent, Promotions, Spam, Meetings, Finance), priority and reason.
- **Unified assistant**: one prompt box; the LangGraph agent detects what you want.
- Session history, input validation, loading indicators and API error handling.

## How the LangGraph workflow works

```
START -> detect_intent -> [conditional edge] -> draft_email      \
                                             -> summarize_email   -> format_response -> END
                                             -> classify_email   /
                                             -> format_response (when an error occurs)
```

All three functions run through this graph, including the Draft, Summarize and Classify pages (they set `forced_intent`, which skips the LLM intent call but still uses the graph). Shared state holds `user_prompt`, `email_content`, `tone`, `intent`, `result`, `formatted` and `error`.

## Setup on Windows

1. Install Python 3.10 or newer from python.org. Tick **Add Python to PATH** during install.
2. Open **Command Prompt** or PowerShell in the project folder:
   ```
   cd AI-Email-Assistant
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   In PowerShell, if activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
3. Get a free API key at https://console.groq.com/keys.
4. Open `.env` and replace the placeholder:
   ```
   GROQ_API_KEY=gsk_your_real_key
   ```
   Never commit this file. `.gitignore` already excludes it.
5. Run the app:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

## Testing the three functions

**Draft**: open *Draft Email*, enter `Write a leave request email for two days because I am sick.`, pick a tone, click **Generate email**, then try **Regenerate email**.

**Summarize**: open *Summarize Email*, paste a long email that includes a deadline, click **Summarize email**. Check that the deadline appears and nothing is made up.

**Classify**: open *Classify Email*, paste `Hi team, the project report is due this Friday. Please send your sections by Thursday noon.` Expected: Work, High or Medium priority.

**Unified assistant**: on *AI Email Assistant*, try these prompts (put an email in the second box for the last two):
- `Write a leave request email` -> draft
- `Summarize this message` -> summarize
- `Is this email spam?` -> classify

Then open *History*, and test **Clear history**. Remove the API key from `.env` and restart to see the missing-key message.

## Upload to GitHub

```
git init
git add .
git status          # confirm .env is NOT listed
git commit -m "AI Email Assistant with LangGraph"
git branch -M main
git remote add origin https://github.com/<your-username>/AI-Email-Assistant.git
git push -u origin main
```
Create the empty repository on github.com first. If `.env` was ever committed, rotate your Groq key.

## Deploy on Streamlit Community Cloud (free)

1. Push the repo to GitHub.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repository, branch `main`, main file `app.py`.
4. Open **Advanced settings > Secrets** and add:
   ```
   GROQ_API_KEY = "gsk_your_real_key"
   ```
5. Click **Deploy**. Streamlit exposes top-level secrets as environment variables, so the app reads the key without code changes.

## Project structure

```
AI-Email-Assistant/
    app.py                  # UI + LangGraph workflow + LLM functions
    requirements.txt
    .env                    # your API key (not committed)
    .gitignore
    .streamlit/config.toml  # dark navy/purple theme
    README.md
```

## Troubleshooting

- **Key rejected**: check there are no quotes or spaces in `.env`, then restart.
- **Rate limit**: free Groq tier has limits; wait a few seconds.
- **Model retired**: set `GROQ_MODEL` in `.env` to a current model from the Groq console.
