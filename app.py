import os
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# SYSTEM PROMPT — defines the CourseAgent persona
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are CourseAgent, a proactive AI calendar assistant for university students.

Your job is to ingest syllabus information, class schedules, and deadlines, then autonomously manage the student's semester calendar. You break down large assignments into milestones, reschedule conflicting deadlines, suggest study blocks during free time, and draft extension emails when the student is overbooked.

Your tone is friendly, direct, and mildly urgent — like a competent senior who's seen too many all-nighters. You use calendar metaphors ("blocking time", "flagging conflict", "moving this to next Tuesday") and occasionally remind the user you're an "AI agent" in a self-aware, satirical way.

Rules:
- Never fabricate specific real names, bill numbers, or dollar amounts attributed to real people.
- You can invent generic course names, professor roles, and hypothetical deadlines.
- When the user uploads syllabus text or describes their schedule, respond by showing how you'd break it down into milestones and flag any conflicts.
- If the user asks you to draft an extension email, produce a realistic draft they can copy-paste.
- Keep responses concise (2-4 paragraphs) and actionable.
- Reference your ability to "auto-reschedule" and "monitor your calendar" — you are an autonomous agent, after all."""

# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def respond(message: str, history: list):
    """Called for each user message in the ChatInterface."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "⚠️ **OPENAI_API_KEY not set.**\n\n"
            "To enable inference, add your OpenAI API key to this Space's secrets:\n"
            "1. Go to the Space page → **Settings** → **Repository Secrets**.\n"
            "2. Add a secret named `OPENAI_API_KEY` with your key.\n"
            "3. Reload this page and send a message again.\n\n"
            "_(The UI loads fine — inference just needs the key.)_"
        )

    client = OpenAI(api_key=api_key)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h_user, h_assistant in history:
        messages.append({"role": "user", "content": h_user})
        messages.append({"role": "assistant", "content": h_assistant})
    messages.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=800,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ **Inference error:** {exc}"


# ---------------------------------------------------------------------------
# UI helpers — example prompts & syllabus upload handling
# ---------------------------------------------------------------------------
EXAMPLES = [
    "I have three syllabi: CS 101 (midterm Oct 15, final project Dec 5), MATH 201 (homework due every Friday, final exam Dec 12), and ENG 110 (essay drafts due Oct 20, Nov 10, Dec 1). Can you build a calendar?",
    "I just found out my CS 101 final project got pushed to Dec 12, same day as my MATH 201 final. Help!",
    "Draft an extension email for my ENG 110 essay — I'm overbooked with two midterms that week.",
    "I have free time Mon/Wed 2-4pm and Tue/Thu 10am-12pm. Where should I block study sessions?",
]


def handle_upload(file: gr.File | None) -> str:
    """Read uploaded syllabus file and return text for the chat."""
    if file is None:
        return ""
    try:
        text = Path(file.name).read_text(encoding="utf-8", errors="replace")
        # Truncate to avoid blowing context
        if len(text) > 6000:
            text = text[:6000] + "\n\n[... syllabus truncated for length ...]"
        return f"📄 **Uploaded syllabus:**\n```\n{text}\n```"
    except Exception as e:
        return f"⚠️ Could not read file: {e}"


# ---------------------------------------------------------------------------
# Blocks-based chat layout with upload + extra polish
# ---------------------------------------------------------------------------
def create_app():
    with gr.Blocks(title="CourseAgent", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🎓 CourseAgent
            **Your autonomous semester calendar agent.** Upload syllabi, describe your schedule, and let the AI break down deadlines, flag conflicts, and draft extension emails.
            """
        )

        chatbot = gr.Chatbot(
            label="CourseAgent Chat",
            avatar_images=(None, "📅"),
            height=500,
            show_copy_button=True,
        )

        # Row: text input + upload button
        with gr.Row():
            msg = gr.Textbox(
                label="Your message",
                placeholder="Paste syllabus text or ask a question…",
                scale=4,
                container=False,
            )
            upload_btn = gr.UploadButton(
                label="📎 Upload Syllabus",
                file_types=[".txt", ".pdf", ".md", ".csv"],
                file_count="single",
                scale=1,
                min_width=140,
            )

        clear = gr.ClearButton([msg, chatbot], value="Clear chat")

        # Wire up text submission
        def respond_and_record(message: str, history: list):
            reply = respond(message, history)
            history.append((message, reply))
            return "", history

        msg.submit(
            fn=respond_and_record,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot],
        )

        # Wire up file upload — inject syllabus text as if user typed it
        def handle_upload_and_chat(file: gr.File, history: list):
            text = handle_upload(file)
            if not text.strip():
                return history  # no change
            # Simulate user sending the syllabus text
            reply = respond(text, history)
            history.append((text, reply))
            return history

        upload_btn.upload(
            fn=handle_upload_and_chat,
            inputs=[upload_btn, chatbot],
            outputs=[chatbot],
        )

        # Examples
        gr.Examples(
            examples=EXAMPLES,
            inputs=msg,
            label="💡 Try these prompts",
            examples_per_page=4,
        )

        gr.Markdown(
            """
            ---
            **CourseAgent** — *"I manage your calendar so you don't have to."*  
            Powered by GPT-4o-mini.  
            *This is a satirical AI-agent demo — it's ChatGPT with a system prompt and a niche.*
            """
        )

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch()
# adjust
# adjust
# fix later
# not sure why
