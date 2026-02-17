import gradio as gr
from RAG.chat import generate_answer


# -------------------------
# CHAT FUNCTION
# -------------------------

def chat_fn(message, history):
    # Gradio may pass message as str or message-like object
    text = message if isinstance(message, str) else getattr(message, "content", str(message))
    if not (text and text.strip()):
        return "Please enter a question."
    return generate_answer(text.strip())


# -------------------------
# GRADIO UI
# -------------------------

with gr.Blocks(title="E-Commerce RAG Chatbot") as demo:
    gr.Markdown("# 🛒 Enterprise RAG E-Commerce Chatbot")
    gr.Markdown("Ask product, review, FAQ, or policy related questions.")

    chatbot = gr.ChatInterface(fn=chat_fn)

# -------------------------
# RUN APP
# -------------------------

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
