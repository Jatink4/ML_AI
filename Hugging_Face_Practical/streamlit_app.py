# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM
import streamlit as st

tokenizer = AutoTokenizer.from_pretrained("CaptainJK/TinyLlama-chat")
model = AutoModelForCausalLM.from_pretrained("CaptainJK/TinyLlama-chat")

st.title("LoopKaka's Chatbot 🤖")

user_input = st.text_input("Ask Me:")

if user_input:
    messages = [
        {"role": "system", "content": "You are the LoopKaka AI Assistant"},
        {"role": "user", "content": user_input},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with st.spinner("Please wait..."):
        outputs = model.generate(**inputs, max_new_tokens=40)
        st.write(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))