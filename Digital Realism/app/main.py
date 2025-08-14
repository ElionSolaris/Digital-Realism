import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import torch
import os

# ===== НАСТРОЙКИ =====
LOCAL_MODEL_PATH = "Здесь вставляйте путь к модели"
HF_MODEL_ID = "Qwen/Qwen1.5-0.5B-Chat" #моя модель

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPTER_PATHS = [
    os.path.join(BASE_DIR, "..", "models", "digital_realism-lora"),
    os.path.join(BASE_DIR, "models", "digital_realism-lora"),
]
LORA_ADAPTER_PATH = next((p for p in ADAPTER_PATHS if os.path.isdir(os.path.normpath(p))), None)

# ===== ЗАГРУЗКА МОДЕЛИ =====
@st.cache_resource
def load_model():
    model_src = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else HF_MODEL_ID

    tokenizer = AutoTokenizer.from_pretrained(model_src, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_src,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    if LORA_ADAPTER_PATH:
        model = PeftModel.from_pretrained(model, LORA_ADAPTER_PATH)
    else:
        print("⚠️ LoRA adapter not found. Running base model only.")

    pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        temperature=0.9,
        repetition_penalty=1.1,
        return_full_text=False,
    )
    return pipe, tokenizer

# ===== UI =====
st.set_page_config(page_title="Диалог с Элионом", page_icon="📜", layout="centered")
st.title("📜 Диалог с Элионом")
st.write("Виртуальная симуляция")

if "messages" not in st.session_state:
    st.session_state.messages = []

pipe, tokenizer = load_model()

user_input = st.text_input("Ваш вопрос Элиону:", "")

if st.button("Задать вопрос") and user_input.strip():
    # Формируем запрос в том же виде, что в train.py
    prompt = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    st.session_state.messages.append(("Вы", user_input))

    out = pipe(prompt, do_sample=True)
    response = out[0]["generated_text"].strip()

    # Убираем лишние теги и префиксы из ответа
    response = response.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
    if response.lower().startswith("assistant:"):
        response = response[len("assistant:"):].strip()

    st.session_state.messages.append(("Элион", response))

for role, msg in st.session_state.messages:
    st.write(f"**{role}:** {msg}")
