import os
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Regulatory assistant", page_icon="⚖️")
st.title("Regulatory assistant")
st.caption("Experimental Qwen2.5 model · continued pretraining + QLoRA adapter B")
st.warning("This model can invent facts and citations. Verify answers against the original regulations.")

root = Path(os.environ.get("ASSIGNMENT_MODEL_DIR", Path(__file__).parent / "model"))
checkpoint = root / "checkpoints" / "cpt_final"
adapter = root / "adapters" / "adapter_b"

@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(checkpoint_path, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.eos_token = "<|im_end|>"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(checkpoint_path, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, adapter_path).eval()
    return tokenizer, model, device

if not (checkpoint / "model.safetensors").is_file() or not (adapter / "adapter_model.safetensors").is_file():
    st.info("The trained model files are not available on this machine yet. Set ASSIGNMENT_MODEL_DIR to the Assignment_1A_Rerun folder after it has synced from Drive.")
    st.stop()

try:
    tokenizer, model, device = load_model(str(checkpoint), str(adapter))
except Exception as exc:
    st.error(f"Could not load the checkpoint and adapter: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.button("Clear conversation"):
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
if prompt := st.chat_input("Ask a question about banking or financial regulation"):
    import torch
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            messages = [{"role": "system", "content": "You are a regulatory compliance assistant for Indian banking, insurance and capital markets. Answer precisely and cite the regulation."}] + st.session_state.messages[-8:]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.1, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            response = tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            st.markdown(response or "No response was generated.")
    st.session_state.messages.append({"role": "assistant", "content": response})
