
import streamlit as st
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓"
)

st.title("🎓 AI Study Assistant")
st.write("Your personal AI-powered learning assistant")

# Load GPT-2 model
@st.cache_resource    #python decoder
def load_model():
    return pipeline(
        "text-generation",
        model="openai-community/gpt2"
    )

generator = load_model()   #created the generator object

# Select functionality
option = st.sidebar.selectbox(
    "Choose Functionality",
    [
        "Text Generation",
        "Educational Content",
        "Question Explanation"
    ]
)

# User input
if option == "Text Generation":

    st.subheader("AI Text Generator")

    prompt = st.text_area(
        "Enter your prompt:",
        "Artificial Intelligence is"
    )

    if st.button("Generate Text"):
        if prompt.strip():
            with st.spinner("Generating text..."):

                result = generator(
                    prompt,
                    max_new_tokens=80,
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=generator.tokenizer.eos_token_id
                )

                st.success("Generated Output")
                st.write(result[0]["generated_text"])

elif option == "Educational Content":

    st.subheader("Generate Educational Content")

    topic = st.text_input(
        "Enter topic:",
        "Machine Learning"
    )

    if st.button("Generate Content"):
        prompt = f"Explain {topic} in simple words:"

        result = generator(
            prompt,
            max_new_tokens=100,
            num_return_sequences=1,
            do_sample=True,
            temperature=0.7,
            pad_token_id=generator.tokenizer.eos_token_id
        )

        st.write(result[0]["generated_text"])

elif option == "Question Explanation":

    st.subheader("AI Question Assistant")

    question = st.text_area(
        "Enter your question:"
    )

    if st.button("Explain Question"):
        prompt = f"Question: {question}\nAnswer:"

        result = generator(
            prompt,
            max_new_tokens=100,
            num_return_sequences=1,
            do_sample=True,
            temperature=0.7,
            pad_token_id=generator.tokenizer.eos_token_id
        )

        st.write(result[0]["generated_text"])
