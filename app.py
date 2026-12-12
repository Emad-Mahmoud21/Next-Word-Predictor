import streamlit as st
import numpy as np
import pickle
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered",
    initial_sidebar_state="expanded",
)

MAX_SEQUENCE_LEN = 251  # from training notebook (max_sequence_len)
MODEL_PATH = "Next_Word_GRU.keras"
TOKENIZER_PATH = "tokenizer.pkl"

# ----------------------------------------------------------------------------
# Styling — keeps everything spaced out cleanly, nothing overlapping
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 780px;
        }
        .app-subtitle {
            color: #6b7280;
            font-size: 1rem;
            margin-top: -0.6rem;
            margin-bottom: 1.5rem;
        }
        .result-box {
            background-color: #0f172a;
            color: #f8fafc;
            padding: 1.2rem 1.4rem;
            border-radius: 12px;
            font-size: 1.15rem;
            line-height: 1.9;
            word-wrap: break-word;
            white-space: pre-wrap;
            margin-top: 0.5rem;
            margin-bottom: 1.2rem;
        }
        .seed-word { color: #94a3b8; }
        .new-word {
            color: #38bdf8;
            font-weight: 600;
        }
        .prob-row {
            display: flex;
            justify-content: space-between;
            padding: 0.35rem 0;
            border-bottom: 1px solid #e5e7eb;
            font-size: 0.95rem;
        }
        .stButton>button {
            width: 100%;
            border-radius: 8px;
            height: 2.8rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load model + tokenizer (cached so it only loads once)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_next_words(seed_text, n_words, model, tokenizer, temperature=1.0):
    """Generate n_words one at a time, returning the list of new words
    and the probability distribution for the very first prediction."""
    text = seed_text
    generated = []
    first_probs = None

    for step in range(n_words):
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = pad_sequences(
            [token_list], maxlen=MAX_SEQUENCE_LEN - 1, padding="pre"
        )
        pred = model.predict(token_list, verbose=0)[0]

        if temperature != 1.0:
            pred = np.log(pred + 1e-9) / temperature
            pred = np.exp(pred) / np.sum(np.exp(pred))

        if step == 0:
            first_probs = pred.copy()

        idx = np.argmax(pred)
        next_word = tokenizer.index_word.get(idx, "")
        if not next_word:
            break
        generated.append(next_word)
        text += " " + next_word

    return generated, first_probs


def top_k_words(probs, tokenizer, k=5):
    top_idx = np.argsort(probs)[::-1][:k]
    return [(tokenizer.index_word.get(i, "?"), float(probs[i])) for i in top_idx]


# ----------------------------------------------------------------------------
# Sidebar — controls
# ----------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")
n_words = st.sidebar.slider("Words to generate", min_value=1, max_value=15, value=3)
temperature = st.sidebar.slider(
    "Creativity (temperature)",
    min_value=0.5,
    max_value=1.5,
    value=1.0,
    step=0.1,
    help="Lower = more predictable, Higher = more random",
)
show_probs = st.sidebar.checkbox("Show top-5 predictions for the next word", value=True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Model: GRU trained on *The Adventures of Sherlock Holmes* "
    "(Project Gutenberg text)."
)

# ----------------------------------------------------------------------------
# Main content
# ----------------------------------------------------------------------------
st.title("🔮 Next Word Predictor")
st.markdown(
    '<div class="app-subtitle">Type the start of a sentence and let the GRU '
    "model continue it, Sherlock Holmes style.</div>",
    unsafe_allow_html=True,
)

# Load model with a spinner + friendly error if files are missing
try:
    model, tokenizer = load_assets()
    model_ready = True
except Exception as e:
    model_ready = False
    st.error(
        "⚠️ Couldn't load the model.\n\n"
        f"Make sure **{MODEL_PATH}** and **{TOKENIZER_PATH}** are in the "
        "same folder as this app.\n\n"
        f"Details: {e}"
    )

examples = [
    "sherlock holmes was",
    "the mystery of the",
    "i said to watson",
    "it was a dark and",
]

seed_text = st.text_input(
    "Start of your sentence",
    value="sherlock holmes was",
    placeholder="e.g. it was a dark and",
)

cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        seed_text = ex
        st.session_state["seed_override"] = ex

if "seed_override" in st.session_state:
    seed_text = st.session_state["seed_override"]

generate = st.button("✨ Generate", type="primary", disabled=not model_ready)

if generate:
    if not seed_text.strip():
        st.warning("Please type something first.")
    else:
        with st.spinner("Thinking like Sherlock..."):
            time.sleep(0.2)
            new_words, first_probs = predict_next_words(
                seed_text.strip(), n_words, model, tokenizer, temperature
            )

        if not new_words:
            st.warning("The model couldn't generate a word for that input — try a different phrase.")
        else:
            seed_html = " ".join(
                f'<span class="seed-word">{w}</span>' for w in seed_text.strip().split()
            )
            new_html = " ".join(
                f'<span class="new-word">{w}</span>' for w in new_words
            )
            st.markdown(
                f'<div class="result-box">{seed_html} {new_html}</div>',
                unsafe_allow_html=True,
            )

            if show_probs and first_probs is not None:
                st.markdown("**Top 5 candidates for the very next word:**")
                for word, prob in top_k_words(first_probs, tokenizer, k=5):
                    st.markdown(
                        f'<div class="prob-row"><span>{word}</span>'
                        f'<span>{prob*100:.1f}%</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(prob, 0.0), 1.0))

st.markdown("---")
st.caption(
    "Built with Streamlit • GRU (Embedding → GRU → Dropout → Dense/Softmax) • "
    f"vocab-based tokenizer • max sequence length {MAX_SEQUENCE_LEN}"
)
