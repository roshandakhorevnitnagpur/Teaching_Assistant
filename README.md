## 📖 What is NURON?

**NURON** is an AI-powered teaching assistant trained on the actual lecture recordings of **Saugata Sir** (ML Professor). It answers Machine Learning questions in his unique **Hinglish** style — the same way he teaches in class — making it a 24×7 digital twin of the professor for students who miss lectures or need doubt clarification.

> *"Ab dekho students — backpropagation mein chain rule use hota hai. Loss ko minimize karna hai, samjhe?"*
> — Teaching_Assistant responding like Sir

## ✨ Key Features

- 🎙️ **Lecture Transcription** — OpenAI Whisper with custom Hinglish prompting and anti-hallucination logic
- 🧬 **Custom BPE Tokenizer** — Byte-level tokenizer trained from scratch on Hinglish ML corpus (8,000 vocab)
- 🏗️ **GPT-2 Style Transformer** — Decoder-only architecture built from scratch (1.82M parameters)
- 🔧 **QLoRA Fine-tuning** — LLaMA-3.2-1B fine-tuned with Unsloth + bitsandbytes on T4 GPU
- 🔊 **Voice Output** — Kokoro TTS integration with animated Siri-style orb UI
- 🌐 **Gradio Web UI** — Clean chat interface deployed via Gradio
- 🤗 **HuggingFace Hub** — Model publicly available at `roshandakhore2003/saugata-sir-bot-1b`


## 🏛️ Architecture Overview

```
📁 NURON Pipeline
│
├── 🎙️  STEP 1 — Audio Collection
│         Saugata Sir's lecture recordings (.mp3 / .m4a)
│
├── 📝  STEP 2 — Whisper Transcription
│         OpenAI Whisper Medium | Hinglish anti-hallucination prompt
│         Chunk-based processing | Duplicate removal | Loop detection
│
├── 📚  STEP 3 — Knowledge Corpus
│         156 Wikipedia articles (ML topics)
│         ArXiv research papers (680+ abstracts)
│         Textbooks + Sir's notes/slides/assignments
│         Weighted: Professor data ×5 | World knowledge ×2
│
├── 🔤  STEP 4 — Custom BPE Tokenizer (from scratch)
│         Byte-level BPE | Vocab: 8,000 | Sennrich et al. 2016
│         Special tokens: <PAD> <UNK> <BOS> <EOS> <SEP>
│
├── 🧠  STEP 5 — Transformer Architecture (from scratch)
│         Decoder-only | 4 layers | d_model=128 | 4 attention heads
│         GELU activation | Pre-LayerNorm | Weight tying
│         Causal masking | Sinusoidal positional encoding
│
├── 🏋️  STEP 6 — Pre-training
│         10 epochs | Cosine LR + warmup | Mixed precision
│         Context window: 256 tokens | Batch size: 32
│
└── 🎯  STEP 7 — Fine-tuning
          Custom QA: SEQ_LEN=640 | Answer-only loss masking
          Unsloth + QLoRA: r=16 | LLaMA-3.2-1B | 5 epochs
          Context window: 1024 tokens | Effective batch: 16
```

## 🧩 Model Specifications

| Component | Detail |
|---|---|
| **Scratch Transformer** | GPT-2 style, decoder-only |
| **Parameters** | 1.82M trainable |
| **d_model** | 128 dimensions |
| **Attention Heads** | 4 heads (32 dim/head) |
| **Decoder Layers** | 4 blocks |
| **Feed-Forward** | 512 units (GELU activation) |
| **Vocabulary** | 8,000 tokens (Byte-BPE) |
| **Context Window** | 256 → 640 → 1024 tokens |
| **Fine-tune Base** | LLaMA-3.2-1B-Instruct |
| **Fine-tune Method** | QLoRA (r=16, α=32) |
| **Optimizer** | AdamW 8-bit |
| **Key References** | Vaswani 2017 · GPT-2 2019 · Sennrich 2016 |

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Teaching_Assistant.git
cd Teaching_Assistant

# Install dependencies
pip install torch transformers unsloth peft bitsandbytes
pip install openai-whisper gradio kokoro pydub pdfplumber
pip install datasets trl accelerate sentencepiece
```


## 🚀 Quick Start

### Run the Chatbot UI
```python
# Launch Gradio interface
python app.py
```

### Load from HuggingFace
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "roshandakhore2003/saugata-sir-bot-1b"
)
tokenizer = AutoTokenizer.from_pretrained(
    "roshandakhore2003/saugata-sir-bot-1b"
)

inputs = tokenizer("Backpropagation kya hota hai?", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

### Run the Full Pipeline (Colab)
Open `Teaching_Assistant.ipynb` in Google Colab with a T4 GPU and run cells sequentially.

---

## 📂 Project Structure

```
nuron/
│
├── SAUGATA_SIR_MODEL_2026.ipynb   # Main notebook — full pipeline
├── app.py                          # Gradio UI launcher
├── tokenizer/
│   ├── vocab.json                  # BPE vocabulary (8,000 tokens)
│   ├── merges.json                 # BPE merge rules
│   └── tokenizer_config.json       # Tokenizer config
├── model/
│   ├── best_model.pt               # Pre-trained scratch model
│   └── finetuned_adapter/          # QLoRA adapter weights
├── data/
│   ├── corpus.txt                  # Full training corpus
│   ├── transcripts/                # Whisper transcriptions
│   └── qa_pairs.json               # Generated QA pairs
└── README.md
```


## 🧪 Evaluation Metrics

NURON is a generative language model. Metrics used:

| Metric | Description | Status |
|---|---|---|
| **Perplexity** | `exp(cross_entropy_loss)` — lower is better | ✅ Tracked during training |
| **Train Loss** | Cross-entropy on next token prediction | ✅ Logged every 10 steps |
| **Val Loss** | Held-out 5% validation split | ✅ Monitored for overfitting |
| **ROUGE-L** | Answer quality vs reference answers | 🔄 Planned |
| **BERTScore** | Semantic similarity of responses | 🔄 Planned |
| **Human Eval** | Does it sound like Sir? | ✅ Qualitative testing done |

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| **Deep Learning** | PyTorch 2.0+ |
| **Transcription** | OpenAI Whisper (Medium) |
| **Fine-tuning** | Unsloth, QLoRA, PEFT |
| **Quantization** | bitsandbytes (4-bit NF4) |
| **Training Loop** | HuggingFace TRL (SFTTrainer) |
| **UI** | Gradio |
| **Text-to-Speech** | Kokoro TTS |
| **Model Hosting** | HuggingFace Hub |
| **Environment** | Google Colab (T4 GPU) |

---

## 🔭 Future Scope

- [ ] **RAG Integration** — Retrieve from Sir's slides before answering
- [ ] **CosyVoice2 / Qwen3-TTS** — Clone Sir's actual voice
- [ ] **Mobile App** — Android/iOS student app
- [ ] **ROUGE / BERTScore** — Formal evaluation pipeline
- [ ] **Multi-professor support** — Extend to other faculty
- [ ] **Real-time lecture Q&A** — Live session integration


## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 📚 References

- Vaswani et al. (2017) — *Attention Is All You Need*
- Radford et al. (2019) — *Language Models are Unsupervised Multitask Learners (GPT-2)*
- Sennrich et al. (2016) — *Neural Machine Translation of Rare Words with Subword Units (BPE)*
- Hendrycks & Gimpel (2016) — *Gaussian Error Linear Units (GELU)*
- Hu et al. (2021) — *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers et al. (2023) — *QLoRA: Efficient Finetuning of Quantized LLMs*
- Press & Wolf (2017) — *Using the Output Embedding to Improve Language Models*

---

<div align="center">

**⭐ Star this repo if Teaching_Assistant helped you understand ML the way Sir teaches it!**

*"Samjhe? Theek hai — ab aage badhte hain."*  🎓

</div>
