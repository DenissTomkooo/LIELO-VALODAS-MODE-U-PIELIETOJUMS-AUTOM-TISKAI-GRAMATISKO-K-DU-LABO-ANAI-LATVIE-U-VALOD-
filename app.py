import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import difflib

# ── Konfigurācija ─────────────────────────────────────────────────────────────
MODEL_ID      = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER_PATH  = "./llama3_latvian_gec_adapter"
INSTRUCTION   = "Izlabo gramatikas un ortogrāfijas kļūdas sniegtajā latviešu valodas tekstā, saglabājot teikuma jēgu."

# ── Modeļa ielāde (vienreiz pie startēšanas) ──────────────────────────────────
print("Ielādē modeli...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("Modelis gatavs!")

# ── Inferences funkcija ────────────────────────────────────────────────────────
def fix_text(input_text):
    if not input_text.strip():
        return "", "<p style='color:gray'>Lūdzu ievadiet tekstu.</p>"

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{INSTRUCTION}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{input_text.strip()}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    corrected = full_text.split("assistant")[-1].strip()

    # ── Diff: izcelt izmaiņas ─────────────────────────────────────────────────
    orig_words = input_text.split()
    corr_words = corrected.split()

    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)
    orig_html  = []
    corr_html  = []

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            for w in orig_words[i1:i2]:
                orig_html.append(w)
            for w in corr_words[j1:j2]:
                corr_html.append(w)
        elif op == "replace":
            for w in orig_words[i1:i2]:
                orig_html.append(f"<span style='background:rgba(220,50,50,0.35);border:1px solid rgba(220,50,50,0.5);border-radius:3px;padding:0 3px'>{w}</span>")
            for w in corr_words[j1:j2]:
                corr_html.append(f"<span style='background:rgba(50,200,80,0.3);border:1px solid rgba(50,200,80,0.5);border-radius:3px;padding:0 3px'><b>{w}</b></span>")
        elif op == "delete":
            for w in orig_words[i1:i2]:
                orig_html.append(f"<span style='background:rgba(220,50,50,0.35);border:1px solid rgba(220,50,50,0.5);border-radius:3px;padding:0 3px;text-decoration:line-through'>{w}</span>")
        elif op == "insert":
            for w in corr_words[j1:j2]:
                corr_html.append(f"<span style='background:rgba(50,200,80,0.3);border:1px solid rgba(50,200,80,0.5);border-radius:3px;padding:0 3px'><b>{w}</b></span>")

    diff_html = f"""
    <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;font-size:15px;line-height:1.8'>
      <div>
        <div style='font-weight:bold;margin-bottom:6px;color:#ff6b6b'>&#10007; Oriģināls</div>
        <div style='background:rgba(220,50,50,0.08);border:1px solid rgba(220,50,50,0.3);border-radius:8px;padding:12px;line-height:2'>
          {' '.join(orig_html)}
        </div>
      </div>
      <div>
        <div style='font-weight:bold;margin-bottom:6px;color:#51cf66'>&#10003; Izlabots</div>
        <div style='background:rgba(50,200,80,0.08);border:1px solid rgba(50,200,80,0.3);border-radius:8px;padding:12px;line-height:2'>
          {' '.join(corr_html)}
        </div>
      </div>
    </div>
    <div style='margin-top:10px;font-size:12px;color:#aaa'>
      <span style='background:rgba(220,50,50,0.4);padding:0 6px;border-radius:3px'>&#9632;</span> izmainīts/dzēsts &nbsp;
      <span style='background:rgba(50,200,80,0.4);padding:0 6px;border-radius:3px'>&#9632;</span> labojums
    </div>
    """

    return corrected, diff_html


# ── Piemēri ────────────────────────────────────────────────────────────────────
examples = [
    ["Latvijas galvaspilseta ir Riga."],
    ["Sodien ir loti skaists laiks arpa."],
    ["Saeimu priekssedetaja tiksies."],
    ["Universitate macas daudz studentu."],
    ["Programmaturas izstrade prasa precizitati un pacietibu."],
]

# ── Interfeiss ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="Latviešu GEC", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🇱🇻 Latviešu valodas gramatikas labotājs
    **Llama-3 8B + QLoRA** — bakalaura darba prototips
    *Ievadiet latviešu valodas tekstu ar kļūdām un nospiediet **Labot**.*
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_box = gr.Textbox(
                label="Teksts ar kļūdām",
                placeholder="Ierakstiet šeit...",
                lines=5,
            )
            btn = gr.Button("⚡ Labot", variant="primary", size="lg")
            gr.Examples(examples=examples, inputs=input_box, label="Piemēri")

        with gr.Column(scale=1):
            output_box = gr.Textbox(
                label="Izlabotais teksts",
                lines=5,
                interactive=False,
            )

    gr.Markdown("### Salīdzinājums")
    diff_box = gr.HTML()

    btn.click(
        fn=fix_text,
        inputs=input_box,
        outputs=[output_box, diff_box],
    )
    input_box.submit(
        fn=fix_text,
        inputs=input_box,
        outputs=[output_box, diff_box],
    )

if __name__ == "__main__":
    demo.launch(share=False)
