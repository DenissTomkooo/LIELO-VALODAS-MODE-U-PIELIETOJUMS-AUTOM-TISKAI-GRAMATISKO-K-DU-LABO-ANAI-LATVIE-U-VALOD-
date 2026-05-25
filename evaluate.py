import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import json
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction, corpus_bleu
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Konfigurācija ─────────────────────────────────────────────────────────────
MODEL_ID     = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER_PATH = "./llama3_latvian_gec_adapter"
INSTRUCTION  = "Izlabo gramatikas un ortogrāfijas kļūdas sniegtajā latviešu valodas tekstā, saglabājot teikuma jēgu."

# ── Testa datu kopa (input ar kļūdām → pareizs output) ────────────────────────
TEST_PAIRS = [
    # Diakritika
    ("Latvijas galvaspilseta ir Riga.",
     "Latvijas galvaspilsēta ir Rīga."),
    ("Sodien ir loti skaists laiks arpa.",
     "Šodien ir ļoti skaists laiks ārā."),
    ("Universitate macas daudz studentu.",
     "Universitātē mācās daudz studentu."),
    ("Programmaturas izstrade prasa precizitati un pacietibu.",
     "Programmatūras izstrāde prasa precizitāti un pacietību."),
    ("Saeimu priekssedetaja tiksies ar delegaciju.",
     "Saeimas priekšsēdētāja tiksies ar delegāciju."),
    ("Zinatnieki peta jaunas metodes slimbu arstesanai.",
     "Zinātnieki pēta jaunas metodes slimību ārstēšanai."),
    ("Ekonomikas attistiba pagajusaja gada bija strauja.",
     "Ekonomikas attīstība pagājušajā gadā bija strauja."),
    ("Datoru tehnologijas mainijusas musu ikdienas dzivi.",
     "Datoru tehnoloģijas mainījušas mūsu ikdienas dzīvi."),
    ("Kulturas pasakumi piesaista daudz apmekletaju.",
     "Kultūras pasākumi piesaista daudz apmeklētāju."),
    ("Vakcinacija palīdz noverst daudzu slimbu izplatību.",
     "Vakcinācija palīdz novērst daudzu slimību izplatību."),

    # Galotnes
    ("Sporta nodarbibas uzlabo veselibu un pasisajutu.",
     "Sporta nodarbošanās uzlabo veselību un pašsajūtu."),
    ("Mans draugs ir loti foršs cilveks.",
     "Mans draugs ir ļoti foršs cilvēks."),
    ("Šodien esmu loti noguris no darba.",
     "Šodien esmu ļoti noguris no darba."),
    ("Mans brotis spele gitaru loti labi.",
     "Mans brālis spēlē ģitāru ļoti labi."),
    ("Ģimenes briivdienas tika pavaditas pie juras.",
     "Ģimenes brīvdienas tika pavadītas pie jūras."),

    # Kombinētās kļūdas
    ("Latvijas daba ir dazada, to veido mezi, upes un jura.",
     "Latvijas daba ir dažāda, to veido meži, upes un jūra."),
    ("Jaunā autmagistrāle samazinas cela pavadito laiku.",
     "Jaunā automaģistrāle samazinās ceļā pavadīto laiku."),
    ("Klimata parmainas rada nopietnas sekas visai planetai.",
     "Klimata pārmaiņas rada nopietnas sekas visai planētai."),
    ("Atjaunojama energija klust arvien pieejamaka un letaka.",
     "Atjaunojamā enerģija kļūst arvien pieejamāka un lētāka."),
    ("Studentu stipendija tika pieskirta labakajiem.",
     "Studentu stipendija tika piešķirta labākajiem."),

    # Neformālie teikumi
    ("Šorit autobuss atkal nokavējas par desmit minutem.",
     "Šorīt autobuss atkal nokavējās par desmit minūtēm."),
    ("Mans telefons atkal izladejies visliktakaja bridi.",
     "Mans telefons atkal izlādējies vissliktākajā brīdī."),
    ("Vakars bija lielisks, speletam galda speles.",
     "Vakars bija lielisks, spēlējām galda spēles."),
    ("Esmu nervozs pirms ritdienas eksamena.",
     "Esmu nervozs pirms rītdienas eksāmena."),
    ("Nakamnedel brauksu uz Rigu pie vecakiem.",
     "Nākamnedēļ braukšu uz Rīgu pie vecākiem."),
]

# ── Modeļa ielāde ─────────────────────────────────────────────────────────────
print("Ielādē modeli...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto"
)
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("Modelis gatavs!\n")

# ── Inferences funkcija ────────────────────────────────────────────────────────
def fix_text(input_text):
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
            max_new_tokens=128,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full_text.split("assistant")[-1].strip()

# ── F1 aprēķins (vārdu līmenī) ────────────────────────────────────────────────
def compute_f1(source, hypothesis, reference):
    src_words   = source.lower().split()
    hyp_words   = hypothesis.lower().split()
    ref_words   = reference.lower().split()

    # Vajadzīgās labojumi (source → reference)
    needed = set()
    for i, (s, r) in enumerate(zip(src_words, ref_words)):
        if s != r:
            needed.add((i, r))
    for i in range(len(src_words), len(ref_words)):
        needed.add((i, ref_words[i]))

    # Modelis veica labojumus (source → hypothesis)
    made = set()
    for i, (s, h) in enumerate(zip(src_words, hyp_words)):
        if s != h:
            made.add((i, h))
    for i in range(len(src_words), len(hyp_words)):
        made.add((i, hyp_words[i]))

    tp = len(needed & made)
    fp = len(made - needed)
    fn = len(needed - made)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return precision, recall, f1

# ── Novērtēšana ───────────────────────────────────────────────────────────────
print("=" * 70)
print(f"{'NOVĒRTĒŠANA':^70}")
print("=" * 70)

results      = []
bleu_scores  = []
f1_scores    = []
p_scores     = []
r_scores     = []
smoothie     = SmoothingFunction().method1

for i, (source, reference) in enumerate(TEST_PAIRS, 1):
    hypothesis = fix_text(source)

    # BLEU
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    bleu = sentence_bleu([ref_tokens], hyp_tokens,
                         smoothing_function=smoothie)

    # F1
    precision, recall, f1 = compute_f1(source, hypothesis, reference)

    bleu_scores.append(bleu)
    f1_scores.append(f1)
    p_scores.append(precision)
    r_scores.append(recall)

    status = "✅" if f1 >= 0.5 else "⚠️" if f1 >= 0.2 else "❌"
    results.append({
        "id": i, "source": source, "hypothesis": hypothesis,
        "reference": reference, "bleu": bleu,
        "precision": precision, "recall": recall, "f1": f1
    })

    print(f"\n[{i:02d}] {status}  BLEU={bleu:.3f}  F1={f1:.3f}  "
          f"P={precision:.3f}  R={recall:.3f}")
    print(f"  SRC: {source}")
    print(f"  HYP: {hypothesis}")
    print(f"  REF: {reference}")

# ── Kopsavilkums ─────────────────────────────────────────────────────────────
avg_bleu = sum(bleu_scores) / len(bleu_scores)
avg_f1   = sum(f1_scores)   / len(f1_scores)
avg_p    = sum(p_scores)    / len(p_scores)
avg_r    = sum(r_scores)    / len(r_scores)

# Corpus BLEU
all_refs  = [[r.lower().split() for _, r in TEST_PAIRS]]
all_hyps  = [res["hypothesis"].lower().split() for res in results]
corp_bleu = corpus_bleu(list(zip(*all_refs)), all_hyps,
                        smoothing_function=smoothie)

good  = sum(1 for f in f1_scores if f >= 0.5)
ok    = sum(1 for f in f1_scores if 0.2 <= f < 0.5)
bad   = sum(1 for f in f1_scores if f < 0.2)

print("\n" + "=" * 70)
print(f"{'KOPSAVILKUMS':^70}")
print("=" * 70)
print(f"  Testa piemēri:        {len(TEST_PAIRS)}")
print(f"  ✅ Labi    (F1≥0.5):  {good:3d}  ({good/len(TEST_PAIRS)*100:.0f}%)")
print(f"  ⚠️ Daļēji (F1≥0.2):  {ok:3d}  ({ok/len(TEST_PAIRS)*100:.0f}%)")
print(f"  ❌ Vāji   (F1<0.2):   {bad:3d}  ({bad/len(TEST_PAIRS)*100:.0f}%)")
print(f"\n  Vidējais BLEU:        {avg_bleu:.4f}")
print(f"  Corpus BLEU:          {corp_bleu:.4f}")
print(f"  Vidējā precizitāte:   {avg_p:.4f}")
print(f"  Vidējais pilnīgums:   {avg_r:.4f}")
print(f"  Vidējais F1:          {avg_f1:.4f}")
print("=" * 70)

# ── Saglabā JSON ─────────────────────────────────────────────────────────────
output = {
    "summary": {
        "total": len(TEST_PAIRS),
        "good_f1_gte_05": good,
        "ok_f1_gte_02": ok,
        "bad_f1_lt_02": bad,
        "avg_bleu": round(avg_bleu, 4),
        "corpus_bleu": round(corp_bleu, 4),
        "avg_precision": round(avg_p, 4),
        "avg_recall": round(avg_r, 4),
        "avg_f1": round(avg_f1, 4),
    },
    "results": results
}

with open("evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n✅ Rezultāti saglabāti: evaluation_results.json")
