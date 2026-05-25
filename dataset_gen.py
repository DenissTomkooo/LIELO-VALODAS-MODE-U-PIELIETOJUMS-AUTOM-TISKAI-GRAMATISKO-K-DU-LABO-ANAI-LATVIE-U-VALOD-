import random
import json
import os

class GECDataFactory:
    def __init__(self):
        self.lv_map = str.maketrans("āčēģīķļņšūž", "acegiklnsuz")
        self.endings = ["as", "is", "us", "am", "iem", "u"]

    def create_errors(self, sentence):
        words = sentence.split()
        if not words: return None
        
        target_words = words.copy()
        
        error_count = max(1, int(len(words) * random.uniform(0.2, 0.4)))
        indices = random.sample(range(len(words)), error_count)

        for i in indices:
            r = random.random()
            if r < 0.7: 
                target_words[i] = target_words[i].translate(self.lv_map)
            elif r < 0.7: 
                if len(target_words[i]) > 3:
                    w = list(target_words[i])
                    idx = random.randint(0, len(w)-2)
                    w[idx], w[idx+1] = w[idx+1], w[idx]
                    target_words[i] = "".join(w)
            else: 
                if len(target_words[i]) > 4:
                    target_words[i] = target_words[i][:-2] 

        return " ".join(target_words)

    def process_file(self, input_file, output_file):
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        dataset = []
        for line in lines:
            line = line.strip()
            if len(line) < 10: continue 
            
            corrupted = self.create_errors(line)
            if corrupted:
                # Llama-3 (Instruction, Input, Output)
                entry = {
                    "instruction": "Izlabo gramatikas un ortogrāfijas kļūdas sniegtajā latviešu valodas tekstā, saglabājot teikuma jēgu.",
                    "input": corrupted,
                    "output": line
                }
                dataset.append(entry)

        with open(output_file, 'w', encoding='utf-8') as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Gatavs! Izveidoti {len(dataset)} piemēri failā {output_file}")

# Запуск
if __name__ == "__main__":
    #  clean_lv.txt 
    factory = GECDataFactory()
    if os.path.exists("clean_lv.txt"):
        factory.process_file("clean_lv.txt", "train.jsonl")
    else:
        print("Lūdzu, sagatavo clean_lv.txt ar latviešu valodas teikumiem!")