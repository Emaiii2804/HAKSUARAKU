import os
import json
import pandas as pd
import numpy as np
import torch
import librosa
from datasets import Dataset, Audio
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer
)
from dataclasses import dataclass
from typing import Dict, List, Union

# 1. Konfigurasi Path
AUDIO_DIR = "dataset_wav_16k"
METADATA_CSV = "metadata.csv"
OUTPUT_DIR = "./hasil_training_wav2vec2"

print("⌛ Loading dataset dan membuat vocab...")
df = pd.read_csv(METADATA_CSV)
# Gabungkan path folder dengan nama file
df['audio'] = df['file_name'].apply(lambda x: os.path.join(AUDIO_DIR, x))

# Buat objek Dataset dari Hugging Face
dataset = Dataset.from_pandas(df)

# 2. Membuat Vocabulary (Kamus Karakter) otomatis dari teks target
def extract_all_chars(batch):
    all_text = " ".join(batch["text"])
    vocab = list(set(all_text))
    return {"vocab": [vocab]}

vocabs = dataset.map(extract_all_chars, batched=True, batch_size=-1, keep_in_memory=True, remove_columns=dataset.column_names)
vocab_list = list(set([char for vocab in vocabs["vocab"] for char in vocab]))
vocab_dict = {v: k for k, v in enumerate(vocab_list)}

# Tambahkan token khusus CTC
vocab_dict["|"] = vocab_dict.get(" ", len(vocab_dict))
if " " in vocab_dict: del vocab_dict[" "]
vocab_dict["[UNK]"] = len(vocab_dict)
vocab_dict["[PAD]"] = len(vocab_dict)

with open('vocab.json', 'w', encoding='utf-8') as vocab_file:
    json.dump(vocab_dict, vocab_file)

# 3. Load Tokenizer & Processor
tokenizer = Wav2Vec2CTCTokenizer("./vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

# 4. Fungsi Preprocessing Audio (Versi Baru yang Kompatibel)
def prepare_dataset(batch):
    # Load audio menggunakan librosa pada 16kHz
    audio_input, _ = librosa.load(batch["audio"], sr=16000)
    
    # Proses input audio
    batch["input_values"] = processor(audio_input, sampling_rate=16000).input_values[0]
    
    # Proses teks target (LANGSUNG tanpa as_target_processor)
    batch["labels"] = processor(text=batch["text"]).input_ids
    return batch

print("⌛ Memproses audio ke format matriks (ini butuh waktu beberapa menit)...")
# Ubah audio menjadi bentuk input_values yang dipahami Wav2Vec2
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)

# Split data: 90% Training, 10% Evaluasi
dataset_split = dataset.train_test_split(test_size=0.1, seed=42)

# 5. Data Collator untuk padding dinamis saat batching
@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
        
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(label_features, padding=self.padding, return_tensors="pt")

        # Ganti padding token dengan -100 agar diabaikan oleh Loss Function PyTorch
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask == 0, -100)
        batch["labels"] = labels
        return batch

data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)

# 6. Load Pre-trained Model Bahasa Indonesia
print("⌛ Mendownload pretrained model dari Hugging Face...")
model = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-large-xlsr-53", 
    ctc_loss_reduction="mean", 
    pad_token_id=processor.tokenizer.pad_token_id,
    vocab_size=len(processor.tokenizer)
)

# Jika punya GPU NVIDIA (CUDA), gunakan GPU agar training sangat cepat
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"🚀 Training berjalan menggunakan Device: {device.upper()}")

# 7. Konfigurasi Parameter Training
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    group_by_length=True,
    per_device_train_batch_size=4,  # Perkecil jika VRAM/RAM tidak kuat
    evaluation_strategy="steps",
    num_train_epochs=30,            # Kamu bisa naikkan ke 50-100 jika masih kurang akurat
    fp16=torch.cuda.is_available(), # Gunakan fp16 jika pakai GPU
    save_steps=100,
    eval_steps=100,
    logging_steps=10,
    learning_rate=1e-4,
    weight_decay=0.005,
    warmup_steps=50,
    save_total_limit=2,
)

# 8. Mulai Training
trainer = Trainer(
    model=model,
    data_collator=data_collator,
    args=training_args,
    compute_metrics=None, # Opsional: bisa ditambah Word Error Rate (WER) nanti
    train_dataset=dataset_split["train"],
    eval_dataset=dataset_split["test"],
    tokenizer=processor.feature_extractor,
)

print("🏋️ Mulai proses training AI...")
trainer.train()

# Simpan model hasil akhir latihan
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"✅ Training Selesai! Model disimpan di folder: {OUTPUT_DIR}")