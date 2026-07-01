import os
import csv
import re

FOLDER_WAV = "dataset_wav_16k"
OUTPUT_CSV = "metadata.csv"

# Ambil semua file .wav
all_files = [f for f in os.listdir(FOLDER_WAV) if f.endswith('.wav')]
all_files.sort()

with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(['file_name', 'text'])
    
    for file_name in all_files:
        # Ambil nama file tanpa ekstensi .wav
        name_without_ext = os.path.splitext(file_name)[0]
        
        # 1. Hapus tanda kurung beserta teks di dalamnya (misal: "makan (r)" -> "makan ")
        clean_text = re.sub(r'\(.*?\)', '', name_without_ext)
        
        # 2. Bersihkan karakter: ubah underscore/strip jadi spasi, lowercase-kan
        clean_text = clean_text.replace('_', ' ').replace('-', ' ').strip().lower()
        
        # 3. Hapus angka di ujung jika ada penomoran (misal: "makan1" jadi "makan")
        clean_text = re.sub(r'\d+', '', clean_text).strip()
        
        # 4. Bersihkan spasi ganda yang tidak sengaja terbentuk akibat penghapusan teks
        clean_text = re.sub(r'\s+', ' ', clean_text)
        
        writer.writerow([file_name, clean_text])

print(f"🔥 Sukses! {OUTPUT_CSV} berhasil dibuat dengan {len(all_files)} data.")