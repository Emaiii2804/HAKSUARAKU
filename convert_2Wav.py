import os
import librosa
import soundfile as sf

# Tentukan folder input (.m4a) dan folder output (.wav)
INPUT_FOLDER = "audio_mentah"  # Ubah sesuai nama folder kamu
OUTPUT_FOLDER = "dataset_wav_16k"

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

for file_name in os.listdir(INPUT_FOLDER):
    if file_name.endswith('.m4a'):
        input_path = os.path.join(INPUT_FOLDER, file_name)
        output_path = os.path.join(OUTPUT_FOLDER, file_name.replace('.m4a', '.wav'))
        
        try:
            # Load audio dan langsung paksa resample ke 16000 Hz, mono=True
            audio, sr = librosa.load(input_path, sr=16000, mono=True)
            
            # Simpan kembali dalam format .wav
            sf.write(output_path, audio, sr)
            print(f"Berhasil konversi: {file_name}")
        except Exception as e:
            print(f"Gagal memproses {file_name}: {e}")

print("Preprocessing selesai!")