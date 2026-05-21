import os
import wave
import numpy as np
import pyaudio

# Konstanta Protokol FSK (Standar mirip Bell 202 / Kaset komputer jadul)
FREQ_ZERO = 1200      # Nada untuk bit 0 (Hz)
FREQ_ONE = 2400       # Nada untuk bit 1 (Hz)
SAMPLE_RATE = 44100   # Sampling rate standar audio
BAUD_RATE = 1200       # Kecepatan transfer (300 bit per detik agar sangat stabil)
SAMPLES_PER_BIT = int(SAMPLE_RATE / BAUD_RATE)

def encode_file(input_file, output_file):
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' tidak ditemukan!")
        return

    print(f"⏳ Mengodekan '{input_file}' menggunakan FSK 300 Baud...")
    
    with open(input_file, 'rb') as f:
        file_bytes = f.read()
        
    if len(file_bytes) == 0:
        print("❌ Error: File input kosong!")
        return

    # Ubah setiap byte menjadi urutan 8 bit (Array Booleans/Integers)
    bits = np.unpackbits(np.frombuffer(file_bytes, dtype=np.uint8))
    
    total_samples = len(bits) * SAMPLES_PER_BIT
    audio_signal = np.zeros(total_samples, dtype=np.float32)
    
    # Generate gelombang sinus FSK yang berkelanjutan (Continuous Phase)
    phase = 0.0
    for i, bit in enumerate(bits):
        freq = FREQ_ONE if bit == 1 else FREQ_ZERO
        # Buat sumbu waktu lokal untuk satu bit ini
        t = np.arange(SAMPLES_PER_BIT) / SAMPLE_RATE
        # Tambahkan phase agar gelombang tidak patah di perbatasan bit
        audio_signal[i*SAMPLES_PER_BIT : (i+1)*SAMPLES_PER_BIT] = np.sin(2 * np.pi * freq * t + phase)
        # Update phase untuk bit berikutnya
        phase += 2 * np.pi * freq * (SAMPLES_PER_BIT / SAMPLE_RATE)

    # Normalisasi ke format 16-bit signed integer
    audio_signal = (audio_signal * 16384).astype(np.int16)

    # Simpan ke WAV (Mono)
    with wave.open(output_file, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_signal.tobytes())
        
    print(f"✅ Selesai! Berkas audio sukses dibuat: {output_file}")


def decode_file(input_file, output_file):
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' tidak ditemukan!")
        return

    print(f"⏳ Mendekodekan '{input_file}' (Deteksi Frekuensi FSK)...")
    
    with wave.open(input_file, 'rb') as wf:
        if wf.getsampwidth() != 2:
            print("❌ Error: Harus file WAV 16-bit!")
            return
        frames = wf.readframes(wf.getnframes())
        audio_signal = np.frombuffer(frames, dtype=np.int16)
        
        # Jika stereo, ambil satu channel saja
        if wf.getnchannels() == 2:
            audio_signal = audio_signal[0::2]

    # Hitung berapa banyak bit yang ada di dalam audio
    total_bits = len(audio_signal) // SAMPLES_PER_BIT
    recovered_bits = np.zeros(total_bits, dtype=np.uint8)
    
    # Deteksi bit menggunakan teknik Zero-Crossing Rate (Menghitung frekuensi lokal)
    for i in range(total_bits):
        chunk = audio_signal[i*SAMPLES_PER_BIT : (i+1)*SAMPLES_PER_BIT]
        
        # Hitung berapa kali sinyal memotong garis nol (berubah dari + ke - atau sebaliknya)
        zero_crossings = np.where(np.diff(np.sign(chunk)))[0]
        num_crossings = len(zero_crossings)
        
        # Estimasi frekuensi berdasarkan jumlah potongan garis nol
        estimated_freq = (num_crossings * SAMPLE_RATE) / (2 * SAMPLES_PER_BIT)
        
        # Tentukan apakah ini bit 1 atau 0 berdasarkan kedekatan frekuensi target
        if abs(estimated_freq - FREQ_ONE) < abs(estimated_freq - FREQ_ZERO):
            recovered_bits[i] = 1
        else:
            recovered_bits[i] = 0

    # Potong bit yang tidak genap membentuk 1 byte (8 bit)
    valid_bit_len = (len(recovered_bits) // 8) * 8
    recovered_bits = recovered_bits[:valid_bit_len]
    
    # Pack kembali bit-bit menjadi Byte mentah semula
    recovered_bytes = np.packbits(recovered_bits)

    with open(output_file, 'wb') as f:
        f.write(recovered_bytes.tobytes())
        
    print(f"✅ Pemulihan sukses! Berkas asli disimpan ke: {output_file}")


def record_to_tape(output_file="tape.wav", duration=10, input_device_index=None):
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = SAMPLE_RATE
    CHUNK = 1024

    p = pyaudio.PyAudio()
    try:
        stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, 
                        input_device_index=input_device_index, frames_per_buffer=CHUNK)
    except Exception as e:
        print(f"❌ Gagal membuka mic: {e}")
        p.terminate()
        return

    frames = []
    print(f"\n🔴 Merekam sepanjang {duration} detik... Dekatkan mic ke speaker tape player!")
    
    try:
        for _ in range(0, int(RATE / CHUNK * duration)):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
    except KeyboardInterrupt:
        print("\n⏹️ Rekaman dihentikan pengguna.")

    stream.stop_stream()
    stream.close()
    p.terminate()

    with wave.open(output_file, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
    print(f"✅ Rekaman disimpan di: {output_file}")


def play_from_tape(input_file):
    if not os.path.exists(input_file):
        print(f"❌ Error: {input_file} tidak ada!")
        return

    p = pyaudio.PyAudio()
    with wave.open(input_file, 'rb') as wf:
        stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(),
                        rate=wf.getframerate(),
                        output=True)
        print(f"▶️ Memutar audio data...")
        data = wf.readframes(1024)
        while len(data) > 0:
            stream.write(data)
            data = wf.readframes(1024)
            
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("✅ Selesai memutar.")


def main_menu():
    while True:
        print("\n" + "="*45)
        print(" 💾 TAPE CASSETTE MODEM - FSK DIGITAL 💾 ")
        print("="*45)
        print("1. Encode File (Berkas ➡️ Suara Kaset Modem)")
        print("2. Decode File (Suara Kaset Modem ➡️ Berkas Asli)")
        print("3. Record Audio (Rekam Suara Kaset)")
        print("4. Play Audio (Mainkan Suara Kaset)")
        print("5. Keluar")
        print("="*45)
        
        pilihan = input("Pilih menu (1-5): ").strip()
        if pilihan == '1':
            infile = input("File yang mau diubah (cth: teks.txt): ").strip()
            outfile = input("Nama file WAV output (cth: kaset.wav): ").strip()
            if infile and outfile: encode_file(infile, outfile)
        elif pilihan == '2':
            infile = input("File WAV kaset (cth: kaset.wav): ").strip()
            outfile = input("Nama file hasil pulih (cth: pulih.txt): ").strip()
            if infile and outfile: decode_file(infile, outfile)
        elif pilihan == '3':
            outfile = input("Simpan rekaman sebagai (default: tape.wav): ").strip() or "tape.wav"
            durasi = input("Durasi rekam (detik, default: 10): ").strip()
            durasi = int(durasi) if durasi.isdigit() else 10
            record_to_tape(outfile, durasi)
        elif pilihan == '4':
            infile = input("File WAV yang mau diputar: ").strip()
            if infile: play_from_tape(infile)
        elif pilihan == '5':
            break

if __name__ == "__main__":
    main_menu()