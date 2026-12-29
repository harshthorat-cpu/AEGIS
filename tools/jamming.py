import numpy as np
import sys

def add_jamming(input_file, output_file, jsr_db, jam_type='noise'):
    # 1. Read clean GPS signal (16-bit signed I/Q interleaved, gps-sdr-sim default)
    data = np.fromfile(input_file, dtype=np.int16).reshape(-1, 2).astype(np.float64)
    I, Q = data[:, 0], data[:, 1]
    signal = I + 1j * Q

    # 2. Signal power
    P_signal = np.mean(np.abs(signal)**2)

    # 3. Generate jamming waveform (unit power)
    n = len(signal)
    t = np.arange(n) / 2.6e6          # 2.6 MSPS sample rate
    if jam_type == 'noise':
        jammer = np.random.randn(n) + 1j * np.random.randn(n)
    elif jam_type == 'chirp':          # swept-frequency jammer
        jammer = np.exp(1j * 2 * np.pi * (1e6 * t + 5e11 * t**2))
    elif jam_type == 'cw':             # single tone jammer
        jammer = np.exp(1j * 2 * np.pi * 1e6 * t)
    else:
        raise ValueError('Unknown jam_type: ' + jam_type)
    jammer = jammer / np.sqrt(np.mean(np.abs(jammer)**2))  # normalize to unit power

    # 4. Scale jammer to achieve target JSR:  JSR(dB) = 10*log10(P_jam/P_signal)
    P_jam = P_signal * 10**(jsr_db / 10)
    jammed = signal + np.sqrt(P_jam) * jammer

    # 5. Save as 32-bit float I/Q (avoids int16 clipping)
    out = np.column_stack([jammed.real, jammed.imag]).astype(np.float32)
    out.tofile(output_file)
    print(f"Done: {output_file} | JSR = {jsr_db} dB | type = {jam_type}")

if __name__ == '__main__':
    if len(sys.argv) < 4:
        print("Usage: python3 jamming.py <input.bin> <output.bin> <JSR_dB> [noise|chirp|cw]")
        sys.exit(1)
    add_jamming(sys.argv[1], sys.argv[2], float(sys.argv[3]),
                sys.argv[4] if len(sys.argv) > 4 else 'noise')
