# embodiment/sensors.py

**Purpose:** Provide multimodal reality sensor adapters and pure-stdlib DSP/CV/kernel-ABI codecs for V4L2 camera, ALSA/PipeWire WAV audio, Linux Type-B Multi-Touch, tactile arrays, and planar LiDAR scans.

**Signature:**
- `SensorFrame(timestamp_ns, frame_id, seq, modality, data, quality=1.0, metadata=...)`
- `probe_hardware_sensors()`
- `encode_ppm(width, height, rgb_bytes)`
- `decode_ppm(ppm_bytes)`
- `analyze_rgb_frame(width, height, rgb_bytes, prev_rgb_bytes=None, target_rgb=None, color_tol=60)`
- `synthesize_tone(freq_hz, duration_s, sample_rate=16000, amplitude=0.5)`
- `encode_wav_pcm16(samples, sample_rate=16000)`
- `decode_wav_pcm16(wav_bytes)`
- `analyze_audio_pcm(samples, sample_rate=16000, vad_dbfs_thresh=-35.0)`
- `encode_linux_input_mt_events(frames)`
- `decode_linux_input_events(raw_bytes)`
- `recognize_touch_gestures(syn_frames, swipe_min_px=30)`
- `analyze_lidar_scan(ranges, min_safe_dist=0.15)`
- `CameraSensor(device="/dev/video0", frame_id="cam0")`
- `AudioSensor(device="pulse", sample_rate=16000, frame_id="mic0")`
- `TouchSensor(frame_id="touch0")`
- `MediaStreamRing(max_frames=32)`

**Inputs:** Linux device paths, RGB24/PPM buffers, PCM16/WAV streams, Linux 24-byte `input_event` bytes, tactile arrays, and LiDAR range arrays.

**Outputs:** Stamped `SensorFrame` packets with luminance/contrast/Sobel/centroid, RMS/ZCR/Goertzel Hz/VAD, classified gestures, and LiDAR clearances.

**Failure modes:** Malformed headers or empty/misaligned buffers raise `ValueError`; missing or busy OS capture hardware raises `RuntimeError`.

**Invariant:** Every sensor codec round-trips deterministically (`PPM`, `WAV`, `input_event`) without mutating global hardware state during read-only probes.
