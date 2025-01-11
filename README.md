# 🎙️ Transcribe-Recording

This project is a tool for automatic transcription and speaker diarization from audio or video files using OpenAI Whisper and Pyannote Speaker Diarization. It supports parallel processing (Multiprocessing) and stores results in Apache Avro format for efficient data management.

## 📦 Project Structure
    ├── module/
    │   └── transcribe.py            # Main module for transcription and diarization
    ├── samples/
    │   └── 001.mp4                  # Sample audio file for testing
    ├── .env                         # Environment variables file
    ├── .gitignore                   # Git ignore file
    ├── avro_schema.json             # Avro Schema definition for data storage
    ├── main.py                      # Main Python script for running the project
    ├── master.ipynb                 # Jupyter Notebook for On Boarding
    ├── README.md                    # Project description file (this file)
    ├── requirements.txt             # Python dependencies
    ├── transcribe_recording.avro    # Output Avro file containing results
    └── transcribe_recording.avro.lock # Lock file for parallel write protection

## ✅ Features
- 🎧 Automatic transcription using OpenAI Whisper (large-v3)
- 🗣️ Speaker Diarization using Pyannote Speaker Diarization
- 🚀 Parallel processing with multiprocessing
- 🔒 File Locking with portalocker for preventing simultaneous write conflicts
- 🗄️ Data stored in Avro format (Apache Avro)
- 🎯 Supports both GPU and CPU (NVIDIA CUDA and Apple Metal MPS)

## 🔧 Setup
1. Install Dependencies  
   Run the following command to install all required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
1. Configure the `.env` File  
   Create a `.env` file in the project root and define the following variables:
   ```bash
    MODEL_TRANSCRIPTION=openai/whisper-large-v3
    MODEL_DIARIZATION=pyannote/speaker-diarization-3.1
    DIARIZATION_AUTH=YOUR_HUGGING
    FOLDER_PATH=./samples
    OUTPUT_FILE=transcribe_recording.avro
    MAX_WORKERS=2
    ```
    ```
    Explanation:
        •	DIARIZATION_AUTH: Hugging Face API Token
        •	MODEL_TRANSCRIPTION: Whisper model from OpenAI
        •	MODEL_DIARIZATION: Pyannote speaker diarization model
        •	FOLDER_PATH: Directory containing audio or video files for transcription
        •	OUTPUT_FILE: Avro output file path
        •	MAX_WORKERS: Number of parallel processes for multiprocessing
    ```
1. Define Avro Schema (`avro_schema.json`)  
   Ensure you have the following schema in your `avro_schema.json`:
    ```json
    {
        "type": "record",
        "name": "TranscriptionRecord",
        "fields": [
            {"name": "audio_file", "type": "string"},
            {
                "name": "transcription_result",
                "type": {
                    "type": "array",
                    "items": {
                    "type": "record",
                    "name": "SpeechSegment",
                    "fields": [
                        {"name": "speaker", "type": "string"},
                        {"name": "text", "type": "string"},
                        {"name": "timestamp", "type": {"type": "array", "items": "float"}}
                    ]
                    }
                }
            }
        ]
    }
    ```
## ▶️ Usage
Run the transcription process
To start the transcription process, run:
```bash
python main.py
```

**Output Files**
- The transcribed results will be stored in Avro format (transcribe_recording.avro)
- If parallel processing is used, a lock file (transcribe_recording.avro.lock) will be created to prevent data corruption

## 📊 Example of Stored Data in Avro
```json
{
  "audio_file": "001",
  "transcription_result": [
    {
      "speaker": "SPEAKER_00",
      "text": "This is an example transcription.",
      "timestamp": [0.0, 2.8]
    },
    {
      "speaker": "SPEAKER_01",
      "text": "It works well for audio data.",
      "timestamp": [2.8, 4.8]
    }
  ]
}
```
## 📦 Error Handling
- File locking (portalocker) ensures no two processes write to the same Avro file simultaneously.

## 📦 Adding Custom Models
- Modify the `.env` file to use a different model by changing the values of `MODEL_TRANSCRIPTION` and `MODEL_DIARIZATION`.
- Hugging Face models are supported for both transcription and speaker diarization.
## 💡 Additional Recommendations
- Adjust the `MAX_WORKERS` in `.env` based on the number of CPU/GPU cores for better performance.
- The Avro schema can be extended to support additional metadata such as confidence scores or detected language.

## ✅ This project is suitable for:
- Meeting transcriptions
- Multilingual audio processing