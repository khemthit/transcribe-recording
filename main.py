import os
import json
import torch
import pandas as pd
import portalocker
from dotenv import load_dotenv
from fastavro import parse_schema, writer
from concurrent.futures import ProcessPoolExecutor, as_completed

load_dotenv()

# =========================================================
# Device Configuration
# =========================================================
def list_pytorch_devices():
    devices_info = []
    # Check CUDA (NVIDIA GPUs)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            device_info = {
                "type": "CUDA",
                "index": i,
                "name": torch.cuda.get_device_name(i)
            }
            devices_info.append(device_info)
    
    # Check MPS (Apple Silicon GPUs)
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device_info = {
            "type": "MPS",
            "index": 0,
            "name": "Apple Silicon GPU"
        }
        devices_info.append(device_info)
    
    # Default CPU device
    devices_info.append({
        "type": "CPU",
        "index": 0,
        "name": "CPU"
    })

    # Print device list
    print("Available Devices:")
    for device in devices_info:
        print(f"  ✅ {device['type']} | Index: {device['index']} | Name: {device['name']}")

    # Return the "best" device 
    # Priority: CUDA -> MPS -> CPU
    dtype = torch.float32
    if torch.cuda.is_available():
        dtype = torch.float16
        return torch.device("cuda"), dtype
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps"), dtype
    else:
        return torch.device("cpu"), dtype

# =========================================================
# Process Function (multiprocessing)
# =========================================================
def transcribe_file(args):
    from module.transcribe import ASRDiarizationPipeline
    """
    Args:
        - file_name: Filename to process (string)
        - folder_path: path to the folder containing the file (string)
        - model_transcription, model_diarization, diarization_auth
        - accelerator, torch_dtype
    """

    file_name = args['file_name']
    folder_path = args['folder_path']
    # ASRDiarizationPipeline Instance Process
    asr_diarization = ASRDiarizationPipeline.from_pretrained(
        asr_model=args['model_transcription'],
        diarizer_model=args['model_diarization'],
        use_auth_token=args['diarization_auth'],
        accelerator=args['accelerator'],
        torch_dtype=args['torch_dtype'],
    )
    
    full_path = os.path.join(folder_path, file_name)
    try:
        # ASRDiarizationPipeline
        result = asr_diarization(
            full_path,
            diarization_num_speakers=2,
            return_timestamps=True,
            generate_kwargs={"task": "translate", "language": "thai"}
        )
        
        data_dict = {
            "audio_file": file_name,
            "transcription_result": result
        }
        return data_dict
    
    except Exception as e:
        print(f"Error processing file {file_name}: {e}")
        return None

# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    # Environment Variables
    cpu_workers = os.getenv('MAX_WORKERS', 2)
    diarization_auth = os.getenv('DIARIZATION_AUTH')
    folder_path = os.getenv('FOLDER_PATH', './samples')
    output_file = os.getenv('OUTPUT_FILE', 'transcribe_recording.avro')
    model_transcription = os.getenv('MODEL_TRANSCRIPTION', 'openai/whisper-large-v3')
    model_diarization = os.getenv('MODEL_DIARIZATION', 'pyannote/speaker-diarization-3.1')
    
    # Load PyTorch devices
    accelerator, torch_dtype = list_pytorch_devices()
    
    # Load Avro Schema
    with open("avro_schema.json", "r", encoding="utf-8") as f:
        avro_schema = json.load(f)
    parsed_schema = parse_schema(avro_schema)
    
    # All File List
    file_list = os.listdir(folder_path)
    df_file = pd.DataFrame(file_list, columns=['Filename'])
    
    # Check if the output file exists
    lock_file = f"{output_file}.lock"
    if not os.path.exists(output_file):
        with open(output_file, "wb") as out:
            pass
    
    # =====================================================
    # Prepare tasks for multiprocessing
    # =====================================================
    tasks = []
    for index, row in df_file.iterrows():
        tasks.append({
            "file_name": row["Filename"],
            "folder_path": folder_path,
            "model_transcription": model_transcription,
            "model_diarization": model_diarization,
            "diarization_auth": diarization_auth,
            "accelerator": accelerator,
            "torch_dtype": torch_dtype,
        })
    
    # =====================================================
    # Start Multiprocessing
    # =====================================================
    with ProcessPoolExecutor(max_workers=int(cpu_workers)) as executor:
        future_to_file = {executor.submit(transcribe_file, task): task for task in tasks}

        for future in as_completed(future_to_file):
            result = future.result()
            if result:
                # Write to Avro file
                with portalocker.Lock(lock_file, "w") as fh_lock:
                        with open(output_file, "a+b") as out:
                            writer(out, parsed_schema, [result])

    print("✅ All files processed and saved to Parquet file.")