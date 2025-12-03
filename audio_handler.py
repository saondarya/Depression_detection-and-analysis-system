"""
Robust audio processing module for handling WebM and other audio formats
"""
import os
import tempfile
import speech_recognition as sr
from pydub import AudioSegment
from datetime import datetime
import traceback

def process_audio_for_speech(audio_file):
    """
    Process audio file and convert to text using speech recognition
    Handles WebM format properly
    """
    temp_files = []
    
    try:
        # Get file info
        original_filename = audio_file.filename.lower()
        content_type = getattr(audio_file, 'content_type', '') or ''
        
        print(f"Processing: {original_filename}, Content-Type: {content_type}")
        
        # Create temp directory
        temp_dir = os.path.join(os.getcwd(), 'temp_audio_processing')
        os.makedirs(temp_dir, exist_ok=True)
        
        # Generate unique timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        # Determine format and create temp file
        if 'webm' in content_type or original_filename.endswith('.webm'):
            temp_ext = '.webm'
            format_type = 'webm'
        elif 'mp4' in content_type or original_filename.endswith(('.mp4', '.m4a')):
            temp_ext = '.mp4'  
            format_type = 'mp4'
        elif original_filename.endswith('.wav'):
            temp_ext = '.wav'
            format_type = 'wav'
        elif original_filename.endswith('.mp3'):
            temp_ext = '.mp3'
            format_type = 'mp3'
        elif original_filename.endswith('.ogg'):
            temp_ext = '.ogg'
            format_type = 'ogg'
        else:
            # Default to webm for browser recordings
            temp_ext = '.webm'
            format_type = 'webm'
        
        # Save uploaded file
        input_path = os.path.join(temp_dir, f"input_{timestamp}{temp_ext}")
        temp_files.append(input_path)
        
        # Reset file pointer and save
        audio_file.seek(0)
        audio_file.save(input_path)
        
        file_size = os.path.getsize(input_path)
        print(f"Saved input file: {input_path} ({file_size} bytes)")
        
        if file_size == 0:
            return {"error": "Audio file is empty or could not be saved"}
        
        # Load audio with pydub
        audio_segment = None
        load_attempts = [
            ('auto_detect', lambda: AudioSegment.from_file(input_path)),
            (format_type, lambda: AudioSegment.from_file(input_path, format=format_type)),
            ('webm', lambda: AudioSegment.from_file(input_path, format='webm')),
            ('mp4', lambda: AudioSegment.from_file(input_path, format='mp4')),
            ('wav', lambda: AudioSegment.from_wav(input_path)),
            ('mp3', lambda: AudioSegment.from_mp3(input_path)),
        ]
        
        last_error = None
        for method_name, load_func in load_attempts:
            try:
                audio_segment = load_func()
                print(f"Successfully loaded audio using: {method_name}")
                break
            except Exception as e:
                last_error = str(e)
                print(f"Failed {method_name}: {str(e)[:100]}...")
        
        if audio_segment is None:
            return {"error": f"Could not load audio file. Try a different format. Error: {last_error[:200]}"}
        
        # Check duration
        duration_ms = len(audio_segment)
        if duration_ms < 1000:  # Less than 1 second
            return {"error": "Audio is too short. Please record at least 1 second of speech."}
        
        print(f"Audio loaded: {duration_ms}ms, {audio_segment.frame_rate}Hz, {audio_segment.channels} channels")
        
        # Convert to proper format for speech recognition (mono, 16kHz)
        speech_audio = audio_segment.set_channels(1).set_frame_rate(16000)
        
        # Export to WAV for speech recognition
        wav_path = os.path.join(temp_dir, f"speech_{timestamp}.wav")
        temp_files.append(wav_path)
        
        speech_audio.export(wav_path, format="wav")
        print(f"Exported speech-ready WAV: {wav_path}")
        
        # Perform speech recognition
        recognizer = sr.Recognizer()
        
        with sr.AudioFile(wav_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            # Record audio data
            audio_data = recognizer.record(source)
        
        print("Starting speech recognition...")
        
        # Try Google Speech Recognition
        try:
            text = recognizer.recognize_google(audio_data, language='en-US')
            print(f"Speech recognized: '{text}'")
            
            if not text.strip():
                return {"error": "No speech detected. Please speak clearly and try again."}
            
            return {"success": True, "text": text, "duration_ms": duration_ms}
            
        except sr.UnknownValueError:
            return {"error": "Could not understand the speech. Please speak more clearly."}
        except sr.RequestError as e:
            return {"error": f"Speech recognition service error: {str(e)}"}
    
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        traceback.print_exc()
        return {"error": f"Processing failed: {str(e)[:200]}"}
    
    finally:
        # Clean up temp files
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except:
                pass

def store_audio_as_wav(audio_file):
    """
    Store uploaded audio in WAV format for archival
    """
    try:
        # Create uploads directory
        uploads_dir = os.path.join(os.getcwd(), 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(audio_file.filename)[0] if '.' in audio_file.filename else 'audio'
        wav_filename = f"{base_name}_{timestamp}.wav"
        wav_path = os.path.join(uploads_dir, wav_filename)
        
        # Process with the main function first
        result = process_audio_for_speech(audio_file)
        if result.get("error"):
            return f"Error: {result['error']}"
        
        # Reset file pointer
        audio_file.seek(0)
        
        # Create temp file for processing
        temp_dir = os.path.join(os.getcwd(), 'temp_audio_processing')
        os.makedirs(temp_dir, exist_ok=True)
        
        timestamp_temp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        # Determine format
        original_filename = audio_file.filename.lower()
        content_type = getattr(audio_file, 'content_type', '') or ''
        
        if 'webm' in content_type or original_filename.endswith('.webm'):
            temp_ext = '.webm'
        elif original_filename.endswith('.mp4') or 'mp4' in content_type:
            temp_ext = '.mp4'
        else:
            temp_ext = '.webm'  # Default for browser recordings
        
        temp_path = os.path.join(temp_dir, f"store_{timestamp_temp}{temp_ext}")
        
        # Save and convert
        audio_file.save(temp_path)
        
        try:
            # Load and convert to high-quality WAV
            audio = AudioSegment.from_file(temp_path)
            
            # Export as high-quality stereo WAV
            audio.export(wav_path, format="wav", parameters=[
                "-ac", "2",      # Stereo
                "-ar", "44100",  # 44.1kHz
                "-sample_fmt", "s16"  # 16-bit
            ])
            
            print(f"Stored audio as WAV: {wav_path}")
            
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except:
                pass
        
        return wav_path
        
    except Exception as e:
        print(f"Error storing audio: {str(e)}")
        return f"Error: Could not store audio file. {str(e)}"
