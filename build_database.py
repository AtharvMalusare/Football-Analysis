import chromadb
import json
import ollama

client = chromadb.PersistentClient(path="./tactical_db")
collection = client.get_or_create_collection(name="soccer_tactics")

with open('match_tracking_data.json', 'r') as f:
    match_data = json.load(f)

FPS = 24
CHUNK_SIZE = FPS * 5 # 5-second windows

print(f"Generating Tactical Summaries for {len(match_data)} frames...")

for i in range(0, len(match_data), CHUNK_SIZE):
    chunk_frames = match_data[i : i + CHUNK_SIZE]
    if len(chunk_frames) < CHUNK_SIZE: break
        
    start_time = round(chunk_frames[0]["frame_id"] / FPS, 2)
    
    # Calculating Movement in METERS
    movement_text = ""
    for p_start in chunk_frames[0]['players']:
        tid = p_start['track_id']
        p_end = next((p for p in chunk_frames[-1]['players'] if p['track_id'] == tid), None)
        if p_end:
            dist = abs(p_end['x_meters'] - p_start['x_meters'])
            speed = p_end['speed']
            movement_text += f"Player {tid} (Team {p_start['team']}) moved {dist:.1f}m. Current Speed: {speed}km/h.\n"

    # AI Tactical Summary
    summary_prompt = f"""Analyze this 5-second football window (Meters/KMH):
    {movement_text}
    
    Write a 2-sentence tactical summary. Mention:
    1. Transition speed (Are they covering ground fast?)
    2. Team Shape (Are players bunched or spread?)
    Use professional terms like 'high-press', 'counter-attack', or 'low-block'."""
    
    response = ollama.chat(model='llava', messages=[{'role': 'user', 'content': summary_prompt}])
    summary = response['message']['content'].strip()
    
    collection.add(
        documents=[summary],
        metadatas=[{"start_frame": chunk_frames[0]["frame_id"], "raw_json": json.dumps(chunk_frames)}],
        ids=[f"win_{i}"]
    )
    print(f"Indexed {start_time}s: {summary[:50]}...")