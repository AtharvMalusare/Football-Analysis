import pickle
import json
import os
import numpy as np

def export_tracks_to_json(stub_path='stubs/track_stubs.pkl', output_path='match_tracking_data.json'):
    if not os.path.exists(stub_path):
        print(f" Error: {stub_path} not found.")
        return

    print(f"Loading tracking data from {stub_path}...")
    with open(stub_path, 'rb') as f:
        tracks = pickle.load(f)
    
    formatted_data = []
    # Using 'players' to determine video length
    num_frames = len(tracks['players'])
    
    for frame_id in range(num_frames):
        frame_entry = {"frame_id": int(frame_id), "players": []}
        
        # Process Players
        for track_id, player in tracks['players'][frame_id].items():
            pos = player.get("position_transformed", [0, 0])
            
            frame_entry["players"].append({
                "track_id": int(track_id),
                "team": int(player.get("team", 0)) if isinstance(player.get("team"), (np.integer, int)) else player.get("team", 0),
                "x_meters": float(pos[0]) if pos else 0.0,
                "y_meters": float(pos[1]) if pos else 0.0,
                "speed": float(player.get("speed", 0.0))
            })
        formatted_data.append(frame_entry)
        
    with open(output_path, 'w') as f:
        json.dump(formatted_data, f, indent=4)
    
    print(f"Exported tactical data to {output_path}")

if __name__ == "__main__":
    export_tracks_to_json()