from utils import read_video, save_video
from trackers import Tracker
import cv2
import numpy as np
import os
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator

def main():
    # 1. Read Video
    print("Reading video...")
    video_frames = read_video('input_videos/1234.mp4')

    # 2. Initialize Tracker 
    print("Initializing Tracker...")
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracks(video_frames,
                                   read_from_stub=False,
                                   stub_path='stubs/track_stubs.pkl')

    print(f"Video frames: {len(video_frames)}")
    print(f"Tracked frames: {len(tracks['players'])}")
    
    # 3. Get object positions 
    tracker.add_position_to_tracks(tracks)

    # 4. Interpolate Ball Positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # 5. View Transformer
    print("Applying Perspective Transformation...")
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # 6. Assign Player Teams
    print("Assigning Teams...")
    team_assigner = TeamAssigner()
    
    first_frame_with_players = 0
    for i, track in enumerate(tracks['players']):
        if track: # If the dictionary is not empty
            first_frame_with_players = i
            break
            
    team_assigner.assign_team_color(video_frames[first_frame_with_players], 
                                    tracks['players'][first_frame_with_players])

    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team 
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # 7. Assign Ball Acquisition & Possession
    print("Assigning Ball Possession...")
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    
    for frame_num, player_track in enumerate(tracks['players']):
        # Safely get ball bbox
        ball_bbox = tracks['ball'][frame_num][1]['bbox'] if 1 in tracks['ball'][frame_num] else None
        
        if ball_bbox:
            assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)
        else:
            assigned_player = -1

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            if team_ball_control:
                team_ball_control.append(team_ball_control[-1])
            else:
                team_ball_control.append(0) # Default if no one has had possession yet
                
    team_ball_control = np.array(team_ball_control)

    # 8. Speed and Distance Estimator
    print("Calculating Speed and Distance...")
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # 9. Draw Output Annotations
    print("Drawing Annotations...")
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)

    ## Draw Speed and Distance
    output_video_frames = speed_and_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)

    # 10. Save Video 
    print("Saving Video...")
    os.makedirs('output_videos', exist_ok=True)
    save_video(output_video_frames, 'output_videos/output_video.avi')
    print("Done!")

if __name__ == '__main__':
    main()