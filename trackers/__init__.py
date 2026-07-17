from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import cv2
import sys 
sys.path.append('../')
from utils import get_center_of_bbox, get_foot_position

class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path) 
        # Initialize ByteTrack natively through Supervision
        self.tracker = sv.ByteTrack()

    def add_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    if object == 'ball':
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object][frame_num][track_id]['position'] = position

    def interpolate_ball_positions(self, ball_positions):
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        # Interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]
        return ball_positions

    def detect_frames(self, frames):
        batch_size = 20 
        detections = [] 
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size], conf=0.1)
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks = {
            "players": [],
            "referees": [],
            "ball": []
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Supervision Detection format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Goalkeeper to player object
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == "goalkeeper":
                    detection_supervision.class_id[object_ind] = cls_names_inv["player"]

            # Tracking Objects using native Supervision ByteTrack
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv['player']:
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}
                
                if cls_id == cls_names_inv['referee']:
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}
            
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]

                if cls_id == cls_names_inv['ball']:
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks

    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        overlay = frame.copy()
        cv2.rectangle(overlay, (1350, 850), (1900, 970), (255, 255, 255), -1)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        team_ball_control_till_frame = team_ball_control[:frame_num+1]
        
        # Preventing division by zero on the first few frames
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 2].shape[0]
        total_frames = team_1_num_frames + team_2_num_frames
        
        if total_frames > 0:
            team_1 = team_1_num_frames / total_frames
            team_2 = team_2_num_frames / total_frames
        else:
            team_1, team_2 = 0, 0

        cv2.putText(frame, f"Team 1 Ball Control: {team_1*100:.2f}%", (1400, 900), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
        cv2.putText(frame, f"Team 2 Ball Control: {team_2*100:.2f}%", (1400, 950), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)

        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            # 1. PLAYERS (Grouped by Team Color)
            color_groups = {}
            has_ball_xyxy = []

            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                # Convert BGR (OpenCV) to RGB (Supervision)
                color_rgb = (int(color[2]), int(color[1]), int(color[0]))
                
                if color_rgb not in color_groups:
                    color_groups[color_rgb] = {'xyxy': [], 'tracker_id': []}
                
                color_groups[color_rgb]['xyxy'].append(player["bbox"])
                color_groups[color_rgb]['tracker_id'].append(track_id)

                if player.get('has_ball', False):
                    has_ball_xyxy.append(player["bbox"])

            for color_rgb, data in color_groups.items():
                if not data['xyxy']: continue
                
                detections = sv.Detections(
                    xyxy=np.array(data['xyxy'], dtype=np.float32),
                    tracker_id=np.array(data['tracker_id'], dtype=int)
                )
                
                # Initializing Annotators with the specific team color
                sv_color = sv.Color(r=color_rgb[0], g=color_rgb[1], b=color_rgb[2])
                ellipse_ann = sv.EllipseAnnotator(color=sv_color, thickness=2, color_lookup=sv.ColorLookup.INDEX)
                label_ann = sv.LabelAnnotator(color=sv_color, text_color=sv.Color.BLACK, color_lookup=sv.ColorLookup.INDEX)
                trace_ann = sv.TraceAnnotator(color=sv_color, thickness=2, trace_length=30, color_lookup=sv.ColorLookup.INDEX)
                
                # Applying annotations
                frame = ellipse_ann.annotate(scene=frame, detections=detections)
                labels = [str(t_id) for t_id in data['tracker_id']]
                frame = label_ann.annotate(scene=frame, detections=detections, labels=labels)
                frame = trace_ann.annotate(scene=frame, detections=detections)

            # 2. PLAYER POSSESSION INDICATOR 
            if has_ball_xyxy:
                possession_detections = sv.Detections(xyxy=np.array(has_ball_xyxy, dtype=np.float32))
                possession_triangle = sv.TriangleAnnotator(
                    color=sv.Color(r=255, g=0, b=0), 
                    base=20, height=15,
                    color_lookup=sv.ColorLookup.INDEX  
                )
                frame = possession_triangle.annotate(scene=frame, detections=possession_detections)

            # 3. REFEREES
            if referee_dict:
                ref_xyxy = [ref["bbox"] for ref in referee_dict.values()]
                ref_ids = list(referee_dict.keys())
                ref_detections = sv.Detections(
                    xyxy=np.array(ref_xyxy, dtype=np.float32), 
                    tracker_id=np.array(ref_ids, dtype=int)
                )
                
                ref_color = sv.Color(r=255, g=255, b=0) # Yellow
                ref_ellipse = sv.EllipseAnnotator(color=ref_color, thickness=2, color_lookup=sv.ColorLookup.INDEX)
                frame = ref_ellipse.annotate(scene=frame, detections=ref_detections)

            # 4. BALL
            if ball_dict:
                ball_xyxy = [ball["bbox"] for ball in ball_dict.values()]
                ball_detections = sv.Detections(xyxy=np.array(ball_xyxy, dtype=np.float32))
                ball_triangle = sv.TriangleAnnotator(
                    color=sv.Color(r=0, g=255, b=0), 
                    base=20, height=15,
                    color_lookup=sv.ColorLookup.INDEX  
                )
                frame = ball_triangle.annotate(scene=frame, detections=ball_detections)

            # 5. TEAM BALL CONTROL HUD
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)

            output_video_frames.append(frame)

        return output_video_frames