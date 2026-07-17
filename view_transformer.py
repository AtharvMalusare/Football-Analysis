import numpy as np
import cv2

class ViewTransformer():
    def __init__(self):
        court_width = 68
        court_length = 23.32

        self.target_vertices = np.array([
            [0, court_width],
            [0, 0],
            [court_length, 0],
            [court_length, court_width]
        ], dtype=np.float32)

        self.default_pixel_vertices = np.array([
            [110, 1035],
            [265, 275],
            [910, 260],
            [1640, 915]
        ], dtype=np.float32)

        # Computing the homography matrix directly with OpenCV
        self.M, _ = cv2.findHomography(self.default_pixel_vertices, self.target_vertices)

    def transform_point(self, point):
        p = np.array([[point]], dtype=np.float32)  # shape
        transformed = cv2.perspectiveTransform(p, self.M)
        return transformed[0][0].tolist()

    def add_transformed_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():

                    position = track_info.get('position')
                    if position is None:
                        track_info['position_transformed'] = None
                        continue

                    track_info['position_transformed'] = self.transform_point(position)