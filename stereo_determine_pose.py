import cv2
import numpy as np
import math
import time
from scipy.spatial.transform import Rotation as Rot

if __package__:
    from . import config
    from . import camera
    from . import vision_helper
    from . import determine_pose
else:
    import config
    import camera
    import vision_helper
    import determine_pose
import os


class stereo_determine_pose(determine_pose.determine_pose):
    def __init__(self, left_camera_name, right_camera_name, width_left=config.CAMERA_WIDTH, height_left=config.CAMERA_HEIGHT, width_right=config.CAMERA_WIDTH, height_right=config.CAMERA_HEIGHT):

        base_dir = os.path.dirname(os.path.abspath(__file__))

        if width_left != width_right or height_left != height_right:
            print("Nie można użyć różnych rozdzielczości dla kamer lewego i prawego.")
            return

        self.camera = camera.Camera(left_camera_name, width_left, height_left, position=camera.position.LEFT)
        self.camera_right = camera.Camera(right_camera_name, width_right, height_right, position=camera.position.RIGHT)

        if not self.camera.is_ready() or not self.camera_right.is_ready():
            print("Nie można uruchomić kamery. Sprawdź połączenie i konfigurację.")
            return

        self.camera_matrix_left = self.camera.get_camera_matrix()
        self.dist_coeffs = self.camera.get_dist_coeffs()

        self.camera_matrix_right = self.camera_right.get_camera_matrix()
        self.dist_coeffs_right = self.camera_right.get_dist_coeffs()

        self.stereo_R = np.load(f"{base_dir}\\{config.calib_results_path}\\stereo\\{vision_helper.merge_camera_name(self.camera.get_name(), self.camera_right.get_name())}\\R.npy")
        self.stereo_T = np.load(f"{base_dir}\\{config.calib_results_path}\\stereo\\{vision_helper.merge_camera_name(self.camera.get_name(), self.camera_right.get_name())}\\T.npy")

        self.projection_matrix_left = self.camera_matrix_left @ np.hstack((np.eye(3), np.zeros((3, 1))))
        self.projection_matrix_right = self.camera_matrix_right @ np.hstack((self.stereo_R, self.stereo_T))

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT)
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict)
        self.marker_length = config.detected_marker_size_mm
        self.scale_factor = self.camera.get_scale_factor()
        self.name = self.camera.get_name()

        self.criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

    def get_name(self):
        return f"{self.camera.get_name()}-{self.camera_right.get_name()}"

    def is_ready(self):
        return self.camera.is_ready() and self.camera_right.is_ready()

    def disconnect(self):
        self.camera.__del__()
        self.camera_right.__del__()
    def __del__(self):
        self.disconnect()

    def find_markers(self, default_corrections):
        frame_left = self.camera.get_frame()
        frame_right = self.camera_right.get_frame()
        if frame_left is None or frame_right is None:
            print("Nie można pobrać klatki z kamery.")
            return None, (frame_left, frame_right)
        
        gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
        inv_gray_left = cv2.bitwise_not(gray_left)

        gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
        inv_gray_right = cv2.bitwise_not(gray_right)

        corners_left, ids_left, _ = self.detector.detectMarkers(inv_gray_left)
        corners_right, ids_right, _ = self.detector.detectMarkers(inv_gray_right)

        for c in corners_left:
            cv2.cornerSubPix(
                inv_gray_left,
                c,
                (5,5),
                (-1,-1),
                self.criteria
            )

        if ids_left is None or ids_right is None: 
            frame_left_resized = cv2.resize(frame_left, None, fx=self.scale_factor, fy=self.scale_factor)
            frame_right_resized = cv2.resize(frame_right, None, fx=self.scale_factor, fy=self.scale_factor)
            return None, (frame_left_resized, frame_right_resized)

        found_markers = {}

        ids_left_flat = ids_left.flatten()
        ids_right_flat = ids_right.flatten()
        common_ids = set(ids_left_flat) & set(ids_right_flat)

        if not common_ids:
            frame_left_resized = cv2.resize(frame_left, None, fx=self.scale_factor, fy=self.scale_factor)
            frame_right_resized = cv2.resize(frame_right, None, fx=self.scale_factor, fy=self.scale_factor)
            return None, (frame_left_resized, frame_right_resized)
        
        for marker_id in common_ids:
            left_index = np.where(ids_left_flat == marker_id)[0][0]
            right_index = np.where(ids_right_flat == marker_id)[0][0]

            left_corners = corners_left[left_index][0]
            right_corners = corners_right[right_index][0]

            points_4d = cv2.triangulatePoints(
                self.projection_matrix_left,
                self.projection_matrix_right,
                left_corners.T,
                right_corners.T
            )

            points_3d = points_4d[:3] / points_4d[3]
            center_3d = np.mean(points_3d, axis=1)

            p0 = points_3d[:, 0]
            p1 = points_3d[:, 1]
            p2 = points_3d[:, 2]
            p3 = points_3d[:, 3]

            x_axis = p1 - p0
            x_axis /= np.linalg.norm(x_axis)

            # Match estimatePoseSingleMarkers: corners are top-left, top-right,
            # bottom-right, bottom-left; marker +Y points up and +Z out of it.
            y_axis = p0 - p3
            y_axis /= np.linalg.norm(y_axis)

            z_axis = np.cross(x_axis, y_axis)
            z_axis /= np.linalg.norm(z_axis)

            y_axis = np.cross(z_axis, x_axis)

            R_marker = np.column_stack((x_axis, y_axis, z_axis))
            quality_rvec, _ = cv2.Rodrigues(R_marker)
            quality = vision_helper.calculate_marker_quality(
                left_corners,
                frame_left.shape,
                self.camera_matrix_left,
                self.dist_coeffs,
                quality_rvec,
                center_3d.reshape(3, 1),
                self.marker_length,
            )

            if default_corrections:
                R_marker = vision_helper.get_default_correction(marker_id, R_marker)

            #X: czerwony
            #Y: zielony
            #Z: niebieski
            center_left = center_3d.reshape(3, 1)
            rvec_left, _ = cv2.Rodrigues(R_marker)
            cv2.drawFrameAxes(
                frame_left,
                self.camera_matrix_left,
                self.dist_coeffs,
                rvec_left,
                center_left,
                self.marker_length,
            )

            center_right = self.stereo_R @ center_3d + self.stereo_T.reshape(3)
            R_marker_right = self.stereo_R @ R_marker
            rvec_right, _ = cv2.Rodrigues(R_marker_right)
            cv2.drawFrameAxes(
                frame_right,
                self.camera_matrix_right,
                self.dist_coeffs_right,
                rvec_right,
                center_right.reshape(3, 1),
                self.marker_length,
            )
            
            cv2.aruco.drawDetectedMarkers(frame_left, [corners_left[left_index]])
            cv2.aruco.drawDetectedMarkers(frame_right, [corners_right[right_index]])
            vision_helper.draw_marker_id(frame_left, corners_left[left_index], marker_id)
            vision_helper.draw_marker_id(frame_right, corners_right[right_index], marker_id)

            found_markers[marker_id] = {
                "qr_tvec": center_3d,
                "qr_R": R_marker,
                "qr_id": int(marker_id),
                **quality,
            }

        frame_left_resized = cv2.resize(frame_left, None, fx=self.scale_factor, fy=self.scale_factor)
        frame_right_resized = cv2.resize(frame_right, None, fx=self.scale_factor, fy=self.scale_factor)
        return found_markers, (frame_left_resized, frame_right_resized)
