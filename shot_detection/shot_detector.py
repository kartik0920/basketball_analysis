import numpy as np
import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort  # lightweight tracker
from collections import defaultdict


class ShotDetector:
    def __init__(self, hoop_margin=30, history_len=20):
        # self.tracker = Sort(max_age=30, n_init=3, iou_threshold=0.3)
        self.team_shots = defaultdict(int)  # {team_id: shot_count}
        self.player_shots = defaultdict(int)
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,  # this replaces min_hits
            nms_max_overlap=1.0,
            max_cosine_distance=0.2,
            nn_budget=None,
        )
        self.shot_events = []
        self.team_shots = {1: 0, 2: 0}
        self.hoop_margin = hoop_margin
        self.history_len = history_len
        self.ball_tracks = {}  # {track_id: [(x,y), ...]}
        self.shot_results = []  # (frame_idx, track_id, "make"/"miss")

    def bbox_center(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def fit_parabola(self, points):
        """Fit quadratic curve to points (x,y). Return coeffs a,b,c for y=ax^2+bx+c"""
        if len(points) < 5:
            return None
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        coeffs = np.polyfit(xs, ys, 2)
        return coeffs  # a, b, c

    def parabola_intersects_hoop(self, coeffs, hoop_box):
        """Check if parabola y=ax^2+bx+c passes through hoop bbox"""
        if coeffs is None:
            return False
        a, b, c = coeffs
        x1, y1, x2, y2 = hoop_box
        # sample x positions across hoop bbox
        xs = np.linspace(x1, x2, num=20)
        ys = a * xs**2 + b * xs + c
        for x, y in zip(xs, ys):
            if x1 <= x <= x2 and y1 - self.hoop_margin <= y <= y2 + self.hoop_margin:
                return True
        return False

    def process_frame(self, frame, frame_idx, detections, hoop_boxes):
        """
        detections: list of (bbox[x1,y1,x2,y2], conf, label)
        hoop_boxes: list of hoop bounding boxes
        """
        # prepare SORT detections
        sort_dets = []
        for box, conf, label in detections:
            if label != "ball":
                continue
            x1, y1, x2, y2 = box
            sort_dets.append([x1, y1, x2, y2, conf])

        tracks = self.tracker.update(np.array(sort_dets)) if sort_dets else []

        # update ball track history
        for tr in tracks:
            x1, y1, x2, y2, track_id = tr.astype(int)
            center = self.bbox_center((x1, y1, x2, y2))
            if track_id not in self.ball_tracks:
                self.ball_tracks[track_id] = []
            self.ball_tracks[track_id].append(center)
            if len(self.ball_tracks[track_id]) > self.history_len:
                self.ball_tracks[track_id].pop(0)

            # analyze trajectory when enough history
            if len(self.ball_tracks[track_id]) >= 6:
                coeffs = self.fit_parabola(self.ball_tracks[track_id])
                for hoop in hoop_boxes:
                    if self.parabola_intersects_hoop(coeffs, hoop):
                        # downward motion?
                        if (
                            self.ball_tracks[track_id][-1][1]
                            > self.ball_tracks[track_id][-2][1]
                        ):
                            self.shot_results.append((frame_idx, track_id, "make"))
                        else:
                            self.shot_results.append((frame_idx, track_id, "miss"))

        return self.shot_results, hoop_boxes, tracks

    def detect_shots_in_video(
        self,
        ball_tracks,
        hoop_track,
        ball_aquisition,
        player_assignment,
        video_frames,
    ):
        """
        High-level wrapper to loop through video and run shot detection
        """
        all_events = []
        for frame_idx, frame in enumerate(video_frames):
            # convert ball_tracks[frame_idx] to detections
            detections = []
            if frame_idx in ball_tracks:
                for det in ball_tracks[frame_idx]:
                    # expected det format: (bbox, conf, label)
                    detections.append(det)

            if frame_idx < len(hoop_track):
                hoop_boxes = hoop_track[frame_idx]
            else:
                hoop_boxes = []

            results, _, _ = self.process_frame(frame, frame_idx, detections, hoop_boxes)
            for fidx, track_id, res in results:
                # figure out which team had ball when shot was taken
                team = None
                if fidx in ball_aquisition and track_id in ball_aquisition[fidx]:
                    player_id = ball_aquisition[fidx][track_id]
                    team = player_assignment.get(player_id, None)

                event = {
                    "frame": fidx,
                    "track_id": track_id,
                    "result": res,
                    "team": team,
                }
                all_events.append(event)

                if team in self.team_shots:
                    self.team_shots[team] += 1

                if fidx in ball_aquisition:
                    # find which player took the shot
                    poss_map = ball_aquisition[fidx]
                    for pid, _ in poss_map.items():
                        if player_assignment.get(pid) == team:
                            self.player_shots[pid] += 1

        self.shot_events = all_events
        return all_events
