# score_detection/score_detector.py

def is_ball_in_hoop(ball_bbox, hoop_bbox):
    bx1, by1, bx2, by2 = ball_bbox
    hx1, hy1, hx2, hy2 = hoop_bbox

    inter_x1 = max(bx1, hx1)
    inter_y1 = max(by1, hy1)
    inter_x2 = min(bx2, hx2)
    inter_y2 = min(by2, hy2)

    if inter_x2 > inter_x1 and inter_y2 > inter_y1:
        return True
    return False


class ScoreKeeper:
    def __init__(self):
        self.team_scores = {1: 0, 2: 0}
        self.player_scores = {}
        self.scored_last_frame = False

    def update_score(self, player_id, team_id):
        if player_id == -1 or team_id == -1:
            return
        self.team_scores[team_id] += 1
        if player_id not in self.player_scores:
            self.player_scores[player_id] = 0
        self.player_scores[player_id] += 1
