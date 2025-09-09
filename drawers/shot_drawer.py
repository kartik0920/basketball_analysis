import cv2
import numpy as np


class ShotDrawer:
    """
    Professional shot drawer with enhanced visual styling and effects.
    """

    def __init__(self, team_1_color=(0, 255, 0), team_2_color=(0, 0, 255)):
        self.team_1_color = team_1_color
        self.team_2_color = team_2_color
        self.team_1_name = "TEAM 1"
        self.team_2_name = "TEAM 2"

        # Enhanced visual settings
        self.shot_display_duration = 120  # Longer display time
        self.scoreboard_alpha = 0.85  # Semi-transparent scoreboard

        # Color schemes
        self.bg_color = (20, 20, 20)  # Dark background
        self.accent_color = (255, 215, 0)  # Gold accent
        self.text_color = (255, 255, 255)  # White text
        self.shadow_color = (0, 0, 0)  # Black shadow

    def draw_rounded_rectangle(self, frame, pt1, pt2, color, thickness=-1, radius=15):
        """Draw a rounded rectangle."""
        x1, y1 = pt1
        x2, y2 = pt2

        # Draw main rectangle
        cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(frame, (x1, y1 + radius), (x2, y2 - radius), color, thickness)

        # Draw corner circles
        cv2.circle(frame, (x1 + radius, y1 + radius), radius, color, thickness)
        cv2.circle(frame, (x2 - radius, y1 + radius), radius, color, thickness)
        cv2.circle(frame, (x1 + radius, y2 - radius), radius, color, thickness)
        cv2.circle(frame, (x2 - radius, y2 - radius), radius, color, thickness)

    def draw_text_with_shadow(
        self, frame, text, position, font, scale, color, thickness
    ):
        """Draw text with shadow effect."""
        x, y = position
        # Draw shadow (offset by 2 pixels)
        cv2.putText(
            frame, text, (x + 2, y + 2), font, scale, self.shadow_color, thickness
        )
        # Draw main text
        cv2.putText(frame, text, (x, y), font, scale, color, thickness)

    def draw_professional_scoreboard(self, frame, shot_detector):
        """Draw a smaller professional-looking scoreboard on the right side."""
        frame_height, frame_width = frame.shape[:2]

        # Smaller scoreboard dimensions
        board_width = 250  # Reduced from 400
        board_height = 120  # Reduced from 180
        board_x = frame_width - board_width - 30  # Position on right side
        board_y = 30

        # Create semi-transparent overlay
        overlay = frame.copy()

        # Draw main scoreboard background
        self.draw_rounded_rectangle(
            overlay,
            (board_x, board_y),
            (board_x + board_width, board_y + board_height),
            self.bg_color,
            -1,
            15,  # Smaller radius
        )

        # Draw border
        self.draw_rounded_rectangle(
            overlay,
            (board_x, board_y),
            (board_x + board_width, board_y + board_height),
            self.accent_color,
            2,  # Thinner border
            15,
        )

        # Apply transparency
        cv2.addWeighted(
            overlay, self.scoreboard_alpha, frame, 1 - self.scoreboard_alpha, 0, frame
        )

        # Title
        title_text = "SHOTS"  # Shorter title
        title_font_scale = 0.6  # Smaller font
        title_thickness = 2  # Thinner
        (title_width, title_height), _ = cv2.getTextSize(
            title_text, cv2.FONT_HERSHEY_DUPLEX, title_font_scale, title_thickness
        )
        title_x = board_x + (board_width - title_width) // 2
        title_y = board_y + 25

        self.draw_text_with_shadow(
            frame,
            title_text,
            (title_x, title_y),
            cv2.FONT_HERSHEY_DUPLEX,
            title_font_scale,
            self.accent_color,
            title_thickness,
        )

        # Team scores
        team1_score = shot_detector.team_shots.get(1, 0)
        team2_score = shot_detector.team_shots.get(2, 0)

        # Team 1
        team1_y = board_y + 50
        self.draw_text_with_shadow(
            frame,
            f"{self.team_1_name}:",
            (board_x + 15, team1_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,  # Smaller font
            self.team_1_color,
            2,
        )

        score1_text = f"{team1_score}"
        score1_x = board_x + board_width - 50
        self.draw_text_with_shadow(
            frame,
            score1_text,
            (score1_x, team1_y),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,  # Smaller font
            self.team_1_color,
            3,
        )

        # Team 2
        team2_y = board_y + 80
        self.draw_text_with_shadow(
            frame,
            f"{self.team_2_name}:",
            (board_x + 15, team2_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,  # Smaller font
            self.team_2_color,
            2,
        )

        score2_text = f"{team2_score}"
        score2_x = board_x + board_width - 50
        self.draw_text_with_shadow(
            frame,
            score2_text,
            (score2_x, team2_y),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,  # Smaller font
            self.team_2_color,
            3,
        )

        # Separator line
        line_y = board_y + 65
        cv2.line(
            frame,
            (board_x + 15, line_y),
            (board_x + board_width - 15, line_y),
            self.accent_color,
            1,
        )

        # Total shots
        total_shots = team1_score + team2_score
        total_text = f"TOTAL: {total_shots}"
        total_y = board_y + 105
        (total_width, _), _ = cv2.getTextSize(
            total_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        total_x = board_x + (board_width - total_width) // 2

        self.draw_text_with_shadow(
            frame,
            total_text,
            (total_x, total_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,  # Smaller font
            self.text_color,
            1,
        )

    def draw_player_stats_panel(self, frame, shot_detector):
        """Draw player statistics panel below the scoreboard on the right side."""
        if not shot_detector.player_shots:
            return

        frame_height, frame_width = frame.shape[:2]

        # Panel dimensions - smaller and positioned below scoreboard
        panel_width = 250  # Same width as scoreboard
        panel_height = min(180, 40 + len(shot_detector.player_shots) * 25)
        panel_x = frame_width - panel_width - 30  # Same x as scoreboard
        panel_y = 170  # Below scoreboard (30 + 120 + 20 margin)

        # Create semi-transparent overlay
        overlay = frame.copy()
        self.draw_rounded_rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.bg_color,
            -1,
            15,
        )
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        # Border
        self.draw_rounded_rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.accent_color,
            2,
            15,
        )

        # Title
        title_text = "PLAYERS"  # Shorter title
        title_y = panel_y + 25
        (title_width, _), _ = cv2.getTextSize(
            title_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 2
        )
        title_x = panel_x + (panel_width - title_width) // 2

        self.draw_text_with_shadow(
            frame,
            title_text,
            (title_x, title_y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,  # Smaller font
            self.accent_color,
            2,
        )

        # Player stats
        sorted_players = sorted(
            shot_detector.player_shots.items(), key=lambda x: x[1], reverse=True
        )

        for i, (player_id, shots) in enumerate(sorted_players[:5]):  # Top 5 players
            y_pos = title_y + 25 + (i * 25)  # Smaller spacing

            # Player text
            player_text = f"P{player_id}"  # Shorter format
            shots_text = f"{shots}"

            # Draw player name
            self.draw_text_with_shadow(
                frame,
                player_text,
                (panel_x + 15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,  # Smaller font
                self.text_color,
                1,
            )

            # Draw shots count (right aligned)
            (shots_width, _), _ = cv2.getTextSize(
                shots_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 2
            )
            shots_x = panel_x + panel_width - shots_width - 15

            self.draw_text_with_shadow(
                frame,
                shots_text,
                (shots_x, y_pos),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,  # Smaller font
                self.accent_color,
                2,
            )

    def draw(self, video_frames, shot_events, shot_detector):
        """
        Draw enhanced shot events and statistics with professional styling.
        NO middle screen animations - removed shot celebration.
        """
        if not video_frames:
            return video_frames

        output_frames = []

        for frame_idx, frame in enumerate(video_frames):
            if frame is None:
                continue

            frame = frame.copy()

            # Draw professional scoreboard on right side
            self.draw_professional_scoreboard(frame, shot_detector)

            # Draw player statistics panel below scoreboard
            self.draw_player_stats_panel(frame, shot_detector)

            # NO shot celebration animation in middle - removed this section

            output_frames.append(frame)

        return output_frames
