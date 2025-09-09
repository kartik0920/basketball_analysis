from .utils import draw_square


class HoopDrawer:
    def draw(self, video_frames, tracks):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            hoop_track = tracks[frame_num]

            for (
                hoop
            ) in hoop_track.values():  # Use .values() to get actual dict with bbox
                frame = draw_square(frame, hoop["bbox"])

            output_video_frames.append(
                frame
            )  # Append frame once per frame, not inside loop

        return output_video_frames
