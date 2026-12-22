"""In-session ChArUco capture. Keep board coordinates only."""

import cv2
import numpy as np

from ..core.calibration import calibrate_intrinsics, detect_charuco


def board():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((7, 5), 0.03, 0.022, dictionary)


def printable_board():
    gray = board().generateImage((2320, 1720), marginSize=110)
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Unable to generate calibration pattern")
    return encoded.tobytes()


class BoardCapture:
    def __init__(self):
        self.board = board()
        self.size = None
        self.views = []
        self.result = None

    def update(self, frame):
        size = frame.shape[1], frame.shape[0]
        if self.size and size != self.size:
            raise ValueError("Resolution changed during calibration")
        self.size = size
        corners = detect_charuco(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.board)
        note = "Show at least twelve board corners"
        if corners is not None and len(corners[1]) >= 12:
            pixels, ids = corners
            ids = ids.flatten()
            pixels = pixels.reshape(-1, 2)
            note = "Move or tilt the board"
            if self._distinct(ids, pixels):
                self.views.append((ids.copy(), pixels.copy()))
                note = "Captured. Move or tilt the board"
                if len(self.views) >= 8:
                    result = self._solve()
                    if result and result.unlocks_stream and self._plausible(result.K):
                        self.result = result.to_json()
                        note = "Lens calibrated"
                    else:
                        note = "Vary angle and distance for a better fit"
                        if len(self.views) >= 16:
                            self.views.pop(0)
        return {
            "views": len(self.views),
            "note": note,
            "ready": self.result is not None,
            "error_px": self.result["reproj_error_px"] if self.result else None,
        }

    def _plausible(self, K):
        w, h = self.size
        return (
            0 < K[0, 2] < w
            and 0 < K[1, 2] < h
            and 0.6 < K[0, 0] / K[1, 1] < 1.6
            and 0.25 * w < K[0, 0] < 5 * w
        )

    def _distinct(self, ids, pixels):
        for old_ids, old_pixels in self.views:
            common, a, b = np.intersect1d(ids, old_ids, return_indices=True)
            if len(common) >= 6 and np.median(
                np.linalg.norm(pixels[a] - old_pixels[b], axis=1)
            ) < 0.045 * min(self.size):
                return False
        return True

    def _solve(self):
        world = self.board.getChessboardCorners()
        try:
            return calibrate_intrinsics(
                [world[i] for i, _ in self.views], [p for _, p in self.views], self.size
            )
        except ValueError:
            return None
