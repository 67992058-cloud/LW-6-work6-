
import cv2
import pygame
import numpy as np
from ultralytics import YOLO
import sys

pygame.init()

# GAME SETTINGS
WIDTH = 1100
HEIGHT = 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("POSE CHALLENGE")

clock = pygame.time.Clock()

WHITE = (255, 255, 255)
BLACK = (20, 25, 35)
BLUE = (40, 100, 200)
GREEN = (50, 220, 120)
RED = (230, 70, 70)
GRAY = (100, 110, 125)

title_font = pygame.font.SysFont("Arial", 38, bold=True)
font = pygame.font.SysFont("Arial", 25, bold=True)
small_font = pygame.font.SysFont("Arial", 19)

# CAMERA
CAMERA_URL = "http://10.90.107.178:81/stream"
camera = cv2.VideoCapture(CAMERA_URL)

# YOLO MODEL
model = YOLO("yolo11n-pose.pt")

# GAME DATA
score = 0
level = 0
completed = False
camera_ok = False
match_count = 0

# COCO KEYPOINT CONNECTIONS
connections = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]

# COCO KEYPOINT INDEX:
# 5 left shoulder, 6 right shoulder
# 7 left elbow, 8 right elbow
# 9 left wrist, 10 right wrist
# 11 left hip, 12 right hip
# 13 left knee, 14 right knee
# 15 left ankle, 16 right ankle

poses = [
    "RAISE BOTH HANDS",
    "T-POSE",
    "RAISE LEFT KNEE",
    "RAISE RIGHT KNEE"
]

points_needed = [10, 20, 30, 40]

# Read camera frame
def get_camera_frame():
    global camera_ok

    success, frame = camera.read()

    if success:
        camera_ok = True
        return frame

    camera_ok = False
    return None


# Draw skeleton on camera frame
def draw_skeleton(frame, keypoints):
    for a, b in connections:
        x1, y1 = keypoints[a]
        x2, y2 = keypoints[b]

        cv2.line(frame, (int(x1), int(y1)),
                 (int(x2), int(y2)), (0, 255, 0), 3)

    for x, y in keypoints:
        cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)


# Check target pose
def check_pose(k):
    ls = k[5]
    rs = k[6]
    lw = k[9]
    rw = k[10]
    lh = k[11]
    rh = k[12]
    lk = k[13]
    rk = k[14]

    if level == 0:
        return lw[1] < ls[1] and rw[1] < rs[1]

    if level == 1:
        left_ok = abs(lw[1] - ls[1]) < 45
        right_ok = abs(rw[1] - rs[1]) < 45
        return left_ok and right_ok

    if level == 2:
        return lk[1] < lh[1] - 30

    if level == 3:
        return rk[1] < rh[1] - 30

    return False


# MAIN GAME LOOP
running = True
camera_frame = None

while running:

    screen.fill(BLACK)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.MOUSEBUTTONDOWN:
            if completed:
                level += 1
                completed = False
                match_count = 0

    # TITLE
    title = title_font.render("POSE CHALLENGE", True, WHITE)
    screen.blit(title, (390, 20))

    # SCORE
    score_text = font.render("SCORE: " + str(score), True, GREEN)
    screen.blit(score_text, (40, 100))

    # LEVEL
    level_text = font.render(
        "LEVEL: " + str(min(level + 1, len(poses))),
        True, WHITE
    )
    screen.blit(level_text, (900, 100))

    # TARGET PANEL
    pygame.draw.rect(screen, BLUE, (30, 160, 340, 450))

    target_title = font.render("TARGET POSE", True, WHITE)
    screen.blit(target_title, (105, 185))

    if level < len(poses):
        target_text = small_font.render(poses[level], True, WHITE)
        screen.blit(target_text, (65, 245))

        points_text = small_font.render(
            "Points: " + str(points_needed[level]),
            True, WHITE
        )
        screen.blit(points_text, (65, 290))
    else:
        target_text = font.render("YOU WIN!", True, GREEN)
        screen.blit(target_text, (125, 300))

    # CAMERA PANEL
    frame = get_camera_frame()

    if frame is not None and level < len(poses):

        results = model(
            frame,
            imgsz=320,
            conf=0.4,
            verbose=False
        )

        if results[0].keypoints is not None and len(results[0].keypoints) > 0:

            xy = results[0].keypoints.xy.cpu().numpy()

            if len(xy) > 0:
                keypoints = xy[0]

                confidence = results[0].keypoints.conf

                if confidence is not None:
                    conf = confidence[0].cpu().numpy()
                    valid = np.all(conf[[5, 6, 9, 10, 11, 12, 13, 14]] > 0.3)
                else:
                    valid = False

                if valid:
                    draw_skeleton(frame, keypoints)

                    if not completed and check_pose(keypoints):
                        match_count += 1
                    else:
                        match_count = 0

                    # Require several consecutive matching frames
                    if match_count >= 5 and not completed:
                        score += points_needed[level]
                        completed = True

        # Display camera
        frame = cv2.resize(frame, (640, 420))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = np.rot90(frame)
        camera_surface = pygame.surfarray.make_surface(frame)

        screen.blit(camera_surface, (420, 165))

    else:
        camera_message = small_font.render(
            "Cannot connect to camera",
            True, RED
        )
        screen.blit(camera_message, (580, 350))

    # STATUS
    if completed:
        status = font.render("CORRECT! WELL DONE!", True, GREEN)
        screen.blit(status, (420, 610))

        button = pygame.Rect(800, 600, 240, 55)
        pygame.draw.rect(screen, GREEN, button)

        next_text = small_font.render("NEXT LEVEL", True, BLACK)
        screen.blit(next_text, (850, 615))

    elif level < len(poses):
        status = small_font.render(
            "Copy the target pose. Take your time!",
            True, WHITE
        )
        screen.blit(status, (420, 610))

    else:
        status = font.render("GAME COMPLETED!", True, GREEN)
        screen.blit(status, (420, 610))

    pygame.display.update()
    clock.tick(15)

camera.release()
pygame.quit()
sys.exit()
