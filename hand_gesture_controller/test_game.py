# test_game.py
"""
Simple Pygame demo that accepts:
 - keyboard input (W,A,S,D, SPACE)
 - UDP text commands on 127.0.0.1:5050 (e.g. "FORWARD","LEFT","RIGHT","JUMP","STOP","BACKWARD")
This lets you test your hand_controller.py that sends keyboard events and/or UDP messages.
"""

import pygame
import threading
import socket
import queue
import sys
import time

# ---------- CONFIG ----------
WINDOW_W, WINDOW_H = 800, 600
FPS = 60
UDP_IP = "127.0.0.1"
UDP_PORT = 60000
USE_UDP_LISTENER = True
# ----------------------------

# Command queue pushed by UDP thread (and keyboard mapping)
cmd_q = queue.Queue()

# Mapping textual commands -> in-game actions
# The game expects strings: FORWARD, BACKWARD, LEFT, RIGHT, JUMP, STOP
# Keyboard mappings (for manual control) are W,S,A,D, SPACE
KEY_TO_CMD = {
    pygame.K_w: "FORWARD",
    pygame.K_s: "BACKWARD",
    pygame.K_a: "LEFT",
    pygame.K_d: "RIGHT",
    pygame.K_SPACE: "JUMP"
}

# UDP listener thread
def udp_listener(q, ip=UDP_IP, port=UDP_PORT):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((ip, port))
    except Exception as e:
        print(f"[UDP] Failed to bind {ip}:{port} - {e}")
        return
    sock.settimeout(0.5)
    print(f"[UDP] Listening on {ip}:{port}")
    while True:
        try:
            data, addr = sock.recvfrom(1024)
            if not data:
                continue
            cmd = data.decode("utf-8").strip()
            q.put(("udp", cmd))
        except socket.timeout:
            continue
        except Exception as e:
            print("[UDP] Err:", e)
            break
    sock.close()

# Simple player class
class Player:
    def __init__(self, x, y):
        self.w = 48
        self.h = 64
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 4.0
        self.on_ground = False
        self.color = (50, 150, 255)
        self.last_cmd = "STOP"
        self.ground_y = WINDOW_H - 80

    def apply_command(self, cmd):
        # Set velocities based on commands
        self.last_cmd = cmd
        if cmd == "LEFT":
            self.vx = -self.speed
        elif cmd == "RIGHT":
            self.vx = self.speed
        elif cmd == "FORWARD":  # we interpret FORWARD as move up / forward
            self.vy = -6.0
        elif cmd == "BACKWARD":
            self.vy = 6.0
        elif cmd == "JUMP":
            if self.on_ground:
                self.vy = -12.0
                self.on_ground = False
        elif cmd == "STOP":
            self.vx = 0.0
            # vy not zeroed to allow gravity effect if in air

    def update(self, dt):
        # Simple physics: gravity + friction
        gravity = 30.0  # px/s^2
        friction = 0.9

        # integrate velocity
        self.vy += gravity * dt
        self.x += self.vx
        self.y += self.vy * dt

        # ground collision
        if self.y >= self.ground_y:
            self.y = self.ground_y
            self.vy = 0.0
            self.on_ground = True
        else:
            self.on_ground = False

        # apply small friction to horizontal velocity
        self.vx *= friction

        # clamp inside window
        if self.x < 0: self.x = 0
        if self.x > WINDOW_W - self.w: self.x = WINDOW_W - self.w

    def draw(self, surf):
        pygame.draw.rect(surf, self.color, pygame.Rect(int(self.x), int(self.y - self.h), self.w, self.h))
        # draw a face/eyes indicating direction (simple visual)
        eye_y = int(self.y - self.h + 16)
        left_eye_x = int(self.x + 10)
        right_eye_x = int(self.x + self.w - 18)
        pygame.draw.circle(surf, (255,255,255), (left_eye_x, eye_y), 5)
        pygame.draw.circle(surf, (255,255,255), (right_eye_x, eye_y), 5)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Gesture Test Game - Keyboard + UDP")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 28)

    player = Player(WINDOW_W // 2, WINDOW_H - 80)

    # start UDP listener
    if USE_UDP_LISTENER:
        t = threading.Thread(target=udp_listener, args=(cmd_q, UDP_IP, UDP_PORT), daemon=True)
        t.start()

    running = True
    last_udp_time = 0.0
    udp_display = ""

    while running:
        dt = clock.tick(FPS) / 1000.0  # seconds since last frame

        # handle pygame events (keyboard + quit)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key in KEY_TO_CMD:
                    cmd = KEY_TO_CMD[event.key]
                    cmd_q.put(("kbd", cmd))

        # consume commands from queue (keyboard put by event loop, UDP put by thread)
        while not cmd_q.empty():
            source, cmd = cmd_q.get()
            # allow simple normalization
            cmd = cmd.strip().upper()
            if cmd in ("W", "A", "S", "D", " "):
                # ignore these raw chars if mistakenly sent
                continue

            # apply to player
            # Map FORWARD/BACKWARD/LEFT/RIGHT/JUMP/STOP
            if cmd == "FORWARD":
                player.apply_command("FORWARD")
            elif cmd == "BACKWARD":
                player.apply_command("BACKWARD")
            elif cmd == "LEFT":
                player.apply_command("LEFT")
            elif cmd == "RIGHT":
                player.apply_command("RIGHT")
            elif cmd == "JUMP":
                player.apply_command("JUMP")
            elif cmd == "STOP":
                player.apply_command("STOP")
            else:
                # ignore unknown commands but print
                print("[Game] Unknown cmd:", cmd)

            # for HUD
            udp_display = f"{source.upper()}: {cmd}"
            last_udp_time = time.time()

        # update player
        player.update(dt)

        # draw
        screen.fill((30, 30, 30))
        # ground
        pygame.draw.rect(screen, (80,200,80), (0, player.ground_y + 1, WINDOW_W, WINDOW_H - player.ground_y))
        player.draw(screen)

        # draw HUD
        hud = [
            f"Last Command: {player.last_cmd}",
            f"UDP / Keyboard status: {udp_display} (listening {UDP_IP}:{UDP_PORT})",
            "Controls: W A S D / SPACE  OR use gesture script (keyboard emulation + UDP).",
            "Press ESC to quit."
        ]
        for i, line in enumerate(hud):
            txt = font.render(line, True, (220,220,220))
            screen.blit(txt, (10, 10 + i * 24))

        pygame.display.flip()

    pygame.quit()
    print("Game exited.")

if __name__ == "__main__":
    main()
