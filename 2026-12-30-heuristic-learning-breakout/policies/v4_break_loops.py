"""v4: 打破循环。长时间没有砖块被打掉时，球可能在挡板和空墙之间重复同一条轨迹。
这一版监视砖块内存和得分，若 300 帧没有变化，就在每次接球前轮换挡板偏移，改变反弹路线。
移动控制沿用 v3b：逐帧估计球速，并考虑挡板惯性。"""

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
LEFT_WALL, RIGHT_WALL = 56, 200
PADDLE_Y = 177
CENTER = 9
OFFSETS = (0, -5, 5, -3, 3, -6, 6, -2, 4, -4, 2)


def predict_landing(x, y, vx, vy):
    if vy <= 0:
        return None
    t = max(0, PADDLE_Y - y) / vy
    raw = x + vx * t
    span = RIGHT_WALL - LEFT_WALL
    folded = (raw - LEFT_WALL) % (2 * span)
    if folded > span:
        folded = 2 * span - folded
    return LEFT_WALL + folded


class Policy:
    def reset(self):
        self.hist = []
        self.prev_paddle = None
        self.pv = 0
        self.progress = None
        self.stale = 0
        self.offset = 0
        self.changes = 0

    def act(self, ram, step):
        progress = (bytes(ram[0:30]), bytes(ram[84:86]))
        if progress != self.progress:
            self.progress = progress
            self.stale = 0
        else:
            self.stale += 1
        if ram[101] == 0:
            self.hist = []
            self.prev_paddle = None
            self.pv = 0
            return FIRE
        ball_x, ball_y, paddle_x = int(ram[99]), int(ram[101]), int(ram[72])
        if self.prev_paddle is not None:
            self.pv = paddle_x - self.prev_paddle
        self.prev_paddle = paddle_x
        self.hist.append((ball_x, ball_y))
        if len(self.hist) > 3:
            self.hist.pop(0)
        target = ball_x
        if len(self.hist) >= 2:
            (x1, y1), (x2, y2) = self.hist[-2:]
            vx, vy = x2 - x1, y2 - y1
            if vy > 0 and len(self.hist) == 3 and y1 <= self.hist[0][1]:
                if self.stale >= 300:
                    self.changes += 1
                    self.offset = OFFSETS[1 + (self.changes - 1) % (len(OFFSETS) - 1)]
                else:
                    self.offset = 0
            landing = predict_landing(ball_x, ball_y, vx, vy)
            if landing is not None:
                target = landing + self.offset
        # 挡板不能越过两侧边界，目标限制在可达范围内
        target = min(191 + CENTER, max(55 + CENTER, target))
        err = target - (paddle_x + CENTER)
        future = err - self.pv
        if err > 3:
            return RIGHT if self.pv <= err else NOOP
        if err < -3:
            return LEFT if -self.pv <= -err else NOOP
        if self.pv > 2:
            return LEFT
        if self.pv < -2:
            return RIGHT
        if future > 3:
            return RIGHT
        if future < -3:
            return LEFT
        return NOOP
