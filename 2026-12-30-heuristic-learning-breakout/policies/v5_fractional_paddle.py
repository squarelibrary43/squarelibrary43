"""v5: 精确速度与挡板宽度修正。用坐标的小数部分计算球速，消除整数取整造成的预测抖动；
挡板变短后中心向左偏移，因此相应调整接球位置。连续 200 帧没有得分时，每次接球轮换一个小偏移，减少重复轨迹。"""

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
LEFT_WALL, RIGHT_WALL = 56, 200
PADDLE_Y = 177
CENTER = 9
OFFSETS = (0, -3, 3, -1, 1, -4, 4, 2, -2, 5, -5, 0, 3, -5, 1, -3, 4)


def predict_landing(x, y, vx, vy):
    if vy <= 0:
        return None
    t = max(0, PADDLE_Y + 0.5 - y) / vy
    raw = x + vx * t
    span = RIGHT_WALL - LEFT_WALL
    folded = (raw - LEFT_WALL) % (2 * span)
    if folded > span:
        folded = 2 * span - folded
    return LEFT_WALL + folded


class Policy:
    def reset(self):
        self.prev = None
        self.prev_paddle = None
        self.pv = 0
        self.progress = None
        self.stale = 0
        self.offset = 0
        self.returns = 0
        self.descending = False
        self.lives = None

    def act(self, ram, step):
        progress = (int(ram[76]), int(ram[77]))
        if progress != self.progress:
            self.progress = progress
            self.stale = 0
        else:
            self.stale += 1
        lives = int(ram[57])
        if self.lives is not None and lives < self.lives:
            # 失去生命后重新计时，避免连续放弃多个球。
            self.stale = 0
        self.lives = lives
        if ram[101] == 0:
            self.prev = None
            self.prev_paddle = None
            self.pv = 0
            self.descending = False
            return FIRE
        x = int(ram[99]) + int(ram[100]) / 256
        y = int(ram[101]) + int(ram[102]) / 256
        paddle_x = int(ram[72])
        center = CENTER - (2 if int(ram[108]) == 6 else 0)
        if self.prev_paddle is not None:
            self.pv = paddle_x - self.prev_paddle
        self.prev_paddle = paddle_x

        # 长时间无得分且还有多余生命：主动放弃这一球，重新发球打破循环。
        if self.stale >= 3000 and int(ram[57]) > 1:
            if y > 150:
                escape = 55 if x > 128 else 191
                if paddle_x < escape - 2:
                    return RIGHT
                if paddle_x > escape + 2:
                    return LEFT
                return NOOP

        target = x
        if self.prev is not None:
            vx, vy = x - self.prev[0], y - self.prev[1]
            if vy > 0:
                if not self.descending:
                    self.returns += 1
                    self.offset = OFFSETS[self.returns % len(OFFSETS)] if self.stale >= 200 else 0
                self.descending = True
                target = predict_landing(x, y, vx, vy)
            else:
                self.descending = False
        self.prev = (x, y)
        offset = self.offset * (0.6 if center < CENTER else 1)
        desired = min(191, max(55, target + offset - center))
        err = desired - paddle_x
        future = err - self.pv
        if err > 2:
            return RIGHT if self.pv <= err else NOOP
        if err < -2:
            return LEFT if -self.pv <= -err else NOOP
        if self.pv > 2:
            return LEFT
        if self.pv < -2:
            return RIGHT
        if future > 2:
            return RIGHT
        if future < -2:
            return LEFT
        return NOOP
