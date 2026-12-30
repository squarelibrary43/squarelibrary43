"""v2: 稳定速度估计。观察到球的 y 每帧位移在 1 和 2 之间交替（平均 1.5），
只看相邻两帧会让预测落点来回跳，挡板跟着左右抖。改成用最近 3 帧的位移平均来估速度。"""

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
LEFT_WALL, RIGHT_WALL = 56, 200
PADDLE_Y = 177
CENTER = 9


def predict_landing(x, y, vx, vy):
    if vy <= 0:
        return None
    t = (PADDLE_Y - y) / vy
    raw = x + vx * t
    span = RIGHT_WALL - LEFT_WALL
    folded = (raw - LEFT_WALL) % (2 * span)
    if folded > span:
        folded = 2 * span - folded
    return LEFT_WALL + folded


class Policy:
    def reset(self):
        self.hist = []

    def act(self, ram, step):
        if ram[101] == 0:
            self.hist = []
            return FIRE
        ball_x, ball_y, paddle_x = int(ram[99]), int(ram[101]), int(ram[72])
        self.hist.append((ball_x, ball_y))
        if len(self.hist) > 3:
            self.hist.pop(0)
        target = ball_x
        if len(self.hist) == 3:
            (x0, y0), _, (x2, y2) = self.hist
            vx = (x2 - x0) / 2
            vy = (y2 - y0) / 2
            landing = predict_landing(ball_x, ball_y, vx, vy)
            if landing is not None:
                target = landing
        if target > paddle_x + CENTER + 2:
            return RIGHT
        if target < paddle_x + CENTER - 2:
            return LEFT
        return NOOP
