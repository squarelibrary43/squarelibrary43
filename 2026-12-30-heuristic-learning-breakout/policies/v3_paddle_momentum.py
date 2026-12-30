"""v3: 处理挡板惯性。挡板有加速和滑行：按住方向会越来越快，松开后还会滑几步。
之前的版本到了目标附近还在按方向键，结果左右来回冲过头，球擦着挡板边漏掉。
这一版用最近两帧挡板位移估计速度，预测“下一帧挡板会停在哪”，再决定加速、刹车或松手。
速度估计仍用 v2 的两帧平均。"""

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
        self.prev_paddle = None
        self.pv = 0

    def act(self, ram, step):
        if ram[101] == 0:
            self.hist = []
            self.prev_paddle = None
            return FIRE
        ball_x, ball_y, paddle_x = int(ram[99]), int(ram[101]), int(ram[72])
        if self.prev_paddle is not None:
            self.pv = paddle_x - self.prev_paddle
        self.prev_paddle = paddle_x
        self.hist.append((ball_x, ball_y))
        if len(self.hist) > 3:
            self.hist.pop(0)
        target = ball_x
        if len(self.hist) == 3:
            (x0, y0), _, (x2, y2) = self.hist
            landing = predict_landing(ball_x, ball_y, (x2 - x0) / 2, (y2 - y0) / 2)
            if landing is not None:
                target = landing
        # 误差：希望 paddle_x + CENTER == target
        err = target - (paddle_x + CENTER)
        # 假设下一步速度大致延续，看滑行后离目标多远
        future = err - self.pv
        if err > 3:
            return RIGHT if self.pv <= err else NOOP
        if err < -3:
            return LEFT if -self.pv <= -err else NOOP
        # 已经接近目标：速度大就反向刹车
        if self.pv > 2:
            return LEFT
        if self.pv < -2:
            return RIGHT
        if future > 3:
            return RIGHT
        if future < -3:
            return LEFT
        return NOOP
