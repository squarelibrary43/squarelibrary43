"""v1: 预测落点。球往下飞时，按当前速度往前推，碰到左右墙就折返，算出球到达挡板高度时的 x，提前过去等。"""

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
LEFT_WALL, RIGHT_WALL = 56, 200   # 球心 x（RAM 99）在两侧墙反弹的位置
PADDLE_Y = 177                    # 球到达挡板时的 y（RAM 101）
CENTER = 9                        # 挡板中心对准球时，RAM 99 - RAM 72 的值


def predict_landing(x, y, vx, vy):
    """把球按 (vx, vy) 直线推进到挡板高度，左右墙做镜面折返。"""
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
        self.prev = None

    def act(self, ram, step):
        if ram[101] == 0:
            self.prev = None
            return FIRE
        ball_x, ball_y, paddle_x = int(ram[99]), int(ram[101]), int(ram[72])
        target = ball_x
        if self.prev is not None:
            vx = ball_x - self.prev[0]
            vy = ball_y - self.prev[1]
            landing = predict_landing(ball_x, ball_y, vx, vy)
            if landing is not None:
                target = landing
        self.prev = (ball_x, ball_y)
        if target > paddle_x + CENTER + 2:
            return RIGHT
        if target < paddle_x + CENTER - 2:
            return LEFT
        return NOOP
