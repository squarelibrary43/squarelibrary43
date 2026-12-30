"""v0: 挡板追球。球在哪，挡板就往哪边挪。"""

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3


class Policy:
    def reset(self):
        pass

    def act(self, ram, step):
        if ram[101] == 0:  # 球不在场上：发球
            return FIRE
        ball_x = int(ram[99])
        paddle_x = int(ram[72])
        if ball_x > paddle_x + 9 + 2:
            return RIGHT
        if ball_x < paddle_x + 9 - 2:
            return LEFT
        return NOOP
