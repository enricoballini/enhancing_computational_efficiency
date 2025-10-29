import torch


class CustomActivationFunction(torch.nn.Module):
    """like hardtanh but with three differnt slopes in the non-constant region"""

    def __init__(self):
        super(CustomActivationFunction, self).__init__()
        self.xa = 0
        self.xb = 0.1
        self.xc = 0.9
        self.xd = 1

        self.ya = 0
        self.yb = 0.1
        self.yc = 0.9
        self.yd = 1

        self.slope_ab = (self.yb - self.ya) / (self.xb - self.xa)
        self.slope_bc = (self.yc - self.yb) / (self.xc - self.xb)
        self.slope_cd = (self.yd - self.yc) / (self.xd - self.xc)

    def forward(self, x):

        out = torch.zeros_like(x)

        out += self.ya * torch.le(x, self.xa)  # -inf, a

        out += (self.ya + self.slope_ab * (x - self.xa)) * torch.logical_and(
            torch.gt(x, self.xa), torch.le(x, self.xb)
        )  # a, b

        out += (self.yb + self.slope_bc * (x - self.xb)) * torch.logical_and(
            torch.gt(x, self.xb), torch.le(x, self.xc)
        )  # b, c

        out += (self.yc + self.slope_cd * (x - self.xc)) * torch.logical_and(
            torch.gt(x, self.xc), torch.le(x, self.xd)
        )  # c, d

        out += self.yd * torch.gt(x, self.xd)  # d, inf

        return out


class HardtanhRelaxed(torch.nn.Module):
    """non null slope ouside 0,1"""

    def __init__(self):
        super(HardtanhRelaxed, self).__init__()
        self.xa = -10
        self.xb = 0
        self.xc = 1
        self.xd = 11

        self.ya = -1
        self.yb = 0
        self.yc = 1
        self.yd = 2

        self.slope_ab = (self.yb - self.ya) / (self.xb - self.xa)
        self.slope_bc = (self.yc - self.yb) / (self.xc - self.xb)
        self.slope_cd = (self.yd - self.yc) / (self.xd - self.xc)


    def forward(self, x):
        """ """
        out = (
            self.ya * torch.le(x, self.xa)  # -inf, a
            + (self.ya + self.slope_ab * (x - self.xa))
            * torch.logical_and(torch.gt(x, self.xa), torch.le(x, self.xb))  # a, b
            + (self.yb + self.slope_bc * (x - self.xb))
            * torch.logical_and(torch.gt(x, self.xb), torch.le(x, self.xc))  # b, c
            + (self.yc + self.slope_cd * (x - self.xc))
            * torch.logical_and(torch.gt(x, self.xc), torch.le(x, self.xd))  # c, d
            + self.yd * torch.gt(x, self.xd)
        )  # d, inf
        return out
