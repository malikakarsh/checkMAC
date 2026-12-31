"""The student: looks at the squares so far and scores every possible next square."""
import torch
import torch.nn as nn
import torch.nn.functional as F

WORDS = 2048        # squares in the dictionary
START = WORDS       # one extra number that means "new drawing"
SIDE = 24           # 24 x 24 squares in a drawing
LENGTH = SIDE * SIDE


class Block(nn.Module):
    """One round of thinking: look back at earlier squares, then work out what they mean."""

    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ask = nn.Linear(width, 3 * width)
        self.join = nn.Linear(width, width)
        self.think = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.ask(self.norm1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        # WHY is_causal: the student may only look back, never at squares it has not drawn yet
        seen = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        x = x + self.dropout(self.join(seen.transpose(1, 2).reshape(b, t, w)))
        return x + self.dropout(self.think(self.norm2(x)))


class Student(nn.Module):
    def __init__(self, width=256, layers=6, heads=4, drop=0.2):
        super().__init__()
        self.square = nn.Embedding(WORDS + 1, width)
        self.row, self.col = nn.Embedding(SIDE, width), nn.Embedding(SIDE, width)
        self.blocks = nn.Sequential(*[Block(width, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.score = nn.Linear(width, WORDS)
        self.apply(self._start_small)

    @staticmethod
    def _start_small(part):
        if isinstance(part, (nn.Linear, nn.Embedding)):
            nn.init.normal_(part.weight, std=0.02)
        if isinstance(part, nn.Linear):
            nn.init.zeros_(part.bias)

    def forward(self, sees):
        place = torch.arange(sees.shape[1], device=sees.device)   # the square about to be drawn
        x = self.square(sees) + self.row(place // SIDE) + self.col(place % SIDE)
        return self.score(self.norm(self.blocks(x)))

    @torch.no_grad()
    def draw(self, how_many, device, boldness=1.0, choices=200):
        """Start from nothing and pick one square at a time."""
        self.eval()
        drawing = torch.full((how_many, 1), START, device=device)
        for _ in range(LENGTH):
            scores = self(drawing)[:, -1] / boldness
            weakest = scores.topk(choices).values[:, -1:]
            chance = scores.masked_fill(scores < weakest, float("-inf")).softmax(-1)
            drawing = torch.cat([drawing, torch.multinomial(chance, 1)], 1)
        return drawing[:, 1:]
