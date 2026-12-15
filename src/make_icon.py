"""Build qalt.ico from the console's 64-unit qmark, without image dependencies."""
import math
from pathlib import Path
from struct import pack
import zlib


MARK = [
    [(6,18),(21,4),(57,4),(62,10),(56,42),(50,48),(41,38),(45,18),
     (25,18),(19,24),(15,43),(30,43),(42,56),(7,56),(1,49)],
    [(27,30),(43,30),(41,38),(60,60),(43,60),(25,39)],
]


def inside(x, y, polygon):
    hit = False
    for i, (a, b) in enumerate(polygon):
        c, d = polygon[i-1]
        if (b > y) != (d > y) and x < a + (y-b)*(c-a)/(d-b):
            hit = not hit
    return hit


def sample(x, y):
    if math.hypot(max(0, abs(x)-18), max(0, abs(y)-18)) > 14:
        return (0, 0, 0, 0)
    if any(inside(x*1.3+32, y*1.3+32, path) for path in MARK):
        return (255, int(80-y*1.7), int(159-y), 255)
    glow = math.exp(-(x*x+y*y)/560)
    return (int(22+76*glow), 6, int(31+30*glow), 255)


def chunk(tag, data):
    return pack(">I", len(data)) + tag + data + pack(">I", zlib.crc32(tag+data))


def png(n):
    data = bytearray()
    for y in range(n):
        data.append(0)
        for x in range(n):
            pixels = [sample((x+(i+.5)/6)*64/n-32, (y+(j+.5)/6)*64/n-32)
                      for i in range(6) for j in range(6)]
            r, g, b, alpha = map(sum, zip(*pixels))
            data.extend([round(v*255/(alpha or 1)) for v in (r,g,b)] + [round(alpha/36)])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", pack(">IIBBBBB", n, n, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(data, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    sizes = (16, 32, 48)
    header = pack("<HHH", 0, 1, len(sizes))
    frames = b""
    for size in sizes:
        frame = png(size)
        header += pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(frame), 6+16*len(sizes)+len(frames))
        frames += frame
    Path(__file__).with_name("qalt.ico").write_bytes(header+frames)
