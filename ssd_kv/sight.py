"""Images for Qwen4: the vision encoder published next to the model.

An image becomes a few hundred vectors that stand where words would. Each has
an id of its own in the list of tokens, above every word and drawn from the
bytes of the image: so everything that compares tokens (the conversation that
goes on, the resume points, the archive) knows the same image from another one
without knowing about images. The first id also says how many rows and columns
the image has, which is all a restored conversation needs to go on.

The encoder is 614 MB (mmproj, Q8_0). It is read from the disk when an image
arrives and dropped as soon as its vectors are ready: a chat without images
costs nothing. Follows modeling_qwen4_moe.py of Transformers and qwen3vl.cpp of
llama.cpp (Apache-2.0 and MIT)."""
import ctypes
import hashlib
import math
import re
import threading
from collections import OrderedDict
from ctypes import c_double, c_int32, c_long, c_size_t, c_uint32, c_void_p
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

IMAGE = 1 << 30             # ids from here up are pieces of images
PAD = 248056                # <|image_pad|>, what the n-gram tables see for each of them
C, D = "\ue0f2", "\ue0f3"   # around the name of an image inside a text
MARK = re.compile(f"{C}([0-9a-f]*){D}")
SIDE = 32                   # pixels of the image for one vector
# 1,536 vectors are about 1500 x 1000 pixels. The model takes up to 16,384, but
# each costs as much to read as a word.
LEAST, MOST = 64, 1536
FOLDER = Path(".models/qwen4-vision")
PARTS = 1 << 10             # MiB asked from the experts while the encoder works


def grid(first):
    """Rows and columns of the image that starts with this id."""
    return (first >> 22 & 255) + 1, (first >> 14 & 255) + 1


def size(height, width, most=MOST):
    """Pixels to give the encoder, as smart_resize of Qwen2-VL."""
    if min(height, width) < 1 or max(height, width) > 200 * min(height, width):
        raise ValueError("image too narrow")
    h, w = max(1, round(height/SIDE)), max(1, round(width/SIDE))
    if h*w > most:
        beta = math.sqrt(height*width / (most*SIDE*SIDE))
        h, w = max(1, math.floor(height/beta/SIDE)), max(1, math.floor(width/beta/SIDE))
    elif h*w < LEAST:
        beta = math.sqrt(LEAST*SIDE*SIDE / (height*width))
        h, w = math.ceil(height*beta/SIDE), math.ceil(width*beta/SIDE)
    # A very long strip: an id has room for 256 rows or columns.
    return min(h, 256)*SIDE, min(w, 256)*SIDE


def shrink(x, height, width):
    """Bicubic with antialiasing, as Pillow and torchvision."""
    for axis, new in ((0, height), (1, width)):
        old = x.shape[axis]
        if old == new:
            continue
        scale = old/new
        reach, wide = 2*max(scale, 1), max(scale, 1)
        centre = (np.arange(new)+.5)*scale
        first = np.maximum(np.floor(centre-reach+.5), 0).astype(int)
        last = np.minimum(np.floor(centre+reach+.5), old).astype(int)
        at = first[:, None] + np.arange((last-first).max())
        d = np.abs((at+.5-centre[:, None])/wide)
        k = np.where(d < 1, (1.5*d-2.5)*d*d+1, np.where(d < 2, ((-.5*d+2.5)*d-4)*d+2, 0))*(at < last[:, None])
        k = (k/k.sum(1, keepdims=True)).astype(np.float32)
        y = np.moveaxis(x, axis, 0).astype(np.float32)
        out = np.empty((new, *y.shape[1:]), np.float32)
        for i in range(new):
            n = last[i]-first[i]
            out[i] = np.tensordot(k[i, :n], y[first[i]:last[i]], 1)
        x = np.moveaxis(np.clip(np.rint(out), 0, 255), 0, axis)
    return x.astype(np.uint8)


def pixels(data):
    """An image file of any kind macOS opens, as rows x columns x RGB, turned
    the right way up and on white where it is transparent."""
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    io = ctypes.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")
    P = c_void_p
    for lib, name, result, *kinds in (
            (cf, "CFDataCreate", P, P, ctypes.c_char_p, c_long), (cf, "CFRelease", None, P),
            (cf, "CFNumberCreate", P, P, c_long, P), (cf, "CFDictionaryCreate", P, P, P, P, c_long, P, P),
            (io, "CGImageSourceCreateWithData", P, P, P),
            (io, "CGImageSourceCreateThumbnailAtIndex", P, P, c_size_t, P),
            (cg, "CGImageGetWidth", c_size_t, P), (cg, "CGImageGetHeight", c_size_t, P),
            (cg, "CGColorSpaceCreateWithName", P, P),
            (cg, "CGBitmapContextCreate", P, P, c_size_t, c_size_t, c_size_t, c_size_t, P, c_uint32),
            (cg, "CGContextDrawImage", None, P, c_double, c_double, c_double, c_double, P)):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, kinds
    const = lambda lib, name: P.in_dll(lib, name)
    owned = []

    def keep(x):
        if not x:
            raise ValueError("not an image this computer can open")
        owned.append(x)
        return x
    try:
        source = keep(io.CGImageSourceCreateWithData(keep(cf.CFDataCreate(None, data, len(data))), None))
        most = keep(cf.CFNumberCreate(None, 3, ctypes.byref(c_int32(8192))))
        yes = const(cf, "kCFBooleanTrue").value
        keys = (P*3)(*(const(io, "kCGImageSource"+k).value for k in (
            "CreateThumbnailFromImageAlways", "CreateThumbnailWithTransform", "ThumbnailMaxPixelSize")))
        options = keep(cf.CFDictionaryCreate(None, keys, (P*3)(yes, yes, most), 3, None, None))
        image = keep(io.CGImageSourceCreateThumbnailAtIndex(source, 0, options))
        w, h = cg.CGImageGetWidth(image), cg.CGImageGetHeight(image)
        out = np.full((h, w, 4), 255, np.uint8)
        space = keep(cg.CGColorSpaceCreateWithName(const(cg, "kCGColorSpaceSRGB")))
        context = keep(cg.CGBitmapContextCreate(out.ctypes.data_as(P), w, h, 8, 4*w, space, 1))   # premultiplied, RGBA
        cg.CGContextDrawImage(context, 0, 0, w, h, image)
        return out[..., :3].copy()
    finally:
        for x in reversed(owned):
            cf.CFRelease(x)


def patches(x):
    """Rows of 16 x 16 pixels, the four of a square of 32 one after the other."""
    h, w = x.shape[0]//SIDE, x.shape[1]//SIDE
    x = x.reshape(h, 2, 16, w, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return x.reshape(4*h*w, 3*16*16)


class Sight:
    KEEP = 64       # images, 5 MB each at most, and as many sets of vectors

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.names = {}                 # sha256 of the file -> its ids
        self.images = OrderedDict()     # first ids -> patches
        self.ready = OrderedDict()      # first ids -> vectors

    @classmethod
    def find(cls, folder=FOLDER):
        found = sorted(Path(folder).glob("mmproj-*.gguf"))
        return cls(found[0]) if found else None

    def add(self, data):
        """The mark that stands for this image inside a text."""
        with self.lock:
            return self._add(data)

    def _add(self, data):
        name = hashlib.sha256(data).hexdigest()
        ids = self.names.get(name)
        if ids is None or tuple(ids[:4]) not in self.images:
            x = pixels(data)
            x = shrink(x, *size(*x.shape[:2]))
            h, w = x.shape[0]//SIDE, x.shape[1]//SIDE
            # From the pixels: the same picture in another file is the same.
            deck = np.frombuffer(hashlib.shake_256(b"%d %d " % (h, w) + x.tobytes()).digest(4*h*w), "<u4")
            ids = (deck & (IMAGE-1)) + IMAGE
            ids[0] = IMAGE | (h-1) << 22 | (w-1) << 14 | int(deck[0]) & 0x3fff
            ids = self.names[name] = ids.tolist()
            self.images[tuple(ids[:4])] = patches(x)
            while len(self.images) > self.KEEP:
                self.images.popitem(last=False)
        self.images.move_to_end(tuple(ids[:4]))
        return C+name+D

    def tokens(self, name):
        return self.names.get(name, [])

    def vectors(self, first, room=None):
        """The rows that stand for the image whose ids start with `first`.
        `room`: called before the encoder comes into memory."""
        first = tuple(first)
        if first not in self.ready:
            if first not in self.images:
                raise ValueError("Immagine non più disponibile")
            if room:
                room(PARTS << 20)
            self.ready[first] = Encoder(self.path)(self.images[first], *grid(first[0]))
            mx.eval(self.ready[first])
            mx.clear_cache()
            while len(self.ready) > self.KEEP:
                self.ready.popitem(last=False)
        self.ready.move_to_end(first)
        return self.ready[first]


class Encoder:
    LAYERS, WIDTH, HEADS, PLACES = 27, 1152, 16, 48

    def __init__(self, path):
        from gguf import GGUFReader
        self.w = {}
        for t in GGUFReader(path).tensors:
            shape = tuple(int(n) for n in reversed(t.shape))
            if t.tensor_type.name == "Q8_0":
                # Blocks of a float16 scale and 32 signed bytes: exactly MLX's
                # 8 bits in groups of 32, once the bytes start from zero.
                raw = np.asarray(t.data).reshape(-1, 34)
                scale = raw[:, :2].copy().view("<f2").reshape(shape[0], -1).astype(np.float32)
                body = (raw[:, 2:] ^ 0x80).reshape(shape[0], -1)
                self.w[t.name] = tuple(map(mx.array, (body.copy().view(np.uint32), scale, scale*-128)))
            else:
                self.w[t.name] = mx.array(np.asarray(t.data).reshape(shape).astype(np.float32))
        if "v.blk.26.attn_qkv.weight" not in self.w or self.w["mm.2.bias"].shape != (2048,):
            raise ValueError("Questo file per le immagini non è quello di Qwen4-35B-A3B")

    def times(self, name, x):
        w = self.w[name+".weight"]
        y = (mx.quantized_matmul(x, *w, transpose=True, group_size=32, bits=8) if isinstance(w, tuple) else x @ w.T)
        return y + self.w[name+".bias"]

    def norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name+".weight"], self.w[name+".bias"], 1e-6)

    def __call__(self, x, h, w):
        """`x`: patches() of an image of h x w squares. Gives h*w rows."""
        h, w = 2*h, 2*w
        order = np.arange(h*w).reshape(h//2, 2, w//2, 2).transpose(0, 2, 1, 3).ravel()
        row, col = order // w, order % w
        # Two frames for a film; an image is the same one twice.
        kernel = self.w["v.patch_embd.weight"] + self.w["v.patch_embd.weight.1"]
        x = (mx.array(x).astype(mx.float32)/127.5 - 1) @ kernel.reshape(self.WIDTH, -1).T + self.w["v.patch_embd.bias"]
        x = x + self.places(row, h, col, w)
        head = self.WIDTH//self.HEADS
        turn = 10000. ** -(np.arange(0, head//2, 2)/(head//2))
        angle = np.concatenate([row[:, None]*turn, col[:, None]*turn], 1).astype(np.float32)
        cos, sin = mx.array(np.cos(angle)), mx.array(np.sin(angle))

        def rotate(q):
            a, b = mx.split(q, 2, axis=-1)
            return mx.concatenate([a*cos - b*sin, a*sin + b*cos], axis=-1)
        for i in range(self.LAYERS):
            at = f"v.blk.{i}."
            q, k, v = (self.times(at+"attn_qkv", self.norm(at+"ln1", x))
                       .reshape(-1, 3, self.HEADS, head).transpose(1, 2, 0, 3))
            y = mx.fast.scaled_dot_product_attention(rotate(q)[None], rotate(k)[None], v[None], scale=head**-.5)
            x = x + self.times(at+"attn_out", y[0].swapaxes(0, 1).reshape(-1, self.WIDTH))
            x = x + self.times(at+"ffn_down", nn.gelu_approx(self.times(at+"ffn_up", self.norm(at+"ln2", x))))
            mx.eval(x)
        x = self.norm("v.post_ln", x).reshape(-1, 4*self.WIDTH)
        return self.times("mm.2", nn.gelu(self.times("mm.0", x))).astype(mx.float16)

    def places(self, row, h, col, w):
        """The learned 48 x 48 places stretched over the image, corner on corner."""
        table, n = self.w["v.position_embd.weight"], self.PLACES
        def taps(at, size):
            p = at*((n-1)/max(size-1, 1))
            low = np.minimum(p.astype(int), n-1)
            return low, np.minimum(low+1, n-1), p-low
        (a, b, u), (c, d, v) = taps(row, h), taps(col, w)
        out = 0
        for r, c_, k in ((a, c, (1-u)*(1-v)), (a, d, (1-u)*v), (b, c, u*(1-v)), (b, d, u*v)):
            out = out + table[mx.array(r*n+c_)] * mx.array(k.astype(np.float32))[:, None]
        return out


class Places:
    """Where each token stands for the rotary embedding. A word is one step
    after the one before; the squares of an image share one moment, and differ
    by row and column; the text after goes on from the longer side. Without
    images it is the place in the list, and nothing changes."""

    def __init__(self):
        self.spans = []         # start, end, rows, columns, steps lost up to its end

    def cut(self, n):
        self.spans = [s for s in self.spans if s[0] < n]

    def extend(self, start, tokens):
        """`tokens` come after the first `start`."""
        self.cut(start)
        ids = np.asarray(tokens)
        if not len(ids) or ids.max() < IMAGE:
            return
        at = self.spans[-1][1]-start if self.spans else 0
        for i in np.flatnonzero(ids >= IMAGE).tolist():
            if i >= at:
                h, w = grid(int(ids[i]))
                lost = self.spans[-1][4] if self.spans else 0
                self.spans.append((start+i, start+i+h*w, h, w, lost+h*w-max(h, w)))
                at = i+h*w

    def __call__(self, start, n, step=1):
        """The place of token `start` when the n after it follow one by one, or
        three rows of places (time, row, column). `step`: one token every so many."""
        end = start+(n-1)*step+1
        if not self.spans or end <= self.spans[0][0]:
            return start
        before = [s for s in self.spans if s[0] < end]
        if start >= before[-1][1]:
            return start-before[-1][4]
        at = np.arange(start, end, step)
        out = np.tile(at, (3, 1))
        for a, b, h, w, lost in before:
            out[:, at >= b] = at[at >= b]-lost
            inside = (at >= a) & (at < b)
            origin, k = a-(lost-h*w+max(h, w)), at[inside]-a
            out[:, inside] = origin + np.stack([k*0, k//w, k % w])
        return out


_TURN = 1e7 ** -(np.arange(32)/32)
_AXIS = np.arange(32) % 3    # time, row, column in turn: mrope_section 11, 11, 10


def turn(x, places):
    """The rotary embedding of x (tokens, heads, size) at three rows of places."""
    angle = (places[_AXIS].T * _TURN).astype(np.float32)[:, None]
    cos, sin = mx.array(np.cos(angle)), mx.array(np.sin(angle))
    a, b, rest = x[..., :32].astype(mx.float32), x[..., 32:64].astype(mx.float32), x[..., 64:]
    return mx.concatenate([(a*cos - b*sin).astype(x.dtype), (a*sin + b*cos).astype(x.dtype), rest], axis=-1)
