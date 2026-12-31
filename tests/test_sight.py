"""Images: what surrounds the encoder, without its 614 MB."""
import struct
import zlib

import mlx.core as mx
import numpy as np
import pytest

from ssd_kv.qsa import rope
from ssd_kv.sight import IMAGE, MARK, PAD, Places, Sight, grid, patches, pixels, shrink, size, turn


def png(x):
    """A PNG file with the rows x columns x channels of x."""
    h, w, c = x.shape
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))
    raw = b"".join(b"\0" + row.tobytes() for row in x)
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, {3: 2, 4: 6}[c], 0, 0, 0))
            + part(b"sRGB", b"\0") + part(b"IDAT", zlib.compress(raw)) + part(b"IEND", b""))


def picture(h=70, w=90, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), np.uint8)


def test_a_file_becomes_its_pixels_on_white():
    x = picture()
    assert np.array_equal(pixels(png(x)), x)
    clear = np.dstack([x, np.zeros(x.shape[:2], np.uint8)])
    assert (pixels(png(clear)) == 255).all()
    with pytest.raises(ValueError):
        pixels(b"not an image")


def test_sizes_are_those_of_the_published_processor():
    assert size(1080, 1920, 16384) == (1088, 1920)
    assert size(100, 100) == (256, 256)             # never less than 64 pieces
    h, w = size(3000, 1280)
    assert h % 32 == w % 32 == 0 and h*w <= 1536*1024 and abs(h/w - 3000/1280) < .1
    with pytest.raises(ValueError):
        size(3000, 3)


def test_shrinking_keeps_flat_and_smooth_pictures():
    assert (shrink(np.full((300, 200, 3), 77, np.uint8), 64, 96) == 77).all()
    ramp = np.repeat(np.linspace(0, 250, 512)[None, :, None], 40, 0).repeat(3, 2).astype(np.uint8)
    small = shrink(ramp, 40, 128)[:, 4:-4, 0].astype(float)
    assert abs(small[0] - np.linspace(0, 250, 512).reshape(128, 4).mean(1)[4:-4]).max() < 1.5


def test_patches_go_square_by_square():
    x = np.arange(64*96*3).reshape(64, 96, 3)
    p = patches(x)
    assert p.shape == (24, 768)
    for n, (r, c) in enumerate([(0, 0), (0, 16), (16, 0), (16, 16), (0, 32)]):
        assert np.array_equal(p[n].reshape(3, 16, 16).transpose(1, 2, 0), x[r:r+16, c:c+16])


def test_an_image_has_ids_of_its_own():
    s = Sight("nowhere")
    a, b = picture(300, 500), picture(300, 500, 1)
    mark = s.add(png(a))
    ids = s.tokens(MARK.fullmatch(mark)[1])
    h, w = grid(ids[0])
    assert (h*32, w*32) == size(300, 500) and len(ids) == h*w
    assert all(IMAGE <= t < 1 << 31 for t in ids)
    other = s.tokens(MARK.fullmatch(s.add(png(b)))[1])
    assert grid(other[0]) == (h, w) and other[1:] != ids[1:]
    assert Sight("nowhere").add(png(a)) == mark and s.add(png(a)) == mark


def reference(tokens):
    """get_rope_index of the published model, written the slow way."""
    out, now, i = [], 0, 0
    while i < len(tokens):
        if tokens[i] < IMAGE:
            out.append((now, now, now))
            i, now = i+1, now+1
        else:
            h, w = grid(tokens[i])
            out += [(now, now+r, now+c) for r in range(h) for c in range(w)]
            i, now = i+h*w, now+max(h, w)
    return np.array(out).T


def drawn(h, w, seed):
    ids = (np.random.default_rng(seed).integers(0, IMAGE, h*w) + IMAGE).tolist()
    ids[0] = IMAGE | (h-1) << 22 | (w-1) << 14 | 5
    return ids


def test_places_follow_the_published_rule_wherever_the_text_is_cut():
    tokens = [1]*7 + drawn(3, 5, 0) + [2]*2 + drawn(6, 2, 1) + [3]*40
    want = reference(tokens)
    for cut in (1, 9, 22, 30):
        places = Places()
        for at in range(0, len(tokens), cut):
            places.extend(at, tokens[at:at+cut])
        for start in range(len(tokens)):
            for n, step in ((1, 1), (4, 1), (3, 4)):
                if start+(n-1)*step < len(tokens):
                    got = places(start, n, step)
                    got = got if isinstance(got, np.ndarray) else np.tile(got+step*np.arange(n), (3, 1))
                    assert np.array_equal(got, want[:, start:start+n*step:step])
    # Going back forgets the images that are no longer there, not the others.
    places.cut(24)
    places.extend(24, [4]*9)
    assert np.array_equal(np.tile(places(30, 2)+np.arange(2), (3, 1)), reference(tokens[:24]+[4]*9)[:, 30:32])


def test_words_alone_keep_their_places():
    places = Places()
    places.extend(0, [5]*100)
    assert places(17, 9) == 17 and places.spans == []


def test_the_turn_of_words_is_the_one_of_mlx():
    x = mx.random.normal((9, 2, 256)).astype(mx.float16)
    a, b = rope(x, 1000), turn(x, np.tile(np.arange(1000, 1009), (3, 1)))
    assert mx.max(mx.abs(a-b)).item() < 2e-2
    # Time, row and column turn different pairs, the rest of the head none.
    far = turn(x, np.stack([np.arange(9), np.zeros(9, int), np.zeros(9, int)]))
    changed = np.flatnonzero(np.abs(np.asarray(far-x)).max((0, 1)) > 0)
    assert set(changed % 32 % 3) == {0} and changed.max() < 64


def test_the_ngrams_see_one_sign_for_every_piece():
    from ssd_kv.qwen4 import ngrams
    meta = {'ple.eos_token_id': 0, 'ple.layer_multipliers': (3, 5, 7), 'ple.head_vocab_sizes': np.arange(101, 117),
            'ple.head_offsets': np.zeros(16, int)}
    ids = drawn(2, 3, 0)
    assert np.array_equal(ngrams([9, *ids, 8], meta), ngrams([9, *[PAD]*6, 8], meta))


def test_images_in_messages():
    import base64
    from ssd_kv.qwen4_chat import render
    from ssd_kv.server import RequestError, normalize
    s, data = Sight("nowhere"), png(picture())
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    ask = lambda u: [dict(role="user", content=[dict(type="text", text="What is "), dict(type="image_url", image_url=dict(url=u)),
                                                dict(type="text", text="this?")])]
    [m] = normalize(ask(url), s.add)
    assert MARK.sub("*", m["content"]) == "What is *this?"
    text = render([m], reasoning_effort="low")
    assert text.count("<|vision_start|>") == text.count("<|vision_end|>") == 1
    # Nothing is fetched, and a model without the encoder says so.
    for bad in ("https://example.com/a.png", "file:///etc/passwd", "data:image/png;base64,AAAA"):
        with pytest.raises(RequestError):
            normalize(ask(bad), s.add)
    with pytest.raises(RequestError, match="cannot see images"):
        normalize(ask(url))
    # A text cannot pretend to be an image.
    [m] = normalize([dict(role="user", content=[dict(type="text", text=s.add(data)+"x")])], s.add)
    assert m["content"] == "x"
