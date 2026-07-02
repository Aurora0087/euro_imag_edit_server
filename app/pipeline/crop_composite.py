from PIL import Image


def crop_to_product(image_rgba: Image.Image, padding_pct: float = 0.01) -> Image.Image:
    bbox = image_rgba.getbbox()
    if bbox is None:
        return image_rgba

    w, h = image_rgba.size
    pad_x = int((bbox[2] - bbox[0]) * padding_pct)
    pad_y = int((bbox[3] - bbox[1]) * padding_pct)

    padded = (
        max(0, bbox[0] - pad_x),
        max(0, bbox[1] - pad_y),
        min(w, bbox[2] + pad_x),
        min(h, bbox[3] + pad_y),
    )
    return image_rgba.crop(padded)


def place_on_white(
    product: Image.Image,
    canvas_size: tuple[int, int] = (1000, 1000),
    fill_pct: float = 0.97,
) -> Image.Image:
    canvas = Image.new("RGB", canvas_size, (255, 255, 255))

    max_w = int(canvas_size[0] * fill_pct)
    max_h = int(canvas_size[1] * fill_pct)

    thumb = product.copy()
    thumb.thumbnail((max_w, max_h), Image.LANCZOS)

    ox = (canvas_size[0] - thumb.width) // 2
    oy = (canvas_size[1] - thumb.height) // 2

    if thumb.mode == "RGBA":
        canvas.paste(thumb, (ox, oy), mask=thumb.split()[3])
    else:
        canvas.paste(thumb, (ox, oy))

    return canvas
