from PIL import Image, ImageOps


def read_observation(root, row):
    if "image_dataset" in row:
        root = root.parent / row["image_dataset"]
    with Image.open(root / row["image"]) as image:
        primary = image.convert("RGB")
    if "image_secondary" not in row and not row.get("blank_secondary"):
        return primary
    canvas = Image.new("RGB", (224, 224))
    panel = (224, 112)
    canvas.paste(ImageOps.pad(primary, panel, method=Image.Resampling.LANCZOS), (0, 0))
    if "image_secondary" in row:
        with Image.open(root / row["image_secondary"]) as image:
            canvas.paste(ImageOps.pad(image.convert("RGB"), panel, method=Image.Resampling.LANCZOS), (0, 112))
    return canvas
