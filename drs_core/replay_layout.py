"""Shared output geometry for source-oriented replays."""


def replay_size(width, height, short_edge):
    """Preserve decoded orientation, rounding to even dimensions for YUV 4:2:0."""
    scale = short_edge / min(width, height)
    return 2 * round(width * scale / 2), 2 * round(height * scale / 2)


def split_views(width, height):
    """Return context size, detail size and detail origin for paired views."""
    if height > width:
        split = round(height * .56)
        return (width, split), (width, height - split), (0, split)
    split = round(width * .45)
    return (split, height), (width - split, height), (split, 0)
