"""Rebuild the banner, social preview and avatar from the terminal artwork."""
from html import escape
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORD = (HERE / 'forge.txt').read_text(encoding='ascii').splitlines()
ANVIL = (HERE / 'anvil.txt').read_text(encoding='ascii').splitlines()
RED = '#ff3345'
PAPER = '#f8efed'
INK = '#0c0a0e'


def label(x, y, text, size, color, weight=700):
    # Chromium collapses leading and repeated spaces even with xml:space="preserve".
    # Use a non-breaking space for each blank cell in the SVG.
    content = escape(text).replace(' ', '&#160;')
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}">{content}</text>')


def art(lines, x, y, step, size, colors):
    return '\n'.join(label(x, y+i*step, row, size, color)
                     for i, (row, color) in enumerate(zip(lines, colors, strict=True)))


def compose(name, width, height, content):
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
     viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">
<title id="title">zweck/forge - red ASCII lettering and anvil</title>
<rect width="100%" height="100%" fill="{INK}"/>
<g font-family="DejaVu Sans Mono,Liberation Mono,monospace" xml:space="preserve">
{content}
</g>
</svg>
"""
    if name == 'banner':
        (HERE / 'banner.svg').write_text(svg, encoding='ascii')
    else:
        subprocess.run(['rsvg-convert', '-o', HERE / f'{name}.png'],
                       input=svg.encode('ascii'), check=True)


def lockup(y):
    rows = [label(62, y-36, 'zweck/forge', 24, PAPER),
            label(220, y-36, '_', 24, RED),
            art(WORD, 63, y+17, 20, 21, ['#630f20']*8),
            art(WORD, 60, y+11, 20, 21, ['#ff6467', '#ff4951', RED, RED,
                                        RED, '#f9273f', '#ed1c37', '#d31732']),
            label(61, y+220, 'Local inference beyond VRAM', 26, PAPER, 400),
            art(ANVIL, 892, y-60, 17, 16,
                [RED, '#ca1534', RED, '#ff6772', '#ff8d83', '#ffaba0', '#ff5864',
                 RED, RED, '#f62742', '#d61736', '#b7142e', '#b7142e',
                 '#ce1d35', RED, RED, '#bf1633'])]
    return '\n'.join(rows)


compose('banner', 1280, 380, lockup(101))
compose('social', 1280, 640, lockup(231))
compose('avatar', 512, 512,
        art([row[:11] for row in WORD], 64, 114, 47, 58, [RED]*8))
