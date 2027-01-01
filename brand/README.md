# Forge artwork

![Red ASCII Forge wordmark and anvil](banner.svg)

The wordmark uses printable ASCII. Each letter is built from the hash character. The [anvil](anvil.txt) uses punctuation for sparks and a shaded waist. Keep the lettering monospaced, preserve spaces and disable wrapping.

| Asset | Use |
| --- | --- |
| [Wordmark](forge.txt) | Terminal, plain text and source headers |
| [Banner](banner.svg) | Scalable README header, 1280 × 380 |
| [Avatar](avatar.png) | Square icon, 512 × 512 |
| [Social preview](social.png) | Repository link cards, 1280 × 640 |

The main colours are red `#FF3345`, black `#0C0A0E` and off-white `#F8EFED`. The terminal uses the bright red from your palette. Run `./forge --logo` to preview it or `NO_COLOR=1 ./forge --logo` for plain ASCII.

Edit the two text files, then run `python3 brand/render.py` from the repository root. The exporter uses Python 3.10+, the `rsvg-convert` command from librsvg and a monospaced font. It needs no model or compiler.
