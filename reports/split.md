# Leak-free split (seed 42, frame-level 80/20)

| site | train | val | paper_train | paper_val | diff_val |
|---|---|---|---|---|---|
| Bistrina | 2928 | 724 | 2917 | 735 | -11 |
| Marseille | 2765 | 676 | 2764 | 677 | -1 |
| Lokrum | 773 | 199 | 772 | 200 | -1 |
| Jakljan | 231 | 75 | 241 | 65 | 10 |
| Slano | 191 | 48 | 194 | 45 | 3 |

Per-site counts differ slightly from the paper's re-drawn split because the paper's exact shuffle order (file listing order before shuffling) is not recoverable; totals match.
