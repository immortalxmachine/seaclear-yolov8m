# Near-duplicate audit (64-bit pHash, val -> nearest train)

Frame-level random splitting puts consecutive video frames on both sides, so the reported metrics are *within-sequence* estimates.

| metric | ours | paper |
|---|---|---|
| median distance (bits) | 8.0000 | 8.0000 |
| % val <= 4 bits | 42.6249 | 42.5000 |
| % val <= 8 bits | 50.8130 | 50.4000 |
| % val <= 10 bits | 55.6911 | 56.7000 |

## By site (% val within threshold)

| site | n | median | le4 | le8 | le10 | paper_le10 |
|---|---|---|---|---|---|---|
| Bistrina | 724 | 14.0000 | 4.8343 | 17.4033 | 24.3094 | 25.3000 |
| Jakljan | 75 | 14.0000 | 4.0000 | 9.3333 | 16.0000 | <10 |
| Lokrum | 199 | 12.0000 | 15.5779 | 33.1658 | 46.2312 | 53.0000 |
| Marseille | 676 | 0.0000 | 98.3728 | 100.0000 | 100.0000 | 99.9000 |
| Slano | 48 | 16.0000 | 0.0000 | 0.0000 | 6.2500 | <10 |

Example pair: `Bistrina__Paralenz-Vaquita-Gen-2__1725` (val) vs `Bistrina__Paralenz-Vaquita-Gen-2__1724` (train), 2 bits - see `figures/near_duplicate_example.png`.
